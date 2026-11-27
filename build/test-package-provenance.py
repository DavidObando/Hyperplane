#!/usr/bin/env python3
"""Exercise tagged SHA-256, SHA-1, and archive builds in isolated local fixtures."""

import json
import io
import os
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "out" / "provenance-regression-fixtures"


def run(cwd: Path, *command: str, env: dict[str, str] | None = None, input_bytes: bytes | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, env=env, input=input_bytes, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed:\n{result.stdout.decode(errors='replace')}")
    return result.stdout.decode().strip()


def properties(root: Path, env: dict[str, str], *extra: str) -> dict[str, str]:
    result = run(root, "dotnet", "msbuild", "src/Hyperplane/Hyperplane.gsproj", "-t:GetBuildVersion",
                 "-getProperty:GitCommitId,AssemblyInformationalVersion,RepositoryCommit,NuGetPackageVersion",
                 "-nologo", *extra, env=env)
    return json.loads(result)["Properties"]


def no_repository_commit(packages: Path) -> None:
    package = next(packages.glob("Hyperplane.NET.*.nupkg"))
    with zipfile.ZipFile(package) as archive:
        nuspec = next(name for name in archive.namelist() if name.endswith(".nuspec"))
        repository = ET.fromstring(archive.read(nuspec)).find(".//{*}repository")
        assert repository is None or not repository.get("commit"), package


def main() -> None:
    if FIXTURES.exists():
        raise RuntimeError(f"Refusing to overwrite existing fixture directory: {FIXTURES}")
    FIXTURES.mkdir(parents=True)
    try:
        env = os.environ.copy()
        env.update({"CiderUseBundledLlamaRuntime": "false", "NBGV_SetCloudBuildVersionVars": "false"})
        for key in ("GITHUB_ACTIONS", "GITHUB_REF", "GITHUB_REF_NAME", "GITHUB_HEAD_REF", "GITHUB_BASE_REF"):
            env.pop(key, None)
        commit = run(ROOT, "git", "rev-parse", "HEAD")
        assert len(commit) == 64, f"Expected a SHA-256 checkout, found {commit}"

        # Full history is needed for NBGV height and is isolated from the real refs.
        sha256 = FIXTURES / "sha256"
        run(ROOT, "git", "clone", "--no-local", "--no-checkout", str(ROOT), str(sha256))
        run(sha256, "git", "checkout", "--detach", commit)
        run(sha256, "dotnet", "restore", "Hyperplane.slnx", "--nologo", "-v:q", env=env)
        mirror = run(sha256, "python3", "build/nbgv-sha1-mirror.py", env=env)
        simple = run(sha256, "dotnet", "nbgv", "get-version", "-p", mirror, "-v", "SimpleVersion", env=env)
        tag = "v" + simple
        run(sha256, "git", "tag", "-f", tag, commit)
        run(sha256, "git", "checkout", "--detach", tag)
        ci = env | {"GITHUB_ACTIONS": "true", "GITHUB_REF": "refs/tags/" + tag, "GITHUB_REF_NAME": tag}
        assert not run(sha256, "git", "status", "--porcelain", "--untracked-files=normal")
        nbgv_version = run(sha256, "dotnet", "nbgv", "get-version", "-p", mirror, "-v", "NuGetPackageVersion", env=ci)
        props = properties(sha256, ci)
        assert props["NuGetPackageVersion"] == nbgv_version == simple, (props, nbgv_version, simple)
        assert props["GitCommitId"] == props["RepositoryCommit"] == commit
        assert commit in props["AssemblyInformationalVersion"]
        assert properties(sha256, ci, "-p:NBGV_CacheMode=None") == props
        run(sha256, "dotnet", "build", "Hyperplane.slnx", "-c", "Release", "--no-restore", "-graph", "--nologo", "-v:q", env=ci)
        packages = sha256 / "out" / "provenance-packages"
        run(sha256, "dotnet", "pack", "Hyperplane.slnx", "-c", "Release", "--no-build",
            "-p:BuildProjectReferences=false", "-o", str(packages), "--nologo", "-v:q", env=ci)
        run(sha256, "python3", "build/release-publish.py", "verify", "--nupkgs", str(packages),
            "--tag", tag, "--expected-commit", commit, env=ci)
        run(sha256, "dotnet", "run", "--project", "test/PackageProvenance/PackageProvenance.csproj",
            "-c", "Release", "--", str(packages), commit, env=ci)
        bad = subprocess.run(
            ["python3", "build/release-publish.py", "verify", "--nuget-only", "--nupkgs", str(packages),
             "--expected-commit", "0" * 64], cwd=sha256, env=ci, capture_output=True,
        )
        assert bad.returncode == 1 and b"repository commit" in bad.stderr
        bad_assembly = subprocess.run(
            ["dotnet", "run", "--project", "test/PackageProvenance/PackageProvenance.csproj", "-c", "Release",
             "--no-build", "--", str(packages), "0" * 64], cwd=sha256, env=ci, capture_output=True,
        )
        assert bad_assembly.returncode != 0 and b"expected informational version" in bad_assembly.stderr
        print(f"Tagged SHA-256 CI pack: {tag}, {commit}")

        with (sha256 / "README.md").open("a", encoding="utf-8") as handle:
            handle.write("\nDirty fixture change.\n")
        assert run(sha256, "git", "status", "--porcelain")
        dirty_props = properties(sha256, ci)
        assert dirty_props["GitCommitId"] == dirty_props["RepositoryCommit"] == commit
        assert dirty_props["AssemblyInformationalVersion"] == props["AssemblyInformationalVersion"]
        run(sha256, "git", "checkout", "--", "README.md")
        print("Dirty checkout identifies HEAD, not working-tree contents")

        # A missing Git executable must not make the cached mirror look like provenance.
        tools = FIXTURES / "no-git-bin"
        tools.mkdir()
        git_stub = tools / "git"
        git_stub.write_text("#!/bin/sh\nexit 127\n", encoding="utf-8")
        git_stub.chmod(0o755)
        no_git = env | {"PATH": str(tools) + os.pathsep + env["PATH"]}
        no_git_props = properties(sha256, no_git)
        assert not no_git_props["GitCommitId"] and not no_git_props["RepositoryCommit"]
        assert commit not in no_git_props["AssemblyInformationalVersion"]
        no_git_packages = sha256 / "out" / "no-git-packages"
        run(sha256, "dotnet", "pack", "src/Hyperplane/Hyperplane.gsproj", "-c", "Release",
            "-o", str(no_git_packages), "--nologo", "-v:q", env=no_git)
        no_repository_commit(no_git_packages)
        run(sha256, "dotnet", "run", "--project", "test/PackageProvenance/PackageProvenance.csproj",
            "-c", "Release", "--", str(no_git_packages), "none", "Hyperplane.NET", env=no_git)
        print("Missing Git executable: no commit, build and pack succeeded")

        # Import the same graph as SHA-1, as opposed to interpreting SHA-256 IDs as SHA-1.
        sha1 = FIXTURES / "sha1"
        sha1.mkdir()
        run(sha1, "git", "init", "--object-format=sha1", "-q")
        symbolic = subprocess.run(["git", "symbolic-ref", "-q", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        source_ref = symbolic.stdout.strip() if symbolic.returncode == 0 else "HEAD"
        exported = subprocess.run(
            ["git", "fast-export", "--signed-tags=strip", "--refspec", f"{source_ref}:refs/heads/provenance", "HEAD"],
            cwd=ROOT, capture_output=True, check=True,
        ).stdout
        run(sha1, "git", "fast-import", "--quiet", input_bytes=exported)
        run(sha1, "git", "checkout", "-q", "provenance")
        sha1_commit = run(sha1, "git", "rev-parse", "HEAD")
        run(sha1, "dotnet", "restore", "Hyperplane.slnx", "--nologo", "-v:q", env=env)
        sha1_props = properties(sha1, env)
        sha1_version = run(sha1, "dotnet", "nbgv", "get-version", "-p", str(sha1), "-v", "NuGetPackageVersion", env=env)
        assert sha1_props["GitCommitId"] == sha1_props["RepositoryCommit"] == sha1_commit
        assert sha1_commit in sha1_props["AssemblyInformationalVersion"]
        assert sha1_props["NuGetPackageVersion"] == sha1_version
        assert not (sha1 / "out" / ".nbgv-sha1-repo").exists()
        sha1_packages = sha1 / "out" / "provenance-packages"
        run(sha1, "dotnet", "pack", "Hyperplane.slnx", "-c", "Release", "-o", str(sha1_packages), "--nologo", "-v:q", env=env)
        run(sha1, "python3", "build/release-publish.py", "verify", "--nuget-only", "--nupkgs", str(sha1_packages),
            "--expected-commit", sha1_commit, env=env)
        run(sha1, "dotnet", "run", "--project", "test/PackageProvenance/PackageProvenance.csproj",
            "-c", "Release", "--", str(sha1_packages), sha1_commit, env=env)
        print(f"SHA-1 pack: {sha1_commit}")

        # Archive under the real checkout: never attribute it to the parent repository.
        archive = FIXTURES / "archive"
        archive.mkdir()
        exported = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(exported)) as tar:
            tar.extractall(archive, filter="data")
        run(archive, "dotnet", "restore", "src/Hyperplane/Hyperplane.gsproj", "--nologo", "-v:q", env=env)
        archive_props = properties(archive, env)
        assert not archive_props["GitCommitId"] and not archive_props["RepositoryCommit"]
        assert commit not in archive_props["AssemblyInformationalVersion"]
        assert archive_props["NuGetPackageVersion"]
        run(archive, "dotnet", "pack", "src/Hyperplane/Hyperplane.gsproj", "-c", "Release", "--nologo", "-v:q", env=env)
        no_repository_commit(archive / "out" / "nupkgs")
        run(sha256, "dotnet", "run", "--project", "test/PackageProvenance/PackageProvenance.csproj",
            "-c", "Release", "--", str(archive / "out" / "nupkgs"), "none", "Hyperplane.NET", env=env)
        print("Nested source archive: no commit, build and pack succeeded")
    finally:
        shutil.rmtree(FIXTURES)


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"provenance regression failed: {error}", file=sys.stderr)
        sys.exit(1)
