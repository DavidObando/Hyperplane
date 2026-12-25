#!/usr/bin/env python3
"""Compile every C# and G# sample in website/docs, and run the ones that show output.

Words after the language on a fence line control what happens:

    ```csharp                compile only
    ```csharp run            compile, run, and compare with the next ```text title="Output" block
    ```csharp model          compile; run only with --models (needs weights and a native runtime)
    ```csharp continues      put the previous sample with the same language on this page first
    ```csharp signature      not compiled; for API shapes, never for runnable code

Usage:
    python3 website/tests/verify_samples.py [--only TEXT] [--models]
"""

import argparse
import fcntl
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS = ROOT / "website" / "docs"
WORK = ROOT / "out" / "website-samples"
FENCE = re.compile(r"^(?P<indent>[ ]*)```(?P<lang>\w+)(?P<meta>[^\n]*)\n(?P<body>.*?)^(?P=indent)```[ ]*$", re.S | re.M)
DECLARATION = {
    "csharp": re.compile(r"(?:(?:public|internal|sealed|static|abstract|partial|readonly) )*(?:class|record|struct|enum|interface) "),
    "gsharp": re.compile(r"(?:(?:public|internal|open|abstract|async|suspend|data|inline|shared|sealed) )*(?:func|class|struct|enum|interface) "),
}
IMPORT = {"csharp": re.compile(r"using [\w.= ]+;$"), "gsharp": re.compile(r"(?:import|package) [\w.= ]+$")}


class Sample:
    def __init__(self, page, line, language, flags, source, expected):
        self.page, self.line, self.language, self.flags = page, line, language, flags
        self.source, self.expected = source, expected
        slug = re.sub(r"\W+", "_", str(page.relative_to(DOCS).with_suffix("")))
        self.name = f"{slug}_L{line}_{'cs' if language == 'csharp' else 'gs'}"
        self.where = f"{page.relative_to(ROOT)}:{line}"


def read_samples(page):
    text = page.read_text(encoding="utf-8")
    placeholder = re.search(r"^(TODO|@@\w+@@)\s*$", text, re.M)
    if placeholder:
        raise SystemExit(f"{page}: unfinished placeholder {placeholder[1]}")
    fences = list(FENCE.finditer(text))
    previous, samples = {}, []
    for index, fence in enumerate(fences):
        language, flags = fence["lang"], set(re.sub(r'\w+="[^"]*"|\{[^}]*\}', "", fence["meta"]).split())
        line = text.count("\n", 0, fence.start()) + 1
        if language not in DECLARATION:
            if language == "gs" or language == "cs":
                raise SystemExit(f"{page}:{line}: use csharp or gsharp as the fence language")
            continue
        unknown = flags - {"run", "model", "continues", "signature", "showLineNumbers"}
        if unknown:
            raise SystemExit(f"{page}:{line}: unknown sample flag {unknown}")
        if "signature" in flags:
            continue
        indent = len(fence["indent"])
        body = "\n".join(row[indent:] for row in fence["body"].split("\n"))
        if "continues" in flags:
            if language not in previous:
                raise SystemExit(f"{page}:{line}: nothing to continue")
            body = previous[language] + "\n" + body
        previous[language] = body
        expected = None
        # An output block may follow the last language tab, so look past sibling samples.
        for after in fences[index + 1 :]:
            if after["lang"] == "text" and 'title="Output"' in after["meta"]:
                pad = len(after["indent"])
                expected = "\n".join(row[pad:] for row in after["body"].split("\n")).strip()
                break
            if after["lang"] not in DECLARATION:
                break
        if "run" in flags and expected is None:
            raise SystemExit(f'{page}:{line}: a "run" sample needs a ```text title="Output" block')
        samples.append(Sample(page, line, language, flags, body, expected))
    return samples


def split(sample):
    """Separate imports and top-level declarations from statements."""
    imports, declarations, statements = [], [], []
    rows = sample.source.split("\n")
    index = 0
    while index < len(rows):
        row = rows[index]
        if IMPORT[sample.language].match(row.strip()) and not row.startswith(" "):
            if not row.startswith("package") and row.strip() not in imports:
                imports.append(row.strip())
        elif DECLARATION[sample.language].match(row):
            start = index
            opened = "{" in row and "}" not in row
            following = rows[index + 1] if index + 1 < len(rows) else ""
            if opened or following == "{":
                while not rows[index].startswith("}"):
                    index += 1
            declarations += rows[start : index + 1]
        else:
            statements.append(row)
        index += 1
    return imports, declarations, statements


def render(sample):
    imports, declarations, statements = split(sample)
    lines = [f"// {sample.where}"]
    if sample.language == "csharp":
        lines += imports + [f"namespace {sample.name};"] + declarations
        lines += ["public static class Entry { public static async Task Run() {", "await Task.CompletedTask;"]
        return "\n".join(lines + statements + ["} }", ""])
    lines += [f"package {sample.name}", "import System", "import System.Threading.Tasks"]
    lines += [row for row in imports if row not in ("import System", "import System.Threading.Tasks")] + declarations
    lines += ["public shared class Entry {", "public async func Run() {", "await Task.CompletedTask"]
    return "\n".join(lines + statements + ["}", "}", ""])


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def generate(samples, models):
    write(WORK / "Directory.Build.props", "<Project />\n")
    write(WORK / "Directory.Build.targets", "<Project />\n")
    references = "".join(
        f'<ProjectReference Include="{ROOT}/src/{name}/{name}.gsproj" />' for name in ("Hyperplane", "Hyperplane.Cider", "Hyperplane.Server")
    )
    cider = f'<Import Project="{ROOT}/build/CiderVersion.props" />'
    packages = '<PackageReference Include="Cider.NET" Version="$(CiderPackageVersion)" /><PackageReference Include="Cider.Native" Version="$(CiderPackageVersion)" ExcludeAssets="build;buildTransitive" />'
    runtime = (
        '<PackageReference Include="Cider.Native.Runtime.$(NETCoreSdkRuntimeIdentifier)" Version="$(CiderPackageVersion)" />' if models else ""
    )
    # Cider 0.1.62's LlamaSession needs this assembly. Only .gsproj hosts reference it implicitly.
    sdk = json.loads((ROOT / "global.json").read_text())["msbuild-sdks"]["Gsharp.NET.Sdk"]
    channels = (
        f'<PackageReference Include="Gsharp.NET.Sdk" Version="{sdk}" GeneratePathProperty="true" PrivateAssets="all" ExcludeAssets="all" />'
        '<Reference Include="Gsharp.Runtime.Channels" HintPath="$(PkgGsharp_NET_Sdk)/tools/channels/Gsharp.Runtime.Channels.dll" />'
    )
    common = "<TargetFramework>net10.0</TargetFramework><Nullable>enable</Nullable><ImplicitUsings>enable</ImplicitUsings><IsPackable>false</IsPackable><EnableSourceControlManagerQueries>false</EnableSourceControlManagerQueries>"
    write(
        WORK / "gs" / "Samples.gsproj",
        f'<Project Sdk="Gsharp.NET.Sdk">{cider}<PropertyGroup><OutputType>Library</OutputType>{common}</PropertyGroup>'
        f"<ItemGroup>{references}{packages}</ItemGroup></Project>\n",
    )
    write(
        WORK / "cs" / "Runner.csproj",
        f'<Project Sdk="Microsoft.NET.Sdk">{cider}<PropertyGroup><OutputType>Exe</OutputType>{common}</PropertyGroup>'
        f'<ItemGroup>{references}<ProjectReference Include="../gs/Samples.gsproj" />{packages}{runtime}{channels}</ItemGroup></Project>\n',
    )
    wanted = set()
    for sample in samples:
        folder, extension = ("cs", "cs") if sample.language == "csharp" else ("gs", "gs")
        path = WORK / folder / f"{sample.name}.{extension}"
        wanted.add(path)
        write(path, render(sample))
    if not any(sample.language == "gsharp" for sample in samples):
        path = WORK / "gs" / "Empty.gs"
        wanted.add(path)
        write(path, "package Empty\n\npublic class Nothing {}\n")
    runnable = [s for s in samples if "run" in s.flags or (models and "model" in s.flags)]
    cases = "\n".join(f'await Runner.One("{s.name}", {s.name}.Entry.Run);' for s in runnable)
    path = WORK / "cs" / "Main.cs"
    wanted.add(path)
    write(
        path,
        "using System.Globalization;\nusing System.Text.Json;\nvar real = Console.Out;\n"
        + 'CultureInfo.DefaultThreadCurrentCulture = CultureInfo.CurrentCulture = new CultureInfo("en-US");\n'
        + cases
        + """
Console.SetOut(real);
foreach (var result in Runner.Results) Console.WriteLine("@@" + JsonSerializer.Serialize(result));

static class Runner
{
    public static readonly List<string[]> Results = [];
    public static async Task One(string name, Func<Task> body)
    {
        var writer = new StringWriter();
        Console.SetOut(writer);
        Directory.SetCurrentDirectory(Directory.CreateTempSubdirectory("site-sample-").FullName);
        string error = "";
        try { await body(); } catch (Exception e) { error = e.ToString(); }
        Results.Add([name, writer.ToString(), error]);
    }
}
""",
    )
    for folder in ("cs", "gs"):
        for stale in (WORK / folder).glob("*.[cg]s"):
            if stale not in wanted:
                stale.unlink()
    return runnable


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--only", default="", help="check pages whose path contains TEXT")
    parser.add_argument("--models", action="store_true", help="also run samples that need a local model")
    parser.add_argument("--work", type=pathlib.Path, help="scratch directory (default out/website-samples)")
    args = parser.parse_args()
    global WORK
    WORK = (args.work or WORK).resolve()

    pages = [p for p in sorted(DOCS.rglob("*.md*")) if args.only in str(p.relative_to(DOCS))]
    samples = [sample for page in pages for sample in read_samples(page)]
    if not samples:
        raise SystemExit("no samples found")
    runnable = generate(samples, args.models)
    print(f"compiling {len(samples)} samples from {len(pages)} pages, running {len(runnable)}", flush=True)
    # Parallel runs share the obj directories under src.
    with open(WORK.parent / "website-samples.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build = subprocess.run(
            ["dotnet", "build", str(WORK / "cs" / "Runner.csproj"), "-c", "Release", "-v", "q", "--nologo", "-clp:NoSummary"],
            cwd=ROOT, capture_output=True, text=True,
        )
    if build.returncode:
        by_name = {sample.name: sample.where for sample in samples}
        errors = sorted({line.strip() for line in build.stdout.splitlines() if "error" in line})
        for error in errors:
            name = re.search(r"/([\w]+)\.[cg]s\(", error)
            print(f"{by_name.get(name[1], '') if name else ''}\n  {error}")
        print(build.stderr, file=sys.stderr)
        return 1

    if not runnable:
        print("ok")
        return 0
    run = subprocess.run(["dotnet", str(WORK / "cs" / "bin" / "Release" / "net10.0" / "Runner.dll")], capture_output=True, text=True)
    results = {row[0]: row[1:] for row in (json.loads(line[2:]) for line in run.stdout.splitlines() if line.startswith("@@"))}
    failed = 0
    for sample in runnable:
        output, error = results.get(sample.name, ["", f"no result; the runner stopped early\n{run.stderr[-2000:]}"])
        if error:
            failed += 1
            print(f"FAIL {sample.where} ({sample.language})\n{error}")
        elif "model" in sample.flags:
            # Weights, kernels and devices differ, so model output is shown, not asserted.
            print(f"model {sample.where} ({sample.language})\n{output}")
        elif output.strip() != sample.expected:
            failed += 1
            print(f"FAIL {sample.where} ({sample.language})\n--- expected\n{sample.expected}\n--- actual\n{output.strip()}")
    print(f"{len(runnable) - failed} of {len(runnable)} runs ok")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
