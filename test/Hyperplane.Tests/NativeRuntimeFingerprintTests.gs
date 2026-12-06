package Hyperplane.Tests

import Hyperplane
import Hyperplane.Cider
import System
import System.IO
import Xunit

public class NativeRuntimeFingerprintTests {
    private func WriteLibraries(directory string) {
        Directory.CreateDirectory(directory)
        File.WriteAllText(Path.Combine(directory, "llama"), "llama")
        File.WriteAllText(Path.Combine(directory, "ggml"), "ggml")
        File.WriteAllText(Path.Combine(directory, "ggml-base"), "ggml-base")
        File.WriteAllText(Path.Combine(directory, "cpu"), "cpu")
        File.WriteAllText(Path.Combine(directory, "vulkan"), "vulkan")
    }

    private func CorePaths(directory string)[]string? -> []string? {
        Path.Combine(directory, "llama"),
        Path.Combine(directory, "ggml"),
        Path.Combine(directory, "ggml-base")
    }

    private func Backends(directory string, reversed bool = false)[]NativeBackendFile {
        let cpu = NativeBackendFile("CPU", Path.Combine(directory, "cpu"))
        let gpu = NativeBackendFile("Vulkan", Path.Combine(directory, "vulkan"))
        return if reversed {
            []NativeBackendFile{gpu, cpu}
        } else {
            []NativeBackendFile{cpu, gpu}
        }
    }

    private func Fingerprint(
        directory string,
        build string? = "b12977",
        commit string? = "1579b0254",
        reversed bool = false
    ) string? -> NativeRuntimeFingerprint
        .Create(
        build,
        commit,
        "llama-version",
        "ggml-version",
        CorePaths(directory),
        true,
        Backends(directory, reversed)
    )

    @Fact
    public func FingerprintsArePathIndependentAndRegistryOrderIndependent() {
        let root = Path.Combine(Path.GetTempPath(), "hyperplane-runtime-" + Guid.NewGuid().ToString("N"))
        try {
            let first = Path.Combine(root, "first")
            let second = Path.Combine(root, "second")
            WriteLibraries(first)
            WriteLibraries(second)
            let a = Fingerprint(first)
            let b = Fingerprint(second, reversed: true)
            Assert.NotNull(a)
            Assert.Equal(a, b)
            Assert.DoesNotContain(root, a!!)
            Assert.True(ReaderIdentity("digest", "last", 8, a, "cpu", 128, 128, "truncate", "", true).Complete)
        } finally {
            if Directory.Exists(root) {
                Directory.Delete(root, true)
            }
        }
    }

    @Fact
    public func BuildCommitAndLoadedBinaryChangesSeparateIdentities() {
        let root = Path.Combine(Path.GetTempPath(), "hyperplane-runtime-" + Guid.NewGuid().ToString("N"))
        try {
            WriteLibraries(root)
            let old = Fingerprint(root, "b12110", "cd959bae9")
            let current = Fingerprint(root)
            Assert.NotNull(old)
            Assert.NotNull(current)
            Assert.NotEqual(old, current)
            let oldReader = ReaderIdentity("digest", "last", 8, old, "cpu", 128, 128, "truncate", "", true)
            let currentReader = ReaderIdentity("digest", "last", 8, current, "cpu", 128, 128, "truncate", "", true)
            Assert.True(oldReader.Complete)
            Assert.True(currentReader.Complete)
            Assert.NotEqual(EmbeddingKeys.ReaderKey(oldReader, "text"), EmbeddingKeys.ReaderKey(currentReader, "text"))
            File.WriteAllText(Path.Combine(root, "cpu"), "other CPU build")
            Assert.NotEqual(current, Fingerprint(root))
            File.WriteAllText(Path.Combine(root, "cpu"), "cpu")
            File.WriteAllText(Path.Combine(root, "ggml-base"), "other ggml build")
            Assert.NotEqual(current, Fingerprint(root))
        } finally {
            if Directory.Exists(root) {
                Directory.Delete(root, true)
            }
        }
    }

    @Fact
    public func MissingLibrariesOrRegistryFailClosed() {
        let root = Path.Combine(Path.GetTempPath(), "hyperplane-runtime-" + Guid.NewGuid().ToString("N"))
        try {
            WriteLibraries(root)
            Assert.Null(Fingerprint(root, nil, nil))
            Assert.Null(Fingerprint(root, nil, "unknown"))
            Assert.Null(Fingerprint(root, nil, "UNKNOWN"))
            let unknownBuild = Fingerprint(root, nil, "custom-commit")
            Assert.NotNull(unknownBuild)
            Assert.True(
                ReaderIdentity("digest", "last", 8, unknownBuild, "cpu", 128, 128, "truncate", "", true).Complete
            )
            Assert.Null(
                NativeRuntimeFingerprint.Create(nil, "commit", nil, nil, CorePaths(root), false, Backends(root))
            )
            Assert.Null(
                NativeRuntimeFingerprint.Create(nil, "commit", nil, nil, CorePaths(root), true, []NativeBackendFile{})
            )
            Assert.Null(
                NativeRuntimeFingerprint.Create(
                    nil,
                    "commit",
                    nil,
                    nil,
                    []string? {nil, Path.Combine(root, "ggml"), Path.Combine(root, "ggml-base")},
                    true,
                    Backends(root)
                )
            )
            Assert.Null(
                NativeRuntimeFingerprint.Create(
                    nil,
                    "commit",
                    nil,
                    nil,
                    []string? {"llama", Path.Combine(root, "ggml"), Path.Combine(root, "ggml-base")},
                    true,
                    Backends(root)
                )
            )
            Assert.Null(
                NativeRuntimeFingerprint.Create(
                    nil,
                    "commit",
                    nil,
                    nil,
                    CorePaths(root),
                    true,
                    []NativeBackendFile{NativeBackendFile("CPU", "cpu")}
                )
            )
            File.Delete(Path.Combine(root, "cpu"))
            Assert.Null(Fingerprint(root))
        } finally {
            if Directory.Exists(root) {
                Directory.Delete(root, true)
            }
        }
    }
}
