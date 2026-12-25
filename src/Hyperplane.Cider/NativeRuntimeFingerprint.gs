package Hyperplane.Cider

import Cider.Native
import Hyperplane
import System
import System.Collections.Generic
import System.Globalization
import System.IO
import System.Security
import System.Security.Cryptography
import System.Text.Json.Nodes

internal data class NativeBackendFile(Name string, Path string?)

internal shared class NativeRuntimeFingerprint {
    internal func Capture(placement LlamaPlacement) string? {
        try {
            let runtime = LlamaRuntime.Identity()
            let backends = List[NativeBackendFile]()
            for backend in runtime.Backends {
                backends.Add(NativeBackendFile(backend.Name, backend.LibraryPath))
            }
            let modules = backends.ToArray()
            if !MatchesPlacement(placement, modules) {
                return nil
            }
            return Create(
                runtime.LlamaBuild,
                runtime.GgmlCommit,
                runtime.LlamaVersion,
                runtime.GgmlVersion,
                []string? {runtime.LlamaLibraryPath, runtime.GgmlLibraryPath, runtime.GgmlBaseLibraryPath},
                runtime.BackendRegistryAvailable,
                modules
            )
        } catch (DllNotFoundException) {
            return nil
        } catch (EntryPointNotFoundException) {
            return nil
        } catch (InvalidOperationException) {
            return nil
        } catch (NotSupportedException) {
            return nil
        } catch (SecurityException) {
            return nil
        }
    }

    internal func MatchesPlacement(placement LlamaPlacement, modules[]NativeBackendFile) bool {
        if placement.LlamaChoosesDevices {
            return false
        }
        let registered = HashSet[string](StringComparer.OrdinalIgnoreCase)
        for module in modules {
            registered.Add(module.Name)
        }
        if !placement.UsesGpu {
            return registered.Contains("CPU")
        }
        for device in placement.Devices {
            if !registered.Contains(device.BackendName) || String.IsNullOrWhiteSpace(device.Name) || device.Name.Equals(
                "unknown",
                StringComparison.OrdinalIgnoreCase
            ) {
                return false
            }
        }
        return placement.Devices.Length > 0
    }

    internal func Create(
        build string?,
        commit string?,
        llamaVersion string?,
        ggmlVersion string?,
        corePaths[]string?,
        registryAvailable bool,
        backends[]NativeBackendFile
    ) string? {
        if String.IsNullOrWhiteSpace(commit) || String.Equals(commit, "unknown", StringComparison.OrdinalIgnoreCase) ||
            corePaths.Length != 3 ||
            !registryAvailable ||
            backends.Length == 0 {
            return nil
        }
        try {
            let libraries = JsonArray()
            for candidate in corePaths {
                guard let path = candidate && Path.IsPathFullyQualified(path) else {
                    return nil
                }
                Js.Add(libraries, JsonValue.Create(Hashing.Sha256File(path)))
            }
            let entries = List[string]()
            for backend in backends {
                if String.IsNullOrWhiteSpace(backend.Name) {
                    return nil
                }
                guard let path = backend.Path && Path.IsPathFullyQualified(path) else {
                    return nil
                }
                entries.Add(
                    backend.Name.Length.ToString(CultureInfo.InvariantCulture) +
                        ":" +
                        backend.Name +
                        ":" +
                        Hashing.Sha256File(path)
                )
            }
            entries.Sort(StringComparer.Ordinal)
            let modules = JsonArray()
            for entry in entries {
                Js.Add(modules, JsonValue.Create(entry))
            }
            let descriptor = JsonObject()
            descriptor["llama_build"] = build
            descriptor["ggml_commit"] = commit
            descriptor["llama_version"] = llamaVersion
            descriptor["ggml_version"] = ggmlVersion
            descriptor["libraries"] = libraries
            descriptor["backends"] = modules
            let buildName = if let known = build && !String.IsNullOrWhiteSpace(known) {
                known
            } else {
                "unknown"
            }
            return "cider-native-runtime/v1/" + buildName + "/" + commit + "/" + CanonicalJson.Sha256(descriptor)
        } catch (IOException) {
            return nil
        } catch (UnauthorizedAccessException) {
            return nil
        } catch (SecurityException) {
            return nil
        } catch (ArgumentException) {
            return nil
        } catch (NotSupportedException) {
            return nil
        } catch (CryptographicException) {
            return nil
        }
    }
}
