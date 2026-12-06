using Cider.Native;

namespace Hyperplane.ReaderParity;

internal static class ReaderParityArguments
{
    internal static LlamaDeviceOptions Device(string[] args)
    {
        if (args.Length is < 4 or > 5)
            throw new ArgumentException("Usage: ReaderParity <gguf> <head-dir> <cases.json> <reference-vectors.json> [device-name=cpu]");

        var name = args.Length == 5 ? args[4] : "cpu";
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Device must be 'cpu' or an explicit GPU device name.", nameof(args));

        return string.Equals(name.Trim(), "cpu", StringComparison.OrdinalIgnoreCase)
            ? LlamaDeviceOptions.ExplicitCpu()
            : LlamaDeviceOptions.ExplicitGpu(name);
    }
}
