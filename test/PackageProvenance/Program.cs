using System.IO.Compression;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Text.RegularExpressions;

if (args.Length is < 2 or > 3)
    throw new ArgumentException("Usage: PackageProvenance <package-directory> <full-source-commit|none> [package-id]");

var assemblies = new Dictionary<string, string>
{
    ["Hyperplane.NET"] = "lib/net10.0/Hyperplane.dll",
    ["Hyperplane.Cider"] = "lib/net10.0/Hyperplane.Cider.dll",
    ["Hyperplane.Server"] = "tools/net10.0/any/Hyperplane.Server.dll",
};
if (args.Length == 3 && !assemblies.ContainsKey(args[2]))
    throw new ArgumentException($"Unknown package {args[2]}");

foreach (var (package, assembly) in assemblies)
{
    if (args.Length == 3 && args[2] != package) continue;
    var file = Directory.GetFiles(args[0], package + ".*.nupkg").Single();
    using var zip = ZipFile.OpenRead(file);
    using var stream = zip.GetEntry(assembly)?.Open() ?? throw new Exception($"{file}: missing {assembly}");
    using var memory = new MemoryStream();
    stream.CopyTo(memory);
    memory.Position = 0;
    using var pe = new PEReader(memory);
    var reader = pe.GetMetadataReader();
    var versions = new List<string?>();
    foreach (var handle in reader.GetAssemblyDefinition().GetCustomAttributes())
    {
        var attribute = reader.GetCustomAttribute(handle);
        if (attribute.Constructor.Kind != HandleKind.MemberReference) continue;
        var parent = reader.GetMemberReference((MemberReferenceHandle)attribute.Constructor).Parent;
        if (parent.Kind != HandleKind.TypeReference) continue;
        var type = reader.GetTypeReference((TypeReferenceHandle)parent);
        if (reader.GetString(type.Namespace) != "System.Reflection" ||
            reader.GetString(type.Name) != "AssemblyInformationalVersionAttribute") continue;
        var blob = reader.GetBlobReader(attribute.Value);
        if (blob.ReadUInt16() != 1) throw new Exception($"{file}: invalid attribute");
        versions.Add(blob.ReadSerializedString());
    }

    if (versions.Count != 1 || versions[0] is not string version)
        throw new Exception($"{file}: expected one informational version, found {string.Join(", ", versions)}");
    var metadata = version.Contains('+') ? version.Split('+', 2)[1].Split('.') : [];
    var valid = args[1] == "none"
        ? !metadata.Any(part => Regex.IsMatch(part, @"\A[0-9a-f]{40}(?:[0-9a-f]{24})?\z"))
        : metadata.Contains(args[1]);
    if (!valid)
        throw new Exception($"{file}: expected informational version with full commit {args[1]}, found {string.Join(", ", versions)}");
    Console.WriteLine($"{package}: {version}");
}
