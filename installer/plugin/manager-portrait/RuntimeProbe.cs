using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text.RegularExpressions;

namespace Kitshot.ManagerPortrait;

internal sealed class ProbeFault : Exception
{
    internal string Stage { get; }

    internal ProbeFault(string stage, Exception cause = null) : base(stage, cause) => Stage = stage;
}

internal static class RuntimeProbe
{
    internal static bool IsSupportedPlatform(bool windowsX64, string loaderIdentity, string loaderDigest) =>
        windowsX64 && !string.IsNullOrWhiteSpace(loaderIdentity)
        && Regex.IsMatch(loaderDigest ?? "", @"\A[0-9a-fA-F]{64}\z");

    internal static string MetadataPath(string root) =>
        Path.Combine(root, "fm_Data", "il2cpp_data", "Metadata", "global-metadata.dat");

    internal static ProbeIdentity Identify(string root, Assembly loader, Assembly plugin)
    {
        var game = Path.Combine(root, "GameAssembly.dll");
        var exe = Path.Combine(root, "fm.exe");
        var metadata = MetadataPath(root);
        foreach (string path in new[] { game, exe, metadata, loader.Location, plugin.Location })
            RequireUnredirectedEntry(path);
        return new ProbeIdentity(ProbeEvidence.InstallationKey(CanonicalRoot(root)), ProbeEvidence.Digest(game),
            ProbeEvidence.Digest(exe), ProbeEvidence.Digest(metadata),
            loader.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "",
            ProbeEvidence.Digest(loader.Location), ProbeEvidence.Digest(plugin.Location), InteropStamp(root));
    }

    internal static string CanonicalRoot(string root)
    {
        var directory = new DirectoryInfo(Path.GetFullPath(root));
        if (directory.Parent == null)
            return directory.FullName;
        string actual = Path.Combine(CanonicalRoot(directory.Parent.FullName), directory.Name);
        return (File.GetAttributes(actual) & FileAttributes.ReparsePoint) != 0
            ? new DirectoryInfo(actual).ResolveLinkTarget(returnFinalTarget: true)?.FullName ?? actual : actual;
    }

    // The loader can wrap a file error in reflection and type initialization
    // exceptions. Only Win32 sharing and lock violations justify a retry.
    internal static bool IsFileContention(Exception error) =>
        error.GetBaseException() is IOException io
        && io.HResult is unchecked((int)0x80070020) or unchecked((int)0x80070021);

    private static T ReadPreflight<T>(string stage, Func<T> read)
    {
        try
        {
            return read();
        }
        catch (Exception error) when (error is not ProbeFault && ProbeEvidence.IsStorageError(error.GetBaseException())
            && !IsFileContention(error))
        {
            throw new ProbeFault(stage, error);
        }
    }

    private static void RequireUnredirectedEntry(string path)
    {
        if ((File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0)
            throw new ProbeFault("interop.redirected");
    }

    internal static long InteropStamp(string root)
    {
        string path = Path.Combine(root, "BepInEx", "interop", "assembly-hash.txt");
        try
        {
            // Windows returns FILETIME zero for a missing file. Avoid File.Exists,
            // which silently treats sharing failures as an absent cache.
            return File.GetLastWriteTimeUtc(path).ToFileTimeUtc();
        }
        catch (Exception error) when (ProbeEvidence.IsStorageError(error) && !IsFileContention(error))
        {
            // Keep a usable identity for reporting an unreadable cache.
            return 0L;
        }
    }

    internal static bool IsFm27Steam(string root) => IsFm27Steam(root, path =>
    {
        // Windows version-resource APIs may return an empty result if a writer
        // owns the file. Surface inability to read it as an I/O failure first.
        using var file = OpenSharedRead(path);
        var version = FileVersionInfo.GetVersionInfo(path);
        return (version.ProductName, version.ProductVersion);
    });

    internal static bool IsFm27Steam(string root, Func<string, (string Product, string Version)> fileVersion) =>
        ReadPreflight("hook.platform", () => CheckSteamFiles(root, fileVersion));

    private static bool CheckSteamFiles(string root, Func<string, (string Product, string Version)> fileVersion)
    {
        var directory = new DirectoryInfo(root);
        if (!string.Equals(directory.Parent?.Name, "common", StringComparison.OrdinalIgnoreCase)
            || !string.Equals(directory.Parent.Parent?.Name, "steamapps", StringComparison.OrdinalIgnoreCase))
            return false;
        string manifest = Path.Combine(directory.Parent.Parent.FullName, "appmanifest_4530370.acf");
        string build = Path.Combine(root, "fm_Data", "Plugins", "x86_64", "game_plugin.dll");
        RequireUnredirectedEntry(manifest);
        RequireUnredirectedEntry(build);
        string content;
        using (var file = OpenSharedRead(manifest))
        {
            if (file.Length > 65_536)
                return false;
            using var reader = new StreamReader(file);
            content = reader.ReadToEnd();
        }
        var version = fileVersion(build);
        return ReadSteamField(content, "appid") == "4530370"
            && ReadSteamField(content, "name") == "Football Manager 27"
            && string.Equals(ReadSteamField(content, "installdir"), directory.Name, StringComparison.OrdinalIgnoreCase)
            && version.Product == "Football Manager 27"
            && Regex.IsMatch(version.Version ?? "", @"\A27\.[0-9]+\.[0-9]+[.+][0-9]+\z");
    }

    private static FileStream OpenSharedRead(string path) =>
        new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);

    internal static string ReadSteamField(string content, string field)
    {
        var matches = Regex.Matches(content, "\"" + field + "\"\\s+\"([^\"\\r\\n]+)\"", RegexOptions.IgnoreCase);
        return matches.Count == 1 ? matches[0].Groups[1].Value : null;
    }

    internal static string ValidateInterop(string root, string loaderRoot, string gameData, string processName,
        Assembly loader)
    {
        try
        {
            const BindingFlags members = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static;
            Type manager = loader.GetType("BepInEx.Unity.IL2CPP.Il2CppInteropManager");
            if (manager == null)
                throw new ProbeFault("hook.interop");

            string ReadPath(string name) => ReadInteropString(manager.GetProperty(name, members), null);
            FieldInfo metadataField = manager.GetField("GlobalMetadataPath", members);
            object metadataSetting = metadataField?.GetValue(null);
            if (metadataSetting == null)
                throw new ProbeFault("hook.interop");
            string configuredMetadata = ReadInteropString(metadataField.FieldType.GetProperty("Value",
                BindingFlags.Public | BindingFlags.Instance), metadataSetting);
            configuredMetadata = Path.Combine(root, configuredMetadata.Replace("{BepInEx}", loaderRoot)
                .Replace("{GameDataPath}", gameData).Replace("{ProcessName}", processName));

            MethodInfo computeHash = manager.GetMethod("ComputeHash", members, null, Type.EmptyTypes, null);
            if (computeHash == null || computeHash.IsGenericMethod || computeHash.ReturnType != typeof(string)
                || (computeHash.CallingConvention & CallingConventions.VarArgs) != 0)
                throw new ProbeFault("hook.interop");

            return ValidateInteropFiles(root, ReadPath("GameAssemblyPath"), configuredMetadata,
                ReadPath("IL2CPPInteropAssemblyPath"), ReadPath("HashPath"), () =>
                {
                    string checksum = (string)computeHash.Invoke(null, null);
                    if (string.IsNullOrWhiteSpace(checksum))
                        throw new ProbeFault("hook.interop");
                    return checksum;
                });
        }
        catch (Exception error) when (error is not ProbeFault && !IsFileContention(error))
        {
            // Reflection failures, including ambiguous members and throwing getters, are
            // loader incompatibilities. Sharing violations remain retryable preflight I/O.
            throw new ProbeFault("hook.interop", error);
        }
    }

    private static string ReadInteropString(PropertyInfo property, object instance)
    {
        MethodInfo getter = property?.GetGetMethod(nonPublic: true);
        if (getter == null || property.PropertyType != typeof(string) || property.GetIndexParameters().Length != 0
            || getter.IsStatic != (instance == null))
            throw new ProbeFault("hook.interop");

        string value = (string)getter.Invoke(instance, null);
        if (string.IsNullOrWhiteSpace(value))
            throw new ProbeFault("hook.interop");
        return value;
    }

    internal static string ValidateInteropFiles(string root, string gamePath, string metadataPath,
        string interopPath, string hashPath, Func<string> computeHash) =>
        ReadPreflight("interop.stale-cache", () =>
            CheckCacheFiles(root, gamePath, metadataPath, interopPath, hashPath, computeHash));

    private static string CheckCacheFiles(string root, string gamePath, string metadataPath,
        string interopPath, string hashPath, Func<string> computeHash)
    {
        string game = Path.Combine(root, "GameAssembly.dll");
        string metadata = MetadataPath(root);
        string cache = Path.Combine(root, "BepInEx", "interop");
        string cacheStamp = Path.Combine(cache, "assembly-hash.txt");
        if (!SamePath(gamePath, game) || !SamePath(metadataPath, metadata)
            || !SamePath(interopPath, cache) || !SamePath(hashPath, cacheStamp))
            throw new ProbeFault("interop.redirected");
        foreach (string entry in new[] { Path.GetDirectoryName(cache), cache, cacheStamp })
            RequireUnredirectedEntry(entry);

        if (new FileInfo(cacheStamp).Length != 32)
            throw new ProbeFault("interop.stale-cache");

        // Use the exact loader's current cache algorithm. Its checksum omits metadata;
        // require the entire generated set to postdate both of its game inputs as well.
        string expected = computeHash();
        DateTime earliest = File.GetLastWriteTimeUtc(game);
        DateTime metadataTime = File.GetLastWriteTimeUtc(metadata);
        if (metadataTime > earliest)
            earliest = metadataTime;
        DateTime latest = File.GetLastWriteTimeUtc(cacheStamp);
        if (!CacheMatches(File.ReadAllText(cacheStamp), expected, earliest, latest))
            throw new ProbeFault("interop.stale-cache");
        foreach (string assembly in Directory.EnumerateFiles(cache, "*.dll"))
        {
            RequireUnredirectedEntry(assembly);
            if (!InGeneration(File.GetLastWriteTimeUtc(assembly), earliest, latest))
                throw new ProbeFault("interop.mixed-cache");
        }
        return cache;
    }

    internal static bool CacheMatches(string recorded, string computed, DateTime earliest, DateTime stamp) =>
        recorded?.Length == 32 && recorded == computed && InGeneration(stamp, earliest, stamp);

    internal static bool InGeneration(DateTime timestamp, DateTime earliest, DateTime stamp) =>
        timestamp >= earliest && timestamp <= stamp;

    internal static Assembly LoadInterop(string name, string cache, string core)
    {
        string expected = Path.Combine(name is "Il2CppInterop.Runtime" or "Il2CppInterop.Common" ? core : cache, name + ".dll");
        RequireUnredirectedEntry(expected);
        Assembly assembly = Assembly.Load(new AssemblyName(name));
        VerifyAssemblyOrigin(name, expected, assembly, AppDomain.CurrentDomain.GetAssemblies());
        return assembly;
    }

    internal static void VerifyAssemblyOrigin(string name, string expected, Assembly assembly, Assembly[] loadedAssemblies)
    {
        foreach (Assembly loaded in loadedAssemblies)
        {
            if (loaded != assembly && loaded.GetName().Name == name)
                throw new ProbeFault("interop.mixed-assemblies");
        }
        if (!SamePath(assembly.Location, expected))
            throw new ProbeFault("interop.assembly-origin");
    }

    private static bool SamePath(string actual, string expected) =>
        !string.IsNullOrEmpty(actual) && Path.IsPathFullyQualified(actual)
        && string.Equals(Path.GetFullPath(actual), expected, StringComparison.OrdinalIgnoreCase);
}
