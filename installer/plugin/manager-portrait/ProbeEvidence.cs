using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;

namespace Kitshot.ManagerPortrait;

internal sealed record ProbeIdentity(
    string installation_key, string game_assembly_sha256, string fm_exe_sha256, string metadata_sha256,
    string loader_identity, string loader_sha256, string dll_sha256, long interop_stamp);

internal sealed record ProbeResult(
    int schema, int probe_revision, string installation_key, string game_assembly_sha256,
    string fm_exe_sha256, string metadata_sha256, string loader_identity, string loader_sha256,
    string dll_sha256, long interop_stamp, string state, string stage, int pid)
{
    internal bool Matches(ProbeIdentity identity) =>
        schema == ProbeEvidence.Schema && probe_revision == ProbeEvidence.Revision
        && installation_key == identity.installation_key && game_assembly_sha256 == identity.game_assembly_sha256
        && fm_exe_sha256 == identity.fm_exe_sha256 && metadata_sha256 == identity.metadata_sha256
        && loader_identity == identity.loader_identity && loader_sha256 == identity.loader_sha256
        && dll_sha256 == identity.dll_sha256 && interop_stamp == identity.interop_stamp && pid > 0
        && StageMatches(state, stage);

    internal static bool StageMatches(string state, string stage) => state switch
    {
        "pending" => stage == "binding.awaiting-opportunity",
        "checking" => stage is "hook.patch" or "resource.open" or "assign.widget",
        "assigned" => stage == "binding.assigned",
        "incompatible" => stage is "hook.platform" or "hook.interop" or "hook.patch"
            or "interop.redirected" or "interop.stale-cache" or "interop.mixed-cache" or "interop.mixed-assemblies"
            or "interop.assembly-origin" or "interop.signature" or "interop.collection-signature"
            or "interop.native-type" or "interop.hook-pointer" or "interop.native-hook" or "interop.ambiguous-native-hook",
        "failed" => stage is "session.interrupted" or "hook.arguments" or "target.describe" or "resource.subsystem"
            or "resource.open" or "binding.watch" or "binding.poll" or "binding.detach"
            or "assign.warm" or "assign.widget-rejected" or "assign.binding-changed",
        _ => false,
    };
}

internal sealed class ProbeEvidence : IDisposable
{
    internal const int Schema = 1;
    internal const int Revision = 1;
    private const int Limit = 4096;

    private readonly string path;
    private readonly ProbeIdentity identity;
    private readonly FileStream writerLock;
    private ProbeResult result;
    private ProbeResult checkpoint;

    private ProbeEvidence(string path, ProbeIdentity identity, FileStream writerLock)
    {
        this.path = path;
        this.identity = identity;
        this.writerLock = writerLock;
        result = Read(path, identity);
        checkpoint = Read(writerLock, identity);
    }

    internal bool IsBlocked => result?.state is "failed" or "incompatible";
    internal bool IsChecking => result?.state == "checking";
    internal bool IsAssigned => result?.state == "assigned";

    internal bool Prepare()
    {
        // A successful writer lock acquisition proves no other plugin session owns
        // the checkpoint. A prior "checking" result therefore means interruption.
        if (checkpoint?.state == "checking")
            Begin("failed", "session.interrupted");
        if (checkpoint?.state is "failed" or "incompatible")
            Write(checkpoint.state, checkpoint.stage);
        ClearCheckpoint();
        return !IsBlocked;
    }

    internal static string Digest(string file)
    {
        using var stream = File.OpenRead(file);
        using var hash = SHA256.Create();
        return Hex(hash.ComputeHash(stream));
    }

    internal static string InstallationKey(string canonicalRoot)
    {
        char[] path = Path.TrimEndingDirectorySeparator(Path.GetFullPath(canonicalRoot)).Replace('/', '\\').ToCharArray();
        for (int index = 0; index < path.Length; index++)
        {
            if (path[index] is >= 'A' and <= 'Z')
                path[index] = (char)(path[index] + ('a' - 'A'));
        }
        return Hex(SHA256.HashData(Encoding.UTF8.GetBytes(path)));
    }

    private static string Hex(byte[] bytes) => Convert.ToHexString(bytes).ToLowerInvariant();

    internal static void RequireRegularPath(string path, bool allowMissing = false)
    {
        string absolute = Path.GetFullPath(path);
        for (string ancestor = absolute; ancestor != null; ancestor = Path.GetDirectoryName(ancestor))
        {
            FileAttributes attributes;
            try
            {
                attributes = File.GetAttributes(ancestor);
            }
            catch (Exception error) when (allowMissing && error is FileNotFoundException or DirectoryNotFoundException)
            {
                continue;
            }
            if ((attributes & FileAttributes.ReparsePoint) != 0
                || (ancestor != absolute && (attributes & FileAttributes.Directory) == 0))
                throw new IOException("Unsafe path for manager-portrait probe.");
        }
    }

    internal static ProbeEvidence Open(string localApplicationData, string gameRoot, ProbeIdentity identity)
    {
        if (!Path.IsPathFullyQualified(localApplicationData) || !Path.IsPathFullyQualified(gameRoot))
            throw new IOException("Missing absolute local application-data or FM root.");
        string folder = Path.GetFullPath(Path.Combine(localApplicationData, "Kitshot", "manager-portrait"));
        string prefix = Path.TrimEndingDirectorySeparator(Path.GetFullPath(gameRoot)) + Path.DirectorySeparatorChar;
        if ((folder + Path.DirectorySeparatorChar).StartsWith(prefix, StringComparison.OrdinalIgnoreCase)
            || identity.installation_key != InstallationKey(gameRoot))
            throw new IOException("Unsafe manager-portrait evidence destination.");
        RequireRegularPath(folder, allowMissing: true);
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, identity.installation_key + ".json");
        string lockPath = path + ".lock";
        RequireRegularPath(lockPath, allowMissing: true);
        var writerLock = new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        try
        {
            RequireRegularPath(path, allowMissing: true);
            return new ProbeEvidence(path, identity, writerLock);
        }
        catch
        {
            writerLock.Dispose();
            throw;
        }
    }

    private static ProbeResult Read(string path, ProbeIdentity identity)
    {
        try
        {
            using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            return Read(file, identity);
        }
        catch (FileNotFoundException)
        {
            return null;
        }
    }

    private static ProbeResult Read(Stream file, ProbeIdentity identity)
    {
        if (file.Length == 0 || file.Length > Limit)
            return null;
        try
        {
            using var json = JsonDocument.Parse(file, new JsonDocumentOptions { MaxDepth = 2 });
            if (json.RootElement.ValueKind != JsonValueKind.Object)
                return null;
            var fields = new HashSet<string>(StringComparer.Ordinal);
            foreach (JsonProperty field in json.RootElement.EnumerateObject())
            {
                if (!fields.Add(field.Name) || field.Name is not
                    ("schema" or "probe_revision" or "installation_key" or "game_assembly_sha256" or "fm_exe_sha256"
                    or "metadata_sha256" or "loader_identity" or "loader_sha256" or "dll_sha256"
                    or "interop_stamp" or "state" or "stage" or "pid"))
                    return null;
            }
            if (fields.Count != 13)
                return null;
            var result = json.RootElement.Deserialize<ProbeResult>();
            return result?.Matches(identity) == true ? result : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private ProbeResult Outcome(string state, string stage)
    {
        var next = new ProbeResult(Schema, Revision, identity.installation_key, identity.game_assembly_sha256,
            identity.fm_exe_sha256, identity.metadata_sha256, identity.loader_identity, identity.loader_sha256,
            identity.dll_sha256, identity.interop_stamp, state, stage, Environment.ProcessId);
        if (!next.Matches(identity))
            throw new ArgumentException("Invalid manager-portrait probe outcome.");
        return next;
    }

    internal void Begin(string state, string stage)
    {
        if (state == checkpoint?.state && stage == checkpoint.stage)
            return;
        ProbeResult next = Outcome(state, stage);
        // Truncation, serialization or flush can fail after changing the file.
        // Deduplicate only a checkpoint known to have reached disk.
        checkpoint = null;
        writerLock.SetLength(0);
        writerLock.Position = 0;
        JsonSerializer.Serialize(writerLock, next);
        writerLock.Flush(flushToDisk: true);
        checkpoint = next;
    }

    internal void ClearCheckpoint()
    {
        checkpoint = null;
        if (writerLock.Length == 0)
            return;
        writerLock.SetLength(0);
        writerLock.Flush(flushToDisk: true);
    }

    internal void Write(string state, string stage)
    {
        if (state == result?.state && stage == result.stage && result.pid == Environment.ProcessId)
            return;
        ProbeResult next = Outcome(state, stage);
        RequireRegularPath(path, allowMissing: true);
        string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        bool created = false;
        try
        {
            using (var file = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                created = true;
                JsonSerializer.Serialize(file, next);
                file.Flush(flushToDisk: true);
            }
            ReplaceWithRetry(temporary);

            created = false;
            result = next;
        }
        finally
        {
            if (created)
                File.Delete(temporary);
        }
    }

    internal static bool IsStorageError(Exception error) => error is IOException or UnauthorizedAccessException;

    private void ReplaceWithRetry(string temporary)
    {
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                File.Move(temporary, path, overwrite: true);
                return;
            }
            catch (Exception error) when (attempt < 2 && IsStorageError(error)
                && (error.HResult & 0xffff) is 5 or 32 or 33)
            {
                Thread.Sleep(attempt == 0 ? 2 : 8);
            }
        }
    }

    public void Dispose() => writerLock.Dispose();
}
