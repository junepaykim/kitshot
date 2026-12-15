using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Security.Cryptography;
using BepInEx;
using BepInEx.Unity.IL2CPP;
using HarmonyLib;

[assembly: TargetFramework(".NETCoreApp,Version=v6.0", FrameworkDisplayName = ".NET 6.0")]
[assembly: AssemblyVersion("1.0.1.0")]
[assembly: AssemblyFileVersion("1.0.1.0")]
[assembly: AssemblyInformationalVersion(Kitshot.ManagerPortrait.Plugin.Version)]

namespace Kitshot.ManagerPortrait;

[BepInPlugin(Id, "Kitshot Manager Portrait", Version)]
[BepInProcess("fm.exe")]
public sealed class Plugin : BasePlugin
{
    public const string Id = "kitshot.managerportrait";
    internal const string Version = "1.0.1";

    private static Plugin active;
    private readonly Dictionary<IntPtr, Request> requests = new();
    private RetirementQueue retirement;
    private Fm27 fm;
    private Harmony harmony;
    private int uiThread;
    private bool restoring;
    private readonly OutcomeThrottle outcomes = new();

    public override void Load()
    {
        string stage = "hook.compatibility";
        try
        {
            if (!IsCompatible())
            {
                Trace("hook.incompatible-build", 0);
                return;
            }
            stage = "hook.interop";
            fm = new Fm27(Trace);
            retirement = new RetirementQueue(
                requests.ContainsKey, TryRetire, WatchRetirement,
                () => Environment.CurrentManagedThreadId == uiThread,
                () => Environment.TickCount64, Warn);
            harmony = new Harmony(Id);
            stage = "hook.patch";
            harmony.Patch(fm.Hook, prefix: new HarmonyMethod(typeof(Plugin), nameof(Prefix)));
            uiThread = Environment.CurrentManagedThreadId;
            active = this;
            Trace("hook.active", 0);
        }
        catch (Exception error)
        {
            Warn(stage, 0, error);
            Unload();
        }
    }

    public override bool Unload()
    {
        // The game performs UI work on its main thread. Retain the hook if another
        // thread attempts a dynamic unload, since it cannot safely touch native UI.
        if ((requests.Count > 0 || retirement?.HasWork == true)
            && Environment.CurrentManagedThreadId != uiThread)
            return false;

        foreach (Request request in new List<Request>(requests.Values))
            Finish(request, RetirementMode.RestoreOrRestartVanilla);
        if (retirement != null && !retirement.TryDrainForUnload())
            return false;

        active = null;
        try
        {
            harmony?.UnpatchSelf();
        }
        catch (Exception error)
        {
            Warn(error);
        }

        return true;
    }

    private static bool Prefix(object[] __args)
    {
        Plugin plugin = active;
        if (plugin == null || plugin.restoring)
            return true;
        if (Environment.CurrentManagedThreadId != plugin.uiThread)
        {
            plugin.Trace("hook.other-thread", 0);
            return true;
        }
        return plugin.TryBind(__args);
    }

    private bool TryBind(object[] arguments)
    {
        Request request = null;
        int uid = 0;
        string stage = "hook.arguments";
        return RuntimeContract.RunOrUseVanilla(() =>
        {
            if (arguments == null || arguments.Length != 3 || arguments[2] is not int hookUid)
            {
                Trace("hook.unexpected-arguments", 0);
                return true;
            }
            uid = hookUid;
            Trace("hook.entered", uid);
            stage = "target.describe";
            retirement.Sweep();
            IntPtr pointer = Fm27.Pointer(arguments[0]);
            if (requests.TryGetValue(pointer, out Request old))
                // The incoming native bind can reuse the image even when Kitshot declines it.
                Finish(old, RetirementMode.ObserveOnly);

            Fm27.Target target = fm.Describe(arguments[0], arguments[1], uid);
            if (target == null)
                return true;
            Trace("target.accepted", uid);
            stage = "resource.subsystem";
            Fm27.Lookup lookup = fm.OpenLookup();
            if (lookup == null)
            {
                Trace("resource.subsystem-unavailable", uid);
                return true;
            }

            stage = "resource.open";
            PortraitBinding binding = PortraitBinding.Open(target, lookup, uid);
            if (binding == null)
            {
                Trace("resource.no-usable-local-mapping", uid);
                return true;
            }

            request = new Request(pointer, target, binding);
            requests.Add(pointer, request);
            Request installed = request;
            stage = "binding.watch";
            target.StartWatching(() => Poll(installed), () => Finish(installed, RetirementMode.RestoreVanilla));
            stage = "assign.warm";
            if (binding.CanReplaceVanilla())
                return false;
            Trace("assign.waiting-with-vanilla", uid);
            return true;
        }, error =>
        {
            Warn(stage, uid, error);
            if (request != null)
                Finish(request, RetirementMode.RestoreVanilla);
        });
    }

    private void Poll(Request request)
    {
        try
        {
            if (!requests.TryGetValue(request.Pointer, out Request current) || current != request)
                return;
            bool timedOut = !request.Binding.HasPresented && Environment.TickCount64 - request.Started > 10_000;
            if (timedOut || !request.Binding.Poll())
            {
                Trace(timedOut ? "binding.timeout" : "binding.invalidated-or-load-failed", request.Target.UniqueId);
                Finish(request, RetirementMode.RestoreOrRestartVanilla);
            }
            else if (request.Binding.HasPresented && !request.SlowWatching)
            {
                request.Target.SlowWatch();
                request.SlowWatching = true;
            }
        }
        catch (Exception error)
        {
            Warn("binding.poll", request.Target.UniqueId, error);
            Finish(request, RetirementMode.RestoreOrRestartVanilla);
        }
    }

    private void Finish(Request request, RetirementMode mode)
    {
        if (!requests.TryGetValue(request.Pointer, out Request existing) || existing != request)
            return;
        requests.Remove(request.Pointer);
        try
        {
            request.Target.StopWatching();
        }
        catch (Exception error)
        {
            Warn(error);
        }
        retirement.Retire(request.Pointer, request.Binding, mode, request.Target.WeakenRetiredTarget);
    }

    private bool TryRetire(PortraitBinding binding, bool canRestore, bool restartVanilla)
    {
        bool wasRestoring = restoring;
        try
        {
            restoring = true;
            return binding.TryRetire(canRestore, restartVanilla, Warn);
        }
        finally
        {
            restoring = wasRestoring;
        }
    }

    private Action WatchRetirement(Action callback)
    {
        object listener = fm.WatchRetired(callback);
        return () => fm.StopRetirementWatch(listener);
    }

    private void Trace(string outcome, int uid) => Report(outcome, uid, detail: null);

    private void Warn(Exception error) => Warn("binding.cleanup", 0, error);

    private void Warn(string stage, int uid, Exception error)
    {
        Exception reason = error.GetBaseException();
        string site = reason.TargetSite == null ? "unknown" :
            reason.TargetSite.DeclaringType?.FullName + "." + reason.TargetSite.Name;
        string detail = $"exception={reason.GetType().Name} site={site}";
        if (reason is AmbiguousMatchException or MissingMemberException)
            detail += " member=" + reason.Message;
        Report(stage + ".failed", uid, detail);
    }

    private void Report(string outcome, int uid, string detail)
    {
        try
        {
            if (!outcomes.ShouldLog(outcome, Environment.TickCount64))
                return;
            string entry = "outcome=" + outcome;
            if (uid != 0)
                entry += " uid=" + uid.ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (detail != null)
                Log.LogWarning(entry + " " + detail);
            else
                Log.LogInfo(entry);
        }
        catch (Exception)
        {
            // Diagnostics must never interrupt the game or a texture lease.
        }
    }

    private static bool IsCompatible()
    {
        if (!OperatingSystem.IsWindows() || RuntimeInformation.ProcessArchitecture != Architecture.X64)
            return false;

        Assembly loader = typeof(BasePlugin).Assembly;
        string identity = loader.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
        if (identity != RuntimeContract.LoaderIdentity)
            return false;

        string root = Paths.GameRootPath;
        return RuntimeContract.Matches(true, identity, Digest(Path.Combine(root, "GameAssembly.dll")),
            Digest(Path.Combine(root, "fm.exe")),
            Digest(Path.Combine(root, "fm_Data", "il2cpp_data", "Metadata", "global-metadata.dat")));
    }

    private static string Digest(string path)
    {
        using var hash = SHA256.Create();
        using var file = File.OpenRead(path);
        return Convert.ToHexString(hash.ComputeHash(file));
    }

    private sealed record Request(IntPtr Pointer, Fm27.Target Target, PortraitBinding Binding)
    {
        public long Started { get; } = Environment.TickCount64;
        public bool SlowWatching { get; set; }
    }
}
