using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using BepInEx;
using BepInEx.Unity.IL2CPP;
using HarmonyLib;

[assembly: TargetFramework(".NETCoreApp,Version=v6.0", FrameworkDisplayName = ".NET 6.0")]
[assembly: AssemblyVersion("1.1.0.0")]
[assembly: AssemblyFileVersion("1.1.0.0")]
[assembly: AssemblyInformationalVersion(Kitshot.ManagerPortrait.Plugin.Version)]

namespace Kitshot.ManagerPortrait;

[BepInPlugin(Id, "Kitshot Manager Portrait", Version)]
[BepInProcess("fm.exe")]
public sealed class Plugin : BasePlugin
{
    public const string Id = "kitshot.managerportrait";
    internal const string Version = "1.1.0";

    private static Plugin active;
    private readonly Dictionary<IntPtr, Request> requests = new();
    private RetirementQueue retirement;
    private Fm27 fm;
    private Harmony harmony;
    private int uiThread;
    private bool restoring;
    private ProbeSession session;
    private ProbeEvidence evidence;
    private readonly OutcomeThrottle outcomes = new();

    public override void Load()
    {
        try
        {
            if (!OperatingSystem.IsWindows() || RuntimeInformation.ProcessArchitecture != Architecture.X64)
                return;
            Assembly loader = typeof(BasePlugin).Assembly;
            string root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(Paths.GameRootPath));
            ProbeIdentity identity = RuntimeProbe.Identify(root, loader, typeof(Plugin).Assembly);
            evidence = ProbeEvidence.Open(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                RuntimeProbe.CanonicalRoot(root), identity);
            session = new ProbeSession(evidence, RestoreAll, (stage, error) => Warn(stage, 0, error));
            if (!session.Start(checkpoint => StartHook(root, loader, identity, checkpoint)))
            {
                if (evidence.IsBlocked)
                    Trace("session.blocked", 0);
                Unload();
                return;
            }
            uiThread = Environment.CurrentManagedThreadId;
            active = this;
            Trace("hook.active", 0);
        }
        catch (Exception error)
        {
            Warn(error is ProbeFault fault ? fault.Stage : "hook.identity", 0, error);
            Unload();
        }
    }

    private void StartHook(string root, Assembly loader, ProbeIdentity identity, Action checkpoint)
    {
        if (!RuntimeProbe.IsSupportedPlatform(true, identity.loader_identity, identity.loader_sha256)
            || !RuntimeProbe.IsFm27Steam(root))
            throw new ProbeFault("hook.platform");

        string cache = RuntimeProbe.ValidateInterop(root, Paths.BepInExRootPath, Paths.GameDataPath,
            Paths.ProcessName, loader);
        if (identity.interop_stamp == 0 || RuntimeProbe.InteropStamp(root) != identity.interop_stamp)
            throw new ProbeFault("interop.stale-cache");
        fm = new Fm27(name => RuntimeProbe.LoadInterop(name, cache, Path.GetDirectoryName(loader.Location)), Trace);
        checkpoint();
        try
        {
            fm.Initialize();
            retirement = new RetirementQueue(
                requests.ContainsKey, TryRetire, WatchRetirement,
                () => Environment.CurrentManagedThreadId == uiThread,
                () => Environment.TickCount64, Warn);
            harmony = new Harmony(Id);
            harmony.Patch(fm.Hook, prefix: new HarmonyMethod(typeof(Plugin), nameof(Prefix)));
        }
        catch (Exception error) when (error is not ProbeFault)
        {
            throw new ProbeFault("hook.patch", error);
        }
    }

    private void RestoreAll()
    {
        foreach (Request request in new List<Request>(requests.Values))
        {
            try
            {
                Finish(request, RetirementMode.RestoreOrRestartVanilla);
            }
            catch (Exception error)
            {
                Warn(error);
            }
        }
    }

    public override bool Unload()
    {
        // The game performs UI work on its main thread. Retain the hook if another
        // thread attempts a dynamic unload, since it cannot safely touch native UI.
        if ((requests.Count > 0 || retirement?.HasWork == true)
            && Environment.CurrentManagedThreadId != uiThread)
            return false;

        RestoreAll();
        if (retirement != null && !retirement.TryDrainForUnload())
            return false;

        if (ReferenceEquals(active, this))
            active = null;
        try
        {
            harmony?.UnpatchSelf();
        }
        catch (Exception error)
        {
            Warn(error);
        }

        evidence?.Dispose();
        evidence = null;

        return true;
    }

    private static bool Prefix(object[] __args)
    {
        Plugin plugin = active;
        if (plugin == null || plugin.session.Disabled || plugin.restoring)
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
        string stage = "hook.arguments";
        return session.Bind(() =>
        {
            if (arguments == null || arguments.Length != 3 || arguments[2] is not int uid)
                throw new ProbeFault("hook.arguments");
            Trace("hook.entered", uid);
            stage = "target.describe";
            retirement.Sweep();
            IntPtr pointer = Fm27.Pointer(arguments[0]);
            if (requests.TryGetValue(pointer, out Request old))
                Finish(old, RetirementMode.ObserveOnly);

            Fm27.Target target = fm.Describe(arguments[0], arguments[1], uid);
            if (target == null)
                return true;
            Trace("target.accepted", uid);
            stage = "resource.subsystem";
            Fm27.Lookup lookup = fm.OpenLookup(session.BeforeResourceOpen);
            if (lookup == null)
            {
                Trace("resource.subsystem-unavailable", uid);
                return true;
            }

            stage = "resource.open";
            PortraitBinding binding = PortraitBinding.Open(target, lookup, uid, session.BeforeAssignment);
            if (binding == null)
            {
                Trace("resource.no-usable-local-mapping", uid);
                return true;
            }

            var request = new Request(pointer, target, binding);
            requests.Add(pointer, request);
            stage = "binding.watch";
            target.StartWatching(() => Poll(request), () => Detach(request));
            stage = "assign.warm";
            if (binding.CanReplaceVanilla())
            {
                session.RecordAssignment();
                return false;
            }
            Trace("assign.waiting-with-vanilla", uid);
            return true;
        }, () => stage);
    }

    private void Poll(Request request)
    {
        if (!requests.TryGetValue(request.Pointer, out Request current) || current != request)
            return;
        bool timedOut = !request.Binding.HasPresented && Environment.TickCount64 - request.Started > 10_000;
        if (timedOut)
            Trace("binding.timeout", request.Target.UniqueId);
        session.PollBinding(request.Binding, timedOut, () => Finish(request, RetirementMode.RestoreOrRestartVanilla), () =>
        {
            if (request.SlowWatching)
                return;
            request.Target.SlowWatch();
            request.SlowWatching = true;
        });
    }

    private void Detach(Request request) =>
        session.Poll(() => Finish(request, RetirementMode.RestoreVanilla), () => "binding.detach");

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

    private sealed record Request(IntPtr Pointer, Fm27.Target Target, PortraitBinding Binding)
    {
        public long Started { get; } = Environment.TickCount64;
        public bool SlowWatching { get; set; }
    }
}
