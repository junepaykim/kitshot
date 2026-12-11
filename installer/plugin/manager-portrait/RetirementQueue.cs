using System;
using System.Collections.Generic;

namespace Kitshot.ManagerPortrait;

internal enum RetirementMode
{
    ObserveOnly,
    RestoreVanilla,
    RestoreOrRestartVanilla,
}

// A retired bind keeps its lease until the native widget drops or takes ownership
// of the texture. Sweeps only observe a stale bind while a newer one owns its pointer.
internal sealed class RetirementQueue
{
    private const long SweepInterval = 500;
    private readonly List<PendingBinding> pending = new();
    private readonly Func<IntPtr, bool> hasActiveBinding;
    private readonly Func<PortraitBinding, bool, bool, bool> retire;
    private readonly Func<Action, Action> subscribe;
    private readonly Func<bool> onUiThread;
    private readonly Func<long> clock;
    private readonly Action<Exception> report;
    private Action stopWatch;
    private int watchGeneration;
    private bool changingWatch;
    private bool sweeping;
    private long nextSweep;

    internal RetirementQueue(
        Func<IntPtr, bool> hasActiveBinding, Func<PortraitBinding, bool, bool, bool> retire,
        Func<Action, Action> subscribe, Func<bool> onUiThread, Func<long> clock, Action<Exception> report)
    {
        this.hasActiveBinding = hasActiveBinding;
        this.retire = retire;
        this.subscribe = subscribe;
        this.onUiThread = onUiThread;
        this.clock = clock;
        this.report = report;
    }

    internal bool HasWork => pending.Count != 0 || stopWatch != null || changingWatch;

    internal void Retire(IntPtr pointer, PortraitBinding binding, RetirementMode mode, Action weakenTarget)
    {
        var entry = new PendingBinding(pointer, binding, mode);
        if (TryRetire(entry))
            return;

        pending.Add(entry);
        try
        {
            weakenTarget();
        }
        catch (Exception error)
        {
            Report(error);
        }
        StartWatch();
    }

    internal void Sweep()
    {
        if (!onUiThread() || sweeping)
            return;

        Prune(force: false);
        if (pending.Count == 0)
            StopWatch();
        else
            StartWatch();
    }

    internal bool TryDrainForUnload()
    {
        if (!onUiThread() || sweeping)
            return !HasWork;

        Prune(force: true);
        return pending.Count == 0 && StopWatch() && pending.Count == 0;
    }

    private void Prune(bool force)
    {
        if (pending.Count == 0 || sweeping || !onUiThread())
            return;

        long now = clock();
        if (!force && now < nextSweep)
            return;

        nextSweep = now + SweepInterval;
        sweeping = true;
        try
        {
            for (int index = pending.Count - 1; index >= 0; index--)
                if (TryRetire(pending[index]))
                    pending.RemoveAt(index);
        }
        finally
        {
            sweeping = false;
        }
    }

    private bool TryRetire(PendingBinding entry)
    {
        try
        {
            bool canRestore = entry.Mode != RetirementMode.ObserveOnly && !hasActiveBinding(entry.Pointer);
            return retire(entry.Binding, canRestore, entry.Mode == RetirementMode.RestoreOrRestartVanilla);
        }
        catch (Exception error)
        {
            Report(error);
            return false;
        }
    }

    private void StartWatch()
    {
        if (stopWatch != null || changingWatch)
            return;

        int generation = ++watchGeneration;
        changingWatch = true;
        try
        {
            stopWatch = subscribe(() =>
            {
                // Unregister outside the native event's own dispatch.
                if (generation == watchGeneration)
                    Prune(force: false);
            });
        }
        catch (Exception error)
        {
            watchGeneration++;
            Report(error);
        }
        finally
        {
            changingWatch = false;
        }
    }

    private bool StopWatch()
    {
        if (changingWatch)
            return false;
        if (stopWatch == null)
            return true;

        changingWatch = true;
        try
        {
            stopWatch();
            stopWatch = null;
            watchGeneration++;
            nextSweep = 0;
            return true;
        }
        catch (Exception error)
        {
            Report(error);
            return false;
        }
        finally
        {
            changingWatch = false;
        }
    }

    private void Report(Exception error)
    {
        try
        {
            report(error);
        }
        catch (Exception)
        {
            // The queue must retain ownership even when diagnostics fail.
        }
    }

    private sealed record PendingBinding(IntPtr Pointer, PortraitBinding Binding, RetirementMode Mode);
}
