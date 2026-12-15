using System;
using System.Collections.Generic;
using System.Reflection;
using System.Reflection.Emit;

namespace Kitshot.ManagerPortrait;

public static class FixtureTests
{
    private const int ManagerUid = 2002194642;
    private const int SaveLocalId = 2002194641;
    private const int OtherManagerUid = 2002194643;

    public static string Run()
    {
        SelectLocalMapping();
        LeaveUnmappedAndUnsupportedIdsVanilla();
        MatchOnlyVerifiedOverload();
        MatchOnlySupportedBuilds();
        PreserveBothCompletionOrders();
        PreserveVanillaOnFailure();
        RecycleAndReleaseLeases();
        TrackResourceReloadInMemory();
        TransferDisplayedLease();
        RetainDisplayedLeaseUntilDisplaced();
        RetiredQueueObservesTheNewBindWithoutRestoring();
        RetiredQueueReleasesCollectedTargetsAndReinstallsWatch();
        RetiredQueueRetainsLeaseWhenWatchRegistrationFails();
        RetiredQueueRefusesUnsafeUnloadAndRetriesUnregistration();
        ExceptionsLeaveOriginalActive();
        MappingTrackerTests.Run();
        ReflectionFixtures.Run();
        return "Manager portrait fixture groups passed.";
    }

    private static void SelectLocalMapping()
    {
        var lookup = new Lookup();
        var winning = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object(), new object());
        lookup.Add($"person_{ManagerUid}", LoadState.Ready, new object());
        lookup.Add($"newgen_{SaveLocalId}", LoadState.Ready, new object());
        var numeric = lookup.Add($"person_{OtherManagerUid}", LoadState.Ready, new object());

        var target = new Target();
        using (var first = PortraitBinding.Open(target, lookup, ManagerUid))
        {
            Check(first.CanReplaceVanilla());
            Check(ReferenceEquals(target.Presented, winning.Texture) && target.Completions == 1);
            Check(lookup.Queries.Count == 1 && lookup.Queries[0] == $"newgen_{ManagerUid}");
        }
        using (var second = PortraitBinding.Open(target, lookup, OtherManagerUid))
        {
            Check(second.CanReplaceVanilla());
            Check(ReferenceEquals(target.Presented, numeric.Texture) && target.Completions == 2);
            Check(lookup.Queries.Count == 3 && lookup.Queries[1] == $"newgen_{OtherManagerUid}"
                && lookup.Queries[2] == $"person_{OtherManagerUid}");
        }
        Check(winning.Releases == 1 && numeric.Releases == 1);
    }

    private static void LeaveUnmappedAndUnsupportedIdsVanilla()
    {
        var target = new Target();
        var lookup = new Lookup();
        lookup.NonLocal.Add($"newgen_{ManagerUid}", "generated");
        lookup.NonLocal.Add($"person_{ManagerUid}", "bundled");
        Check(PortraitBinding.Open(target, lookup, ManagerUid) == null);
        Check(PortraitBinding.Open(target, lookup, SaveLocalId) == null);
        int queries = lookup.Queries.Count;
        Check(PortraitBinding.Open(target, lookup, 0) == null);
        Check(PortraitBinding.Open(target, lookup, unchecked((int)3000000000U)) == null);
        Check(queries == lookup.Queries.Count && target.Completions == 0);
    }

    private static void MatchOnlyVerifiedOverload()
    {
        Check(RuntimeContract.SelectHook(typeof(ValidGenerator), typeof(Target), typeof(Lookup)) != null);
        Check(RuntimeContract.SelectHook(typeof(WrongReturn), typeof(Target), typeof(Lookup)) == null);
        Check(RuntimeContract.SelectHook(typeof(WrongUid), typeof(Target), typeof(Lookup)) == null);
        var assembly = AssemblyBuilder.DefineDynamicAssembly(new AssemblyName("Fixture"), AssemblyBuilderAccess.Run);
        var generator = assembly.DefineDynamicModule("Fixture").DefineType("AmbiguousGenerator");
        foreach (var callingConvention in new[] { CallingConventions.Standard, CallingConventions.VarArgs })
        {
            generator.DefineMethod("SetManagerCloseupImage", MethodAttributes.Public | MethodAttributes.Static,
                callingConvention, typeof(void), new[] { typeof(Target), typeof(Lookup), typeof(int) })
                .GetILGenerator().Emit(OpCodes.Ret);
        }
        Check(RuntimeContract.SelectHook(generator.CreateType(), typeof(Target), typeof(Lookup)) == null);
    }

    private static void MatchOnlySupportedBuilds()
    {
        const string loader = "6.0.0-be.793+dbc82f05b8ea34833de5b6a723eb60dd8398e0b1";
        var steam27154886 = (
            GameAssembly: "451A2B1DE7ECECEE94DB9031C1F607541C967D0876033F8BCAC907071C37A7CB",
            Exe: "0F9E23144B3F79D28641A21090781C80960F9921E078ECC466850778A00C4547",
            Metadata: "169A6769949FE20CCFD0DC82C22A665A5B9BD7F2BCE74B0B3801475992AF4068");
        var steam27314995 = (
            GameAssembly: "D37ABAE9AC7AFB94024D56F8268D754CA5BE002DA306DC368C976D3C53109F02",
            Exe: "D843C9ECF27056198A91BEBC6037CC63E7EFF6D0B3CCA77DFF23C81C93F2014F",
            Metadata: "E3AF42F015C7E189078E5F9918ABB00138D1B6A411150F945B721F0ADD30A78E");

        foreach (var (build, other) in new[] { (steam27154886, steam27314995), (steam27314995, steam27154886) })
        {
            Check(RuntimeContract.Matches(true, loader, build.GameAssembly, build.Exe, build.Metadata));
            Check(!RuntimeContract.Matches(false, loader, build.GameAssembly, build.Exe, build.Metadata));
            Check(!RuntimeContract.Matches(true, "6.0.0-be.793", build.GameAssembly, build.Exe, build.Metadata));
            Check(!RuntimeContract.Matches(true, loader, "unexpected game", build.Exe, build.Metadata));
            Check(!RuntimeContract.Matches(true, loader, build.GameAssembly, "unexpected exe", build.Metadata));
            Check(!RuntimeContract.Matches(true, loader, build.GameAssembly, build.Exe, "unexpected metadata"));
            Check(!RuntimeContract.Matches(true, loader, other.GameAssembly, build.Exe, build.Metadata));
            Check(!RuntimeContract.Matches(true, loader, build.GameAssembly, other.Exe, build.Metadata));
            Check(!RuntimeContract.Matches(true, loader, build.GameAssembly, build.Exe, other.Metadata));
        }
    }

    private static void PreserveBothCompletionOrders()
    {
        foreach (bool localFirst in new[] { true, false })
        {
            var target = new Target();
            var lookup = new Lookup();
            var local = lookup.Add($"newgen_{ManagerUid}", LoadState.Pending, new object());
            using var binding = PortraitBinding.Open(target, lookup, ManagerUid);
            Check(!binding.CanReplaceVanilla());
            target.HasPendingVanilla = true;

            if (localFirst)
                local.State = LoadState.Ready;
            else
                target.FinishVanilla();

            Check(binding.Poll() && !binding.HasPresented);
            if (localFirst)
                target.FinishVanilla();
            else
                local.State = LoadState.Ready;

            Check(binding.Poll() && binding.HasPresented);
            Check(target.Completions == 1 && ReferenceEquals(target.Presented, local.Texture));
            int pendingChecks = target.PendingChecks;
            int lookupCalls = lookup.Queries.Count;
            Check(binding.Poll() && target.Assignments == 1);
            Check(target.PendingChecks == pendingChecks && lookup.Queries.Count == lookupCalls);
            target.RenderLateVanilla();
            Check(binding.Poll() && ReferenceEquals(target.Presented, local.Texture));
            Check(target.Assignments == 2 && target.Completions == 1);
        }

        var recycled = new Target { HasPendingVanilla = true };
        var warm = new Lookup();
        warm.Add($"newgen_{OtherManagerUid}", LoadState.Ready, new object());
        using var replacement = PortraitBinding.Open(recycled, warm, OtherManagerUid);
        Check(!replacement.CanReplaceVanilla());
        recycled.FinishVanilla();
        Check(replacement.Poll() && recycled.Completions == 1);
    }

    private static void PreserveVanillaOnFailure()
    {
        var target = new Target();
        var lookup = new Lookup();
        var local = lookup.Add($"newgen_{ManagerUid}", LoadState.Pending, new object());
        lookup.Add($"person_{ManagerUid}", LoadState.Ready, new object());
        using (var binding = PortraitBinding.Open(target, lookup, ManagerUid))
        {
            Check(!binding.CanReplaceVanilla());
            target.FinishVanilla();
            object vanilla = target.Presented;
            local.State = LoadState.Failed;
            Check(!binding.Poll() && ReferenceEquals(vanilla, target.Presented));
            Check(lookup.Queries.Count == 1 && target.Completions == 1);
        }

        var failedTarget = new Target { RejectAssignment = true };
        var nextLookup = new Lookup();
        nextLookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
        using var failed = PortraitBinding.Open(failedTarget, nextLookup, ManagerUid);
        Check(!failed.CanReplaceVanilla());
        failedTarget.FinishVanilla();
        object baseline = failedTarget.Presented;
        Check(!failed.Poll() && ReferenceEquals(baseline, failedTarget.Presented));
        Check(failedTarget.Completions == 1);
    }

    private static void RecycleAndReleaseLeases()
    {
        var visual = new Visual();
        var oldRow = new Target(visual);
        var lookup = new Lookup();
        var previous = lookup.Add($"newgen_{ManagerUid}", LoadState.Pending, new object());
        var next = lookup.Add($"newgen_{OtherManagerUid}", LoadState.Ready, new object());
        var stale = PortraitBinding.Open(oldRow, lookup, ManagerUid);
        Check(!stale.CanReplaceVanilla());
        oldRow.IsCurrent = false;
        oldRow.HasPendingVanilla = true;

        var newRow = new Target(visual);
        using var current = PortraitBinding.Open(newRow, lookup, OtherManagerUid);
        Check(!current.CanReplaceVanilla());
        previous.State = LoadState.Ready;
        oldRow.FinishVanilla();
        object oldVanilla = visual.Presented;
        Check(current.Poll() && !current.HasPresented);
        Check(!stale.Poll() && oldRow.Assignments == 0 && ReferenceEquals(visual.Presented, oldVanilla));
        stale.Dispose();
        stale.Dispose();
        Check(previous.Releases == 1);
        newRow.FinishVanilla();
        Check(current.Poll() && ReferenceEquals(visual.Presented, next.Texture));

        next.IsStillSelected = false;
        Check(!current.Poll());
        current.Dispose();
        Check(next.Releases == 1);

        var detached = new Target();
        var offscreen = lookup.Add($"newgen_{ManagerUid}", LoadState.Pending, new object());
        using var destroyed = PortraitBinding.Open(detached, lookup, ManagerUid);
        detached.IsCurrent = false;
        Check(!destroyed.Poll());
        destroyed.Dispose();
        Check(detached.Assignments == 0 && offscreen.Releases == 1);
    }

    private static void TrackResourceReloadInMemory()
    {
        var scan = new Fm27.PathScan((IntPtr)1, 6, (IntPtr)2);
        var stamp = new Fm27.MappingStamp((IntPtr)3, (IntPtr)4, 12, new[] { scan });
        Check(stamp.Matches(stamp with { Scans = new[] { scan with { } } }));
        Check(!stamp.Matches(stamp with { Locations = (IntPtr)5 }));
        Check(!stamp.Matches(stamp with { Version = 13 }));
        Check(!stamp.Matches(stamp with { Scans = new[] { scan with { Generation = 7 } } }));
        Check(!stamp.Matches(stamp with { Scans = new[] { scan with { Index = (IntPtr)6 } } }));
        Check(!stamp.Matches(stamp with { Scans = Array.Empty<Fm27.PathScan>() }));
        Check(!stamp.Matches(null));

        var target = new Target();
        var lookup = new Lookup();
        var local = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
        using var binding = PortraitBinding.Open(target, lookup, ManagerUid);
        Check(binding.CanReplaceVanilla() && binding.Poll());
        Check(lookup.Queries.Count == 1);
        local.IsStillSelected = stamp.Matches(stamp with { Version = 13 });
        Check(!binding.Poll());
        Check(binding.TryRetire(canRestore: true, restartVanilla: true, _ => Check(false)));
        Check(!target.IsPresenting(local.Texture) && local.Releases == 1);
    }

    private static void TransferDisplayedLease()
    {
        var target = new Target { ThrowOnRestore = true, AcceptLease = true };
        var lookup = new Lookup();
        var local = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
        using var binding = PortraitBinding.Open(target, lookup, ManagerUid);
        Check(binding.CanReplaceVanilla());
        int errors = 0;
        Check(binding.TryRetire(canRestore: true, restartVanilla: false, _ => errors++));
        Check(errors == 1 && target.IsPresenting(local.Texture));
        Check(ReferenceEquals(target.NativeLease, local) && local.Releases == 0);
        binding.Dispose();
        Check(local.Releases == 0);
        local.Dispose();
        Check(local.Releases == 1);
    }

    private static void RetainDisplayedLeaseUntilDisplaced()
    {
        var target = new Target { ThrowOnRestore = true, SlotOccupied = true };
        var lookup = new Lookup();
        var local = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
        using var binding = PortraitBinding.Open(target, lookup, ManagerUid);
        Check(binding.CanReplaceVanilla());
        int errors = 0;
        Check(!binding.TryRetire(canRestore: true, restartVanilla: true, _ => errors++));
        Check(errors == 1 && target.RestoreCalls == 1 && target.TransferCalls == 1);
        Check(local.Releases == 0 && target.IsPresenting(local.Texture));

        // A newer bind owns the row. The old lease can observe it without writing
        // another image or modifying the occupied native loading slot.
        Check(!binding.TryRetire(canRestore: false, restartVanilla: false, _ => errors++));
        Check(target.RestoreCalls == 1 && target.TransferCalls == 1 && local.Releases == 0);
        target.ThrowOnObservation = true;
        Check(!binding.TryRetire(canRestore: false, restartVanilla: false, _ => errors++));
        Check(errors == 2 && local.Releases == 0);
        target.ThrowOnObservation = false;
        target.FinishVanilla();
        Check(binding.TryRetire(canRestore: false, restartVanilla: false, _ => Check(false)));
        Check(binding.TryRetire(canRestore: false, restartVanilla: false, _ => Check(false)));
        Check(local.Releases == 1 && target.RestoreCalls == 1 && target.TransferCalls == 1);
    }

    private static void RetiredQueueObservesTheNewBindWithoutRestoring()
    {
        var fixture = new RetirementFixture();
        var pointer = (IntPtr)1;
        var visual = new Visual();
        var oldRow = new Target(visual) { AcceptLease = true };
        var lookup = new Lookup();
        var previous = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
        var replacement = lookup.Add($"newgen_{OtherManagerUid}", LoadState.Ready, new object());
        var oldBinding = PortraitBinding.Open(oldRow, lookup, ManagerUid);
        Check(oldBinding.CanReplaceVanilla());
        fixture.ActivePointers.Add(pointer);
        // Finish removes the old binding before the new request can be accepted.
        Check(fixture.ActivePointers.Remove(pointer));
        fixture.Retire(pointer, oldBinding, RetirementMode.ObserveOnly);
        Check(fixture.Queue.HasWork && fixture.Weakened == 1 && fixture.Watch != null);
        Check(oldRow.RestoreCalls == 0 && oldRow.TransferCalls == 0 && previous.Releases == 0);

        // Both sweeps must observe only even while there is no active plugin request.
        fixture.Pulse();
        fixture.Time = 500;
        fixture.Pulse();
        int observations = oldRow.ObservationCalls;
        Check(previous.Releases == 0 && ReferenceEquals(visual.Presented, previous.Texture));
        Check(oldRow.RestoreCalls == 0 && oldRow.TransferCalls == 0);

        fixture.ActivePointers.Add(pointer);

        var newRow = new Target(visual);
        using var current = PortraitBinding.Open(newRow, lookup, OtherManagerUid);
        Check(current.CanReplaceVanilla());
        fixture.Time = 999;
        fixture.Pulse();
        Check(oldRow.ObservationCalls == observations && previous.Releases == 0);

        fixture.Time = 1000;
        fixture.Pulse();
        Check(oldRow.ObservationCalls == observations + 1 && previous.Releases == 1);
        Check(oldRow.RestoreCalls == 0 && oldRow.TransferCalls == 0);
        Check(ReferenceEquals(visual.Presented, replacement.Texture) && replacement.Releases == 0);
        Check(fixture.Watch != null && fixture.StopAttempts == 0);
        fixture.Queue.Sweep();
        Check(fixture.Watch == null && !fixture.Queue.HasWork && fixture.StopAttempts == 1);
        oldBinding.Dispose();
        Check(previous.Releases == 1);
    }

    private static void RetiredQueueReleasesCollectedTargetsAndReinstallsWatch()
    {
        var fixture = new RetirementFixture();
        var lookup = new Lookup();
        var target = new Target { ThrowOnRestore = true };
        var first = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
        var firstBinding = PortraitBinding.Open(target, lookup, ManagerUid);
        Check(firstBinding.CanReplaceVanilla());
        fixture.Retire((IntPtr)1, firstBinding, RetirementMode.ObserveOnly);
        Check(target.RestoreCalls == 0 && target.TransferCalls == 0);
        Action oldWatch = fixture.Watch;
        Check(oldWatch != null && fixture.StartAttempts == 1);

        target.SimulateCollection();
        fixture.Pulse();
        Check(first.Releases == 1);
        fixture.Queue.Sweep();
        Check(fixture.Watch == null && !fixture.Queue.HasWork);

        var nextTarget = new Target { ThrowOnRestore = true };
        var next = lookup.Add($"newgen_{OtherManagerUid}", LoadState.Ready, new object());
        var nextBinding = PortraitBinding.Open(nextTarget, lookup, OtherManagerUid);
        Check(nextBinding.CanReplaceVanilla());
        fixture.Retire((IntPtr)2, nextBinding);
        Check(fixture.Watch != null && fixture.Watch != oldWatch && fixture.StartAttempts == 2);

        nextTarget.SimulateCollection();
        oldWatch();
        Check(next.Releases == 0);
        fixture.Pulse();
        Check(next.Releases == 1 && first.Releases == 1);
        Check(fixture.Queue.TryDrainForUnload() && fixture.StopAttempts == 2 && !fixture.Queue.HasWork);
    }

    private static void RetiredQueueRetainsLeaseWhenWatchRegistrationFails()
    {
        var fixture = new RetirementFixture { FailStart = true };
        var lookup = new Lookup();
        var target = new Target { ThrowOnRestore = true };
        var local = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
        var binding = PortraitBinding.Open(target, lookup, ManagerUid);
        Check(binding.CanReplaceVanilla());
        fixture.Retire((IntPtr)1, binding);
        Check(fixture.Queue.HasWork && fixture.Watch == null && local.Releases == 0);
        Check(fixture.Errors.Exists(error => error.Message == "Injected retirement watch failure."));

        fixture.FailStart = false;
        fixture.Queue.Sweep();
        Check(fixture.Watch != null && fixture.StartAttempts == 2 && local.Releases == 0);
        target.SimulateCollection();
        fixture.Time = 500;
        fixture.FailedWatch();
        Check(local.Releases == 0);
        fixture.Pulse();
        Check(local.Releases == 1);
        Check(fixture.Queue.TryDrainForUnload() && !fixture.Queue.HasWork);
    }

    private static void RetiredQueueRefusesUnsafeUnloadAndRetriesUnregistration()
    {
        var fixture = new RetirementFixture();
        var lookup = new Lookup();
        var target = new Target { ThrowOnRestore = true };
        var local = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
        var binding = PortraitBinding.Open(target, lookup, ManagerUid);
        Check(binding.CanReplaceVanilla());
        fixture.Retire((IntPtr)1, binding);
        fixture.Pulse();
        int observations = target.ObservationCalls;
        Check(!fixture.Queue.TryDrainForUnload());
        Check(target.ObservationCalls > observations && local.Releases == 0 && fixture.StopAttempts == 0);

        target.SimulateCollection();
        fixture.OnUiThread = false;
        observations = target.ObservationCalls;
        fixture.Pulse();
        Check(!fixture.Queue.TryDrainForUnload());
        Check(target.ObservationCalls == observations && local.Releases == 0);

        fixture.OnUiThread = true;
        fixture.FailStop = true;
        Check(!fixture.Queue.TryDrainForUnload());
        Check(local.Releases == 1 && fixture.Watch != null && fixture.Queue.HasWork);
        Check(fixture.Errors.Exists(error => error.Message == "Injected retirement unregistration failure."));
        fixture.FailStop = false;
        Check(fixture.Queue.TryDrainForUnload());
        Check(local.Releases == 1 && fixture.Watch == null && !fixture.Queue.HasWork && fixture.StopAttempts == 2);
    }

    private sealed class RetirementFixture
    {
        public RetirementQueue Queue { get; }
        public HashSet<IntPtr> ActivePointers { get; } = new();
        public List<Exception> Errors { get; } = new();
        public long Time { get; set; }
        public bool OnUiThread { get; set; } = true;
        public bool FailStart { get; set; }
        public bool FailStop { get; set; }
        public int StartAttempts { get; private set; }
        public int StopAttempts { get; private set; }
        public int Weakened { get; private set; }
        public Action Watch { get; private set; }
        public Action FailedWatch { get; private set; }

        public RetirementFixture() => Queue = new RetirementQueue(
            ActivePointers.Contains,
            (binding, canRestore, restartVanilla) => binding.TryRetire(canRestore, restartVanilla, Errors.Add),
            Subscribe, () => OnUiThread, () => Time, Errors.Add);

        public void Retire(IntPtr pointer, PortraitBinding binding, RetirementMode mode = RetirementMode.RestoreVanilla) =>
            Queue.Retire(pointer, binding, mode, () => Weakened++);

        public void Pulse() => Watch?.Invoke();

        private Action Subscribe(Action callback)
        {
            StartAttempts++;
            if (FailStart)
            {
                FailedWatch = callback;
                throw new InvalidOperationException("Injected retirement watch failure.");
            }
            Check(Watch == null);
            Watch = callback;
            return () =>
            {
                StopAttempts++;
                if (FailStop)
                    throw new InvalidOperationException("Injected retirement unregistration failure.");
                Check(Watch == callback);
                Watch = null;
            };
        }
    }

    private static void ExceptionsLeaveOriginalActive()
    {
        int failures = 0;
        var target = new Target { ThrowOnAssignment = true };
        var lookup = new Lookup();
        var local = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
        using var binding = PortraitBinding.Open(target, lookup, ManagerUid);
        Check(RuntimeContract.RunOrUseVanilla(() => !binding.CanReplaceVanilla(), _ => failures++));
        Check(!binding.HasPresented && target.Completions == 0 && failures == 1);
        target.FinishVanilla();
        object vanilla = target.Presented;
        Check(RuntimeContract.RunOrUseVanilla(() => !binding.Poll(), _ => failures++));
        Check(ReferenceEquals(vanilla, target.Presented) && target.Completions == 1 && failures == 2);
        var missing = new Lookup { ThrowOnOpen = true };
        Check(RuntimeContract.RunOrUseVanilla(() => PortraitBinding.Open(target, missing, ManagerUid) == null,
            _ => failures++));
        Check(failures == 3 && target.Completions == 1);
        Check(RuntimeContract.RunOrUseVanilla(() => throw new InvalidOperationException(),
            _ => throw new InvalidOperationException("Injected diagnostics failure.")));
        binding.Dispose();
        Check(local.Releases == 1);
    }

    private static void Check(bool successful)
    {
        if (!successful)
            throw new InvalidOperationException("Manager portrait fixture assertion failed.");
    }

    private sealed class Visual
    {
        public bool PendingVanilla { get; set; }
        public object Presented { get; set; }
    }

    private sealed class Target : IPortraitTarget
    {
        private readonly Visual visual;
        private object vanilla;

        public Target(Visual visual = null) => this.visual = visual ?? new Visual();

        public bool IsCurrent { get; set; } = true;
        public bool HasPendingVanilla
        {
            get { PendingChecks++; return visual.PendingVanilla; }
            set => visual.PendingVanilla = value;
        }
        public int PendingChecks { get; private set; }
        public int ObservationCalls { get; private set; }
        public bool HasVanillaImage => vanilla != null && ReferenceEquals(Presented, vanilla);
        public bool RejectAssignment { get; set; }
        public bool ThrowOnAssignment { get; set; }
        public bool ThrowOnObservation { get; set; }
        public bool ThrowOnRestore { get; set; }
        public bool SlotOccupied { get; set; }
        public bool AcceptLease { get; set; }
        public int RestoreCalls { get; private set; }
        public int TransferCalls { get; private set; }
        public ILocalPortrait NativeLease { get; private set; }
        public int Completions { get; private set; }
        public int Assignments { get; private set; }
        public object Presented => visual.Presented;

        public void FinishVanilla()
        {
            HasPendingVanilla = false;
            vanilla = new object();
            visual.Presented = vanilla;
            Completions++;
        }

        public void RenderLateVanilla() => visual.Presented = vanilla;

        public void SimulateCollection()
        {
            IsCurrent = false;
            visual.Presented = null;
        }

        public bool IsPresenting(object texture)
        {
            ObservationCalls++;
            if (ThrowOnObservation)
                throw new InvalidOperationException("Injected image observation failure.");
            return ReferenceEquals(Presented, texture);
        }

        public void RestoreVanilla(bool restart)
        {
            RestoreCalls++;
            if (ThrowOnRestore)
                throw new InvalidOperationException("Injected vanilla restore failure.");
            visual.Presented = vanilla;
        }

        public bool TryAcceptLease(ILocalPortrait portrait)
        {
            TransferCalls++;
            if (SlotOccupied || !AcceptLease)
                return false;
            NativeLease = portrait;
            return true;
        }

        public bool TryPresent(object texture, bool completeBinding)
        {
            if (ThrowOnAssignment)
                throw new InvalidOperationException("Injected assignment failure.");
            if (RejectAssignment)
                return false;
            visual.Presented = texture;
            if (completeBinding)
                Completions++;
            Assignments++;
            return true;
        }
    }

    private sealed class Lookup : IPortraitLookup
    {
        public readonly List<string> Queries = new();
        public readonly Dictionary<string, string> NonLocal = new();
        private readonly Dictionary<string, Local> local = new();
        public bool ThrowOnOpen { get; set; }

        public Local Add(string key, LoadState state, params object[] ranked)
        {
            var result = new Local(state, ranked[0]);
            local[key] = result;
            return result;
        }

        public ILocalPortrait Open(string key)
        {
            if (ThrowOnOpen)
                throw new InvalidOperationException("Injected local lookup failure.");
            Queries.Add(key);
            if (NonLocal.ContainsKey(key))
                return null;
            return local.GetValueOrDefault(key);
        }
    }

    private sealed class Local : ILocalPortrait
    {
        public Local(LoadState state, object texture)
        {
            State = state;
            Texture = texture;
        }

        public LoadState State { get; set; }
        public object Texture { get; }
        public bool IsStillSelected { get; set; } = true;
        public int Releases { get; private set; }
        public void Dispose() => Releases++;
    }

    private static class ValidGenerator
    {
        public static void SetManagerCloseupImage(Target _, Lookup __, int uid) { }
        public static void SetManagerCloseupImage(Target _, Lookup __, string name) { }
    }

    private static class WrongReturn
    {
        public static int SetManagerCloseupImage(Target _, Lookup __, int uid) => uid;
    }

    private static class WrongUid
    {
        public static void SetManagerCloseupImage(Target _, Lookup __, uint uid) { }
    }
}
