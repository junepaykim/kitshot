using System;

namespace Kitshot.ManagerPortrait;

// Owns the transitions used by the Harmony adapter. Evidence I/O has its own
// failure path so a blocked result always describes an actual probe fault.
internal sealed class ProbeSession
{
    private readonly ProbeEvidence evidence;
    private readonly Action restoreVanilla;
    private readonly Action<string, Exception> report;
    private bool assigned;
    private int activeOperations;
    internal bool Disabled { get; private set; }

    internal ProbeSession(ProbeEvidence evidence, Action restoreVanilla, Action<string, Exception> report)
    {
        this.evidence = evidence;
        this.restoreVanilla = restoreVanilla;
        this.report = report;
    }

    internal bool Start(Action<Action> preflightAndPatch)
    {
        try
        {
            if (!evidence.Prepare())
            {
                Disabled = true;
                return false;
            }
        }
        catch (Exception error) when (ProbeEvidence.IsStorageError(error))
        {
            Report("session.evidence", error);
            Disabled = true;
            return false;
        }

        bool enteredNative = false;
        try
        {
            assigned = evidence.IsAssigned;
            preflightAndPatch(() =>
            {
                Checkpoint("hook.patch");
                enteredNative = true;
            });
            Complete();
            return true;
        }
        catch (ProbeEvidenceUnavailable)
        {
            // A first probe must hold a durable checkpoint before native code
            // or Harmony patching. Try again at the next launch.
            Disabled = true;
            return false;
        }
        catch (Exception error) when (!enteredNative && RuntimeProbe.IsFileContention(error))
        {
            // Before any native work, a sharing or lock violation is not a
            // compatibility verdict. Keep the previous evidence and retry on launch.
            Report("hook.preflight-io", error);
            Disabled = true;
            return false;
        }
        catch (Exception error)
        {
            Fail("incompatible", "hook.interop", error);
            return false;
        }
    }

    internal bool Bind(Func<bool> run, Func<string> stage) => Run(run, stage);

    internal void Poll(Action run, Func<string> stage) => Run(() => { run(); return true; }, stage);

    internal void PollBinding(PortraitBinding binding, bool timedOut, Action retire, Action present) => Poll(() =>
    {
        if (timedOut || !binding.Poll())
        {
            retire();
            return;
        }
        if (binding.HasPresented)
        {
            RecordAssignment();
            present();
        }
    }, () => "binding.poll");

    private bool Run(Func<bool> run, Func<string> stage)
    {
        if (Disabled)
            return true;
        activeOperations++;
        try
        {
            return run();
        }
        catch (ProbeEvidenceUnavailable)
        {
            return true;
        }
        catch (Exception error)
        {
            Fail("failed", stage(), error);
            return true;
        }
        finally
        {
            if (--activeOperations == 0 && !Disabled)
                Complete();
        }
    }

    internal void BeforeResourceOpen() => Checkpoint("resource.open");

    internal void BeforeAssignment() => Checkpoint("assign.widget");

    internal void RecordAssignment() => assigned = true;

    private void Checkpoint(string stage)
    {
        if (Disabled)
            throw new ProbeEvidenceUnavailable();
        if (!assigned)
        {
            try
            {
                evidence.Begin("checking", stage);
            }
            catch (Exception error) when (ProbeEvidence.IsStorageError(error))
            {
                Report("session.evidence", error);
                throw new ProbeEvidenceUnavailable();
            }
            TryWrite("checking", stage);
        }
    }

    private void Complete()
    {
        ClearCheckpoint();
        TryWrite(assigned ? "assigned" : "pending", assigned ? "binding.assigned" : "binding.awaiting-opportunity");
    }

    private void ClearCheckpoint()
    {
        try
        {
            evidence.ClearCheckpoint();
        }
        catch (Exception error) when (ProbeEvidence.IsStorageError(error))
        {
            Report("session.evidence", error);
        }
    }

    private bool TryWrite(string state, string stage)
    {
        try
        {
            evidence.Write(state, stage);
            return true;
        }
        catch (Exception error) when (ProbeEvidence.IsStorageError(error))
        {
            Report("session.evidence", error);
            return false;
        }
    }

    private void Report(string stage, Exception error)
    {
        try
        {
            report(stage, error);
        }
        catch (Exception)
        {
            // Diagnostics must not interfere with the original game call.
        }
    }

    private void Fail(string state, string stage, Exception error)
    {
        Disabled = true;
        string fallback = state == "incompatible" ? "hook.interop" : "binding.poll";
        if (ProbeResult.StageMatches(state, stage))
            fallback = stage;
        string reason = error is ProbeFault fault && ProbeResult.StageMatches(state, fault.Stage) ? fault.Stage : fallback;
        Report(reason, error);
        try
        {
            restoreVanilla();
        }
        catch (Exception cleanup)
        {
            Report("binding.cleanup", cleanup);
        }
        if (TryWrite(state, reason))
        {
            ClearCheckpoint();
            return;
        }
        try
        {
            evidence.Begin(state, reason);
        }
        catch (Exception storageError) when (ProbeEvidence.IsStorageError(storageError))
        {
            Report("session.evidence", storageError);
        }
    }
}

internal sealed class ProbeEvidenceUnavailable : Exception
{
}
