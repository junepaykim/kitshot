using System;
using System.Globalization;

namespace Kitshot.ManagerPortrait;

internal enum LoadState
{
    Pending,
    Ready,
    Failed,
}

internal interface ILocalPortrait : IDisposable
{
    LoadState State { get; }
    bool IsStillSelected { get; }
    object Texture { get; }
}

internal interface IPortraitLookup
{
    // Null denotes the absence of a local mapping. Loading failure is a separate outcome.
    ILocalPortrait Open(string key);
}

internal interface IPortraitTarget
{
    bool IsCurrent { get; }
    bool HasPendingVanilla { get; }
    bool HasVanillaImage { get; }
    bool IsPresenting(object texture);
    // False declines this request. A confirmed unsafe assignment raises a fault.
    bool TryPresent(object texture, bool completeBinding);
    void RestoreVanilla(bool restart);
    bool TryAcceptLease(ILocalPortrait portrait);
}

internal sealed class PortraitBinding : IDisposable
{
    private readonly IPortraitTarget target;
    private ILocalPortrait portrait;
    private bool displayed;
    private object attemptedTexture;
    private readonly Action beforeAssignment;

    private PortraitBinding(IPortraitTarget target, ILocalPortrait portrait, Action beforeAssignment)
    {
        this.target = target;
        this.portrait = portrait;
        this.beforeAssignment = beforeAssignment;
    }

    public static PortraitBinding Open(IPortraitTarget target, IPortraitLookup lookup, int uid, Action beforeAssignment = null)
    {
        if (uid <= 0)
            return null;

        string id = uid.ToString(CultureInfo.InvariantCulture);
        ILocalPortrait portrait = lookup.Open("newgen_" + id) ?? lookup.Open("person_" + id);
        return portrait == null ? null : new PortraitBinding(target, portrait, beforeAssignment);
    }

    public bool HasPresented => displayed;

    public bool CanReplaceVanilla()
    {
        if (!target.IsCurrent || target.HasPendingVanilla || !portrait.IsStillSelected
            || portrait.State != LoadState.Ready)
            return false;

        return Present(portrait.Texture, completeBinding: true);
    }

    // Keep the prior binding's lease while its image is displayed. The caller disposes this
    // object when the panel is detached, its binding changes or FM refreshes the location.
    public bool Poll()
    {
        if (!target.IsCurrent || !portrait.IsStillSelected)
            return false;

        LoadState state = portrait.State;
        if (state == LoadState.Failed)
            return false;
        if (state == LoadState.Pending)
            return true;

        object texture = portrait.Texture;
        if ((displayed && target.IsPresenting(texture)) || target.HasPendingVanilla)
            return true;

        // A cold load waits for FM's own completion. The original texture assignment
        // completed the binder, so this visual replacement must not signal readiness again.
        if (!target.HasVanillaImage)
            return !displayed;

        return Present(texture, completeBinding: false);
    }

    private bool Present(object texture, bool completeBinding)
    {
        // The setter can throw after changing the UI. Remember the texture before
        // entering it so retirement can verify ownership even after partial assignment.
        beforeAssignment?.Invoke();
        attemptedTexture = texture;
        displayed = target.TryPresent(texture, completeBinding);
        return displayed;
    }

    public bool TryRetire(bool canRestore, bool restartVanilla, Action<Exception> report)
    {
        if (portrait == null)
            return true;

        if (attemptedTexture == null || Attempt(() => !target.IsPresenting(attemptedTexture), report))
            return Release(report);

        if (canRestore)
        {
            Attempt(() => { target.RestoreVanilla(restartVanilla); return true; }, report);
            if (Attempt(() => !target.IsPresenting(attemptedTexture), report))
                return Release(report);
            if (Attempt(() => target.TryAcceptLease(portrait), report))
            {
                portrait = null;
                attemptedTexture = null;
                return true;
            }
        }

        // A displayed or unobservable texture stays leased until a later observation
        // confirms that the widget dropped it or accepted ownership.
        return false;
    }

    public void Dispose()
    {
        if (!TryRetire(canRestore: true, restartVanilla: false, _ => { }))
            throw new InvalidOperationException("The widget still presents the owned portrait.");
    }

    private bool Release(Action<Exception> report)
    {
        ILocalPortrait owned = portrait;
        portrait = null;
        attemptedTexture = null;
        Attempt(() => { owned.Dispose(); return true; }, report);
        return true;
    }

    private static bool Attempt(Func<bool> operation, Action<Exception> report)
    {
        try
        {
            return operation();
        }
        catch (Exception error)
        {
            report(error);
            return false;
        }
    }
}
