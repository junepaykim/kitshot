using System;

namespace Kitshot.ManagerPortrait;

// A scan can temporarily hide the winning key. Keep the lease, pause new presentations,
// then resolve once when the finished scan changes the native mapping snapshot.
internal sealed class MappingTracker
{
    private Fm27.MappingStamp snapshot;
    private readonly Func<bool> sameWinningFile;

    public MappingTracker(Fm27.MappingStamp snapshot, Func<bool> sameWinningFile)
    {
        this.snapshot = snapshot;
        this.sameWinningFile = sameWinningFile;
    }

    public bool Scanning { get; private set; }

    public bool IsSelected(Fm27.MappingStamp current, bool scanning)
    {
        bool finishedScan = Scanning && !scanning;
        Scanning = scanning;
        if (scanning)
            return true;
        if (current == null)
            return false;
        if (!finishedScan && snapshot.Matches(current))
            return true;
        if (!sameWinningFile())
            return false;
        snapshot = current;
        return true;
    }
}
