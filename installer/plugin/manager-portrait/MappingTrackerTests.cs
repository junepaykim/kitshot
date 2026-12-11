using System;

namespace Kitshot.ManagerPortrait;

internal static class MappingTrackerTests
{
    public static void Run()
    {
        var initial = new Fm27.MappingStamp((IntPtr)1, (IntPtr)2, 0, Array.Empty<Fm27.PathScan>());
        var afterScan = initial with { Version = 1 };
        int resolutions = 0;
        bool winnerStillMatches = true;
        var tracker = new MappingTracker(initial, () =>
        {
            resolutions++;
            return winnerStillMatches;
        });

        Check(tracker.IsSelected(initial, false) && resolutions == 0);
        Check(tracker.IsSelected(null, true) && tracker.Scanning && resolutions == 0);
        Check(tracker.IsSelected(null, true) && resolutions == 0);
        Check(tracker.IsSelected(afterScan, false) && !tracker.Scanning && resolutions == 1);
        Check(tracker.IsSelected(afterScan, false) && resolutions == 1);
        Check(tracker.IsSelected(null, true));
        Check(tracker.IsSelected(afterScan, false) && resolutions == 2);
        winnerStillMatches = false;
        Check(!tracker.IsSelected(initial, false) && resolutions == 3);
        Check(!tracker.IsSelected(null, false) && resolutions == 3);

        // The active alias may resolve from FM's local index before it has any raw map entry.
        var localIndexOnly = initial with { Locations = IntPtr.Zero, Version = 0 };
        var preferredAppeared = localIndexOnly with { PreferredLocations = (IntPtr)9, PreferredVersion = 1 };
        var numeric = new MappingTracker(localIndexOnly, () => false);
        Check(numeric.IsSelected(localIndexOnly, false));
        Check(!numeric.IsSelected(preferredAppeared, false));
        Check(!preferredAppeared.Matches(preferredAppeared with { PreferredVersion = 2 }));
    }

    private static void Check(bool value)
    {
        if (!value) throw new InvalidOperationException("Mapping tracker fixture failed.");
    }
}
