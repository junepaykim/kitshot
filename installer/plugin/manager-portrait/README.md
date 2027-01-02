# Kitshot Manager Portrait

This isolated BepInEx IL2CPP plugin applies FM's winning local 2D portrait to a
human manager in the shared PersonPicture widget. Version 1.2.0 checks Windows
x64 Steam FM27 and accepts ready BepInEx IL2CPP loaders across bleeding-edge
and stable builds. A different FM27 patch or loader can use the same DLL if
its generated and native interop and live portrait binding pass the checks
below. Local success is specific to the installation and the exact game,
loader and plugin bytes.

The manifest's tested builds refer to read-only generated interop and loader
checks on Steam 27.2.0.2531741 and 27.2.1.2536568 with BepInEx 6.0.0-be.793.
The pinned 1.1.0 build reproduced the same DLL twice and passed the offline
fixtures. The user confirmed working in-game portraits and approved bundling
1.1.0. The visual report did not identify the loaded DLL
by hash. Version 1.2.0 relies on local probes for other ready loaders.
The compile-time reference archive remains pinned for reproducibility.

## Reproduce the candidate

Use Windows x64 PowerShell 7.7.0, which includes the pinned Roslyn compiler,
and an extracted copy of the public BepInEx 6.0.0-be.793 Windows x64 IL2CPP
distribution. The build validates each compiler and reference file against the
digest in the build script. The public archive is from BepInEx commit
dbc82f05b8ea34833de5b6a723eb60dd8398e0b1 and has SHA-256
5b63d7d0e92a2448ccd13b738ff95ff1cc1026c6d718555d4df8e6c824953ac4.
FM and Unity types are resolved from the running game's generated interop
assemblies when the plugin loads. Run both scripts in native Windows PowerShell.
A Windows checkout or a Windows-accessible WSL UNC checkout works with the
same pinned references.

```powershell
.\installer\plugin\manager-portrait\test.ps1
.\installer\plugin\manager-portrait\build.ps1 -BepInExDirectory C:\path\to\extracted\BepInEx -OutputDirectory .\dist\bug022-resource
```

The build also accepts KITSHOT_BEPINEX_BUILD_ROOT for the reference root. It
emits the AMD64 .NET 6 DLL and its SHA-256. The fixture suite requires PowerShell
and compiles the portrait binding and hook-selection code against synthetic
adapters. Pass `-Fm27ReadOnlyFixture <steam-install>` to the test script to verify
the managed surface against a stock generated interop directory without running FM.
Candidate output belongs in the ignored dist directory during qualification.
Build twice into separate output directories using the same pinned inputs and
compare the emitted DLL SHA-256 digests before bundling the release.

## Runtime contract

- Before patching, the plugin checks Steam app identity, the FM27 product
  version, a nonblank loader identity, a valid SHA-256 loader digest and the
  loader's generated-interop cache. The probe validates the reflected
  Il2CppInteropManager properties, metadata setting and checksum method.
  Missing or incompatible reflected members record `hook.interop` and
  quarantine that exact fingerprint as incompatible, leaving vanilla portraits
  available. It also verifies assembly origin, exact managed member signatures
  and the native hook pointer against the unique native overload. Unexpected
  or stale interop stops the probe.
- The first verified assignment records local success. An unopened page or a
  binding without a usable local resource stays pending. Unreadable portraits
  and ordinary rebinds preserve any prior success. A confirmed binding
  fault disables further substitution and returns existing leases to the
  vanilla path when possible. An interrupted provisional check stays blocked
  for the same fingerprint until the user rechecks. A deferred resource load
  stays pending between callbacks. A changed fingerprint or regenerated
  interop cache allows another probe. The checkpoint covers synchronous
  provisional operations through assignment. It cannot detect a crash in
  a later render after the assignment returns.
- A Windows sharing or lock violation during preflight preserves previous
  evidence and retries on the next launch. A missing or inaccessible Steam
  manifest or version DLL records `hook.platform`. Repair the file and
  request a recheck. A missing or unreadable interop stamp records
  `interop.stale-cache`. Regenerating that cache allows a fresh probe.

- The sole patch is a Harmony prefix for the static
  FM.UI.ManagerCloseupShotGenerator.SetManagerCloseupImage(SI.Bindable.SIImage,
  SI.Bindable.DynamicReference, System.Int32) overload returning System.Void.
  The verified graph connects it to PersonImage beneath manager-portrait and
  passes person.HumanCharacterSettings and person.UniqueId. The adapter checks
  the actual manager graph and re-reads those same sockets to reject a stale
  target or reused row. The target build passes the graphics UID as a signed
  Int32. This candidate leaves nonpositive values, including unsigned IDs with
  the high bit set, on FM's original path until their key format is verified.
- SI.Core.ResourcesSubsystem resolves newgen_UID before person_UID. The
  adapter requires the selected local provider, a present file, and a
  successful local texture handle. FM owns priority among local packs. If a
  selected local mapping fails to load, FM's vanilla closeup stays available.
- Vanilla assigns the image through SIImage.SetImage(Texture2D), which signals
  Binder.SetElementReady. A warm substitution uses that exact setter when a
  same-UID vanilla fallback is cached. Cold substitution waits for pending
  vanilla callbacks on the target and checks the displayed vanilla texture
  against FM's cache for the current graphics UID. It then assigns the local
  texture while retaining the completed native binding. A later same-UID
  vanilla draw triggers reapplication.
- The first local lookup verifies the selected file. The display watcher
  checks the bound person and FM's in-memory map every 500 ms. A scan pauses
  new assignments while the current image stays leased. After a rescan or map
  change the plugin checks the winning local file once. An unrelated scan
  keeps the picture in place. A changed or missing winner retires the lease.
- A retired displayed lease passes to FM only when its image-loading slot
  accepts ownership. If restoring vanilla and transferring ownership both
  fail, a main-thread callback observes the widget through a native weak
  reference. The lease remains active until the widget changes its image,
  accepts ownership, or goes away. Dynamic unloading waits while a retired
  lease remains observable.

## QA diagnostics

Outcome records are rate-limited per stage. The BepInEx log records hook
activation, a portrait bind's graphics UID, target and local-provider
decisions, warm or deferred assignments, and the member involved in a
reflection failure. The stock QA profile hit an ambiguous inherited
IsVisible(Int32) lookup. The diagnostic candidate selects the most-derived
exact declaration and retains the vanilla path for a same-type ambiguity.
