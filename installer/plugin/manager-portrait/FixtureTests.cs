using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Reflection.Emit;

namespace Kitshot.ManagerPortrait;

public static class FixtureTests
{
    private const int ManagerUid = 2002194642;
    private const int SaveLocalId = 2002194641;
    private const int OtherManagerUid = 2002194643;
    private const string FixtureLoaderIdentity = "6.0.0-be.793+dbc82f05b8ea34833de5b6a723eb60dd8398e0b1";
    private const string FixtureLoaderDigest = "bd556379b6ad83f5fdc57b768776c1138bad45eef491d18f832806d5f1ffecae";

    public static string Run()
    {
        Action[] groups =
        {
            SelectLocalMapping,
            LeaveUnmappedAndUnsupportedIdsVanilla,
            MatchOnlyVerifiedOverload,
            ProbeFingerprintAndSessionOutcomes,
            RewriteCheckpointAfterTruncationFailure,
            InstallationKeyVectors,
            ProbeRetriesTransientPreflightIo,
            ProbeReportsPersistentPreflightIo,
            ProbeRunsAssignmentAndRestoresVanilla,
            ProbeKeepsOrdinaryDeclinesLocal,
            ProbeBlocksConfirmedWidgetRejection,
            ProbeSurvivesConcurrentEvidenceReader,
            VerifyCacheGeneration,
            PreserveBothCompletionOrders,
            PreserveVanillaOnFailure,
            RecycleAndReleaseLeases,
            TrackResourceReloadInMemory,
            TransferDisplayedLease,
            RetainDisplayedLeaseUntilDisplaced,
            RetiredQueueObservesTheNewBindWithoutRestoring,
            RetiredQueueReleasesCollectedTargetsAndReinstallsWatch,
            RetiredQueueRetainsLeaseWhenWatchRegistrationFails,
            RetiredQueueRefusesUnsafeUnloadAndRetriesUnregistration,
            ProbeKeepsVanillaWhenFaultReportingThrows,
            MappingTrackerTests.Run,
            ReflectionFixtures.Run,
        };
        foreach (Action group in groups)
        {
            group();
            Console.WriteLine("PASS " + group.Method.DeclaringType.Name + "." + group.Method.Name);
        }
        return $"Manager portrait fixture groups passed ({groups.Length} groups).";
    }

    public static string VerifyCanonicalAlias(string alias, string actual)
    {
        string canonicalAlias = RuntimeProbe.CanonicalRoot(alias);
        Check(canonicalAlias == actual);
        Check(ProbeEvidence.InstallationKey(canonicalAlias) == ProbeEvidence.InstallationKey(actual));
        string key = ProbeEvidence.InstallationKey(actual);
        var identity = new ProbeIdentity(key, new string('a', 64), new string('b', 64), new string('c', 64),
            FixtureLoaderIdentity, FixtureLoaderDigest, new string('d', 64), 0);
        try
        {
            using var probe = ProbeEvidence.Open(alias, actual, identity);
            throw new InvalidOperationException("Evidence accepted a redirected path.");
        }
        catch (IOException) { }
        return "PASS FixtureTests.VerifyCanonicalAlias";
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

    // Invoked explicitly against an installed game's generated wrappers. This resolves
    // managed metadata only and leaves the game and loader files read-only.
    public static string ValidateInteropSurface(string root)
    {
        Check(RuntimeProbe.IsFm27Steam(root));
        string bepInEx = Path.Combine(root, "BepInEx");
        string core = Path.Combine(bepInEx, "core");
        string loaderPath = Path.Combine(core, "BepInEx.Unity.IL2CPP.dll");
        string loaderDigest = ProbeEvidence.Digest(loaderPath);
        string loaderIdentity;
        string cache = Path.Combine(bepInEx, "interop");
        Assembly Resolve(object sender, ResolveEventArgs args)
        {
            string file = new AssemblyName(args.Name).Name + ".dll";
            string path = Path.Combine(cache, file);
            if (!File.Exists(path))
                path = Path.Combine(core, file);
            return File.Exists(path) ? Assembly.LoadFrom(path) : null;
        }
        AppDomain.CurrentDomain.AssemblyResolve += Resolve;
        try
        {
            Assembly loader = Assembly.LoadFrom(loaderPath);
            loaderIdentity = loader.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
            Check(RuntimeProbe.IsSupportedPlatform(true, loaderIdentity, loaderDigest));
            var fm = new Fm27(name => RuntimeProbe.LoadInterop(name, cache, core), (_, _) => { });
            Check(fm.Hook.ReturnType == typeof(void));
        }
        finally
        {
            AppDomain.CurrentDomain.AssemblyResolve -= Resolve;
        }
        string version = System.Diagnostics.FileVersionInfo.GetVersionInfo(
            Path.Combine(root, "fm_Data", "Plugins", "x86_64", "game_plugin.dll")).ProductVersion;
        return $"FM27 {version} generated interop surface passed at {root} (read-only). Loader {loaderIdentity}, SHA-256 {loaderDigest}.";
    }

    private static void ProbeFingerprintAndSessionOutcomes()
    {
        const string loader = FixtureLoaderIdentity;
        const string digest = FixtureLoaderDigest;
        foreach (string identity in new[] { loader, "6.0.0-be.794+new", "6.0.0-be.700", "6.0.0" })
        {
            Check(RuntimeProbe.IsSupportedPlatform(true, identity, digest));
            Check(RuntimeProbe.IsSupportedPlatform(true, identity, new string('F', 64)));
            Check(!RuntimeProbe.IsSupportedPlatform(false, identity, digest));
        }
        foreach (string identity in new[] { null, "", " \t" })
            Check(!RuntimeProbe.IsSupportedPlatform(true, identity, digest));
        foreach (string invalid in new[] { null, "", "changed", new string('g', 64),
            new string('a', 63), new string('a', 65), digest + "\n" })
            Check(!RuntimeProbe.IsSupportedPlatform(true, loader, invalid));
        Check(RuntimeProbe.ReadSteamField("\"appid\" \"4530370\"", "appid") == "4530370");
        Check(RuntimeProbe.ReadSteamField("\"appid\" \"4530370\" \"appid\" \"999\"", "appid") == null);

        string temp = Directory.CreateTempSubdirectory("kitshot-probe-").FullName;
        try
        {
            string game = Directory.CreateDirectory(Path.Combine(temp, "fm")).FullName;
            string app = Directory.CreateDirectory(Path.Combine(temp, "app")).FullName;
            string key = ProbeEvidence.InstallationKey(game);
            string file = Path.Combine(app, "Kitshot", "manager-portrait", key + ".json");
            var known = new ProbeIdentity(key,
                "d37abae9ac7afb94024d56f8268d754ca5be002da306dc368c976d3c53109f02",
                "d843c9ecf27056198a91bebc6037cc63e7eff6d0b3cca77dff23c81c93f2014f",
                "e3af42f015c7e189078e5f9918abb00138d1b6a411150f945b721f0add30a78e", loader, digest, new string('a', 64), 24);
            using (var probe = ProbeEvidence.Open(app, game, known))
            {
                Check(!probe.IsAssigned && !probe.IsBlocked && !probe.IsChecking);
                probe.Write("checking", "hook.patch");
                probe.Write("pending", "binding.awaiting-opportunity");
                Check(!probe.IsAssigned && !probe.IsBlocked && !probe.IsChecking);
                probe.Begin("checking", "assign.widget");
                probe.Write("checking", "assign.widget");
                Check(probe.IsChecking && !probe.IsAssigned);
            }
            using (var restarted = ProbeEvidence.Open(app, game, known))
            {
                Check(restarted.IsChecking);
                Check(!restarted.Prepare());
                Check(restarted.IsBlocked && !restarted.IsAssigned);
            }
            using (var unchanged = ProbeEvidence.Open(app, game, known))
                Check(!unchanged.Prepare());
            var updated = known with { game_assembly_sha256 = new string('b', 64) };
            using (var retry = ProbeEvidence.Open(app, game, updated))
            {
                Check(retry.Prepare() && !retry.IsChecking && !retry.IsAssigned);
                retry.Write("checking", "resource.open");
                retry.Write("assigned", "binding.assigned");
                Check(retry.IsAssigned);
            }
            using (var unchanged = ProbeEvidence.Open(app, game, updated))
                Check(unchanged.IsAssigned);
            foreach (ProbeIdentity changed in new[] {
                updated with { fm_exe_sha256 = new string('c', 64) },
                updated with { metadata_sha256 = new string('d', 64) },
                updated with { loader_identity = "changed" },
                updated with { loader_sha256 = new string('e', 64) },
                updated with { dll_sha256 = new string('f', 64) },
                updated with { interop_stamp = 25 }
            })
            {
                using var retry = ProbeEvidence.Open(app, game, changed);
                Check(!retry.IsAssigned && !retry.IsBlocked);
            }
            var written = File.ReadAllText(file);
            foreach (string invalid in new[] {
                written.Replace("binding.assigned", "hook.patch"),
                written.Replace("\"probe_revision\":1", "\"probe_revision\":3"),
                written.Insert(1, "\"stage\":\"binding.assigned\","),
                written.Substring(0, written.Length - 1),
                new string('z', 4100)
            })
            {
                File.WriteAllText(file, invalid);
                using var retry = ProbeEvidence.Open(app, game, updated);
                Check(!retry.IsAssigned && !retry.IsBlocked && !retry.IsChecking);
            }
            try
            {
                using var unsafeProbe = ProbeEvidence.Open(game, game, known);
                throw new InvalidOperationException("Evidence was created in the game.");
            }
            catch (IOException) { }
            Check(Directory.GetFileSystemEntries(game).Length == 0);
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    private sealed class FailingCheckpoint : FileStream
    {
        internal bool FailAfterTruncate;

        internal FailingCheckpoint(string path)
            : base(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None) { }

        public override void SetLength(long value)
        {
            base.SetLength(value);
            if (FailAfterTruncate)
            {
                FailAfterTruncate = false;
                throw new IOException("Injected checkpoint failure after truncation.");
            }
        }
    }

    private static void RewriteCheckpointAfterTruncationFailure()
    {
        foreach (bool failDuringClear in new[] { false, true })
        {
            string temp = Directory.CreateTempSubdirectory("kitshot-checkpoint-").FullName;
            try
            {
                string game = Directory.CreateDirectory(Path.Combine(temp, "fm")).FullName;
                string key = ProbeEvidence.InstallationKey(game);
                var identity = new ProbeIdentity(key, new string('a', 64), new string('b', 64), new string('c', 64),
                    FixtureLoaderIdentity, FixtureLoaderDigest, new string('d', 64), 123);
                string folder = Directory.CreateDirectory(Path.Combine(temp, "Kitshot", "manager-portrait")).FullName;
                string path = Path.Combine(folder, key + ".json");
                // Substitute only the file handle. Use the real exclusive lock, writer and recovery path.
                using (var file = new FailingCheckpoint(path + ".lock"))
                using (var probe = (ProbeEvidence)Activator.CreateInstance(typeof(ProbeEvidence),
                    BindingFlags.NonPublic | BindingFlags.Instance, null, new object[] { path, identity, file }, null))
                {
                    probe.Begin("checking", "resource.open");
                    Check(file.Length > 0);
                    file.FailAfterTruncate = true;
                    try
                    {
                        if (failDuringClear)
                            probe.ClearCheckpoint();
                        else
                            probe.Begin("checking", "assign.widget");
                        throw new InvalidOperationException("Expected checkpoint write failure.");
                    }
                    catch (IOException) { }
                    Check(!file.FailAfterTruncate && file.Length == 0);
                    probe.Begin("checking", "resource.open");
                    Check(file.Length > 0);
                }
                using var restarted = ProbeEvidence.Open(temp, game, identity);
                Check(!restarted.Prepare() && restarted.IsBlocked);
                var written = System.Text.Json.JsonSerializer.Deserialize<ProbeResult>(File.ReadAllText(path));
                Check(written.Matches(identity) && written.state == "failed" && written.stage == "session.interrupted");
            }
            finally
            {
                Directory.Delete(temp, recursive: true);
            }
        }
    }

    private static void InstallationKeyVectors()
    {
        Check(ProbeEvidence.InstallationKey(@"C:/Program Files (x86)/Steam/steamapps/common/Football Manager 27/")
            == "d360e45b8e5b6f1195c19b91a0b6802806944fcecd7aced954c0f612c379f763");
        Check(ProbeEvidence.InstallationKey(@"E:\SteamLibrary\steamapps\common\Football Manager 27")
            == "2024d73ab46fd06aafe4ef6c6a83bba71015127ca1b0d01a85b46437a661bb76");
        Check(ProbeEvidence.InstallationKey(@"C:\İstanbul\ＦＭ\Équipe\Football Manager 27")
            == "b94e7e1a587828cc4c630046257f6dbfa939cc81224508748fc4f66c4f41e6c5");
    }

    private static void ProbeRetriesTransientPreflightIo()
    {
        foreach (Exception error in new Exception[] {
            new IOException("Injected Steam sharing violation.", unchecked((int)0x80070020)),
            new TargetInvocationException(new TypeInitializationException("Loader",
                new IOException("Injected cache lock violation.", unchecked((int)0x80070021)))),
        })
        {
            foreach (bool previouslyAssigned in new[] { false, true })
            {
                WithProbe((probe, path) =>
                {
                    if (previouslyAssigned)
                        probe.Write("assigned", "binding.assigned");
                    var stages = new List<string>();
                    var session = new ProbeSession(probe, () => throw new InvalidOperationException("Restored before patch"),
                        (stage, _) => stages.Add(stage));
                    Check(!session.Start(_ => throw error));
                    Check(session.Disabled && !probe.IsBlocked && !probe.IsChecking);
                    Check(previouslyAssigned == probe.IsAssigned && previouslyAssigned == File.Exists(path));
                    Check(new FileInfo(path + ".lock").Length == 0);
                    Check(stages.Count == 1 && stages[0] == "hook.preflight-io");
                }, restarted =>
                {
                    Check(restarted.Prepare() && !restarted.IsBlocked && restarted.IsAssigned == previouslyAssigned);
                    var retry = new ProbeSession(restarted, () => { }, (_, _) => { });
                    Check(retry.Start(checkpoint => checkpoint()) && !retry.Disabled);
                });
            }
        }

        WithProbe((probe, _) =>
        {
            var session = new ProbeSession(probe, () => { }, (_, _) => { });
            Check(!session.Start(checkpoint =>
            {
                checkpoint();
                throw new ProbeFault("hook.patch", new IOException("Injected native sharing violation.", unchecked((int)0x80070020)));
            }));
            Check(session.Disabled && probe.IsBlocked);
        }, restarted => Check(!restarted.Prepare()));
    }

    private static void ProbeReportsPersistentPreflightIo()
    {
        string temp = Directory.CreateTempSubdirectory("kitshot-preflight-").FullName;
        try
        {
            string steam = Directory.CreateDirectory(Path.Combine(temp, "steamapps")).FullName;
            string root = Directory.CreateDirectory(Path.Combine(steam, "common", "Football Manager 27")).FullName;
            string cache = Directory.CreateDirectory(Path.Combine(root, "BepInEx", "interop")).FullName;
            string stamp = Path.Combine(cache, "assembly-hash.txt");
            string manifest = Path.Combine(steam, "appmanifest_4530370.acf");
            string build = Path.Combine(root, "fm_Data", "Plugins", "x86_64", "game_plugin.dll");
            Directory.CreateDirectory(Path.GetDirectoryName(build));
            string assembly = Path.Combine(root, "GameAssembly.dll");
            string metadata = RuntimeProbe.MetadataPath(root);
            Directory.CreateDirectory(Path.GetDirectoryName(metadata));
            File.WriteAllText(assembly, "fixture");
            File.WriteAllText(metadata, "fixture");
            string checksum = new string('f', 32);
            File.WriteAllText(stamp, checksum);
            File.WriteAllText(manifest, "\"appid\" \"4530370\" \"name\" \"Football Manager 27\" "
                + "\"installdir\" \"Football Manager 27\"");
            File.WriteAllText(build, "fixture");
            string key = ProbeEvidence.InstallationKey(root);
            var original = new ProbeIdentity(key, new string('a', 64), new string('b', 64), new string('c', 64),
                FixtureLoaderIdentity, FixtureLoaderDigest, new string('d', 64), RuntimeProbe.InteropStamp(root));
            Check(original.interop_stamp > 0);
            string result = Path.Combine(temp, "Kitshot", "manager-portrait", key + ".json");

            void AssertFailure(string stage, Action read, long expectedStamp)
            {
                using (var prior = ProbeEvidence.Open(temp, root, original))
                    prior.Write("assigned", "binding.assigned");
                var current = original with { interop_stamp = RuntimeProbe.InteropStamp(root) };
                Check(current.interop_stamp == expectedStamp);
                using (var probe = ProbeEvidence.Open(temp, root, current))
                {
                    var diagnostics = new List<string>();
                    var session = new ProbeSession(probe, () => { }, (name, _) => diagnostics.Add(name));
                    Check(!session.Start(_ => read()));
                    Check(session.Disabled && probe.IsBlocked && !probe.IsAssigned);
                    Check(diagnostics.Count == 1 && diagnostics[0] == stage);
                }
                var written = System.Text.Json.JsonSerializer.Deserialize<ProbeResult>(File.ReadAllText(result));
                Check(written.Matches(current) && written.state == "incompatible" && written.stage == stage);
                using var restart = ProbeEvidence.Open(temp, root, current);
                bool attempted = false;
                var retry = new ProbeSession(restart, () => { }, (_, _) => { });
                Check(!retry.Start(_ => attempted = true) && !attempted && retry.Disabled && !restart.IsAssigned);
            }

            foreach (string path in new[] { manifest, build })
            {
                File.Move(path, path + ".held");
                AssertFailure("hook.platform", () => RuntimeProbe.IsFm27Steam(root), original.interop_stamp);
                File.Move(path + ".held", path);
            }
            AssertFailure("hook.platform", () => RuntimeProbe.IsFm27Steam(root,
                _ => throw new UnauthorizedAccessException()), original.interop_stamp);
            foreach (Exception error in new Exception[] { new IOException(), new UnauthorizedAccessException() })
                AssertFailure("interop.stale-cache", () => RuntimeProbe.ValidateInteropFiles(root, assembly, metadata,
                    cache, stamp, () => throw new TargetInvocationException(new TypeInitializationException("Loader", error))),
                    original.interop_stamp);

            File.Move(stamp, stamp + ".held");
            AssertFailure("interop.stale-cache", () =>
                RuntimeProbe.ValidateInteropFiles(root, assembly, metadata, cache, stamp, () => checksum), 0);
            File.Move(stamp + ".held", stamp);
            Check(RuntimeProbe.InteropStamp(root) == original.interop_stamp);
            using var recovered = ProbeEvidence.Open(temp, root, original);
            Check(!recovered.IsAssigned && !recovered.IsBlocked);
            var fresh = new ProbeSession(recovered, () => { }, (_, _) => { });
            Check(fresh.Start(checkpoint =>
            {
                RuntimeProbe.ValidateInteropFiles(root, assembly, metadata, cache, stamp, () => checksum);
                checkpoint();
            }));
            Check(!recovered.IsAssigned);
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    private static void ProbeRunsAssignmentAndRestoresVanilla()
    {
        WithProbe((probe, evidencePath) =>
        {
            PortraitBinding binding = null;
            var target = new Target();
            var stages = new List<string>();
            var session = new ProbeSession(probe, () =>
            {
                if (binding != null)
                    Check(binding.TryRetire(canRestore: true, restartVanilla: true, error => throw error));
            }, (stage, _) => stages.Add(stage));
            Check(session.Start(checkpoint =>
            {
                checkpoint();
                Check(probe.IsChecking);
            }));
            Check(!probe.IsChecking && !probe.IsAssigned);
            var lookup = new Lookup();
            Check(session.Bind(() => PortraitBinding.Open(target, lookup, ManagerUid) == null, () => "resource.open"));
            Check(!probe.IsChecking && !probe.IsAssigned);

            var portrait = lookup.Add($"newgen_{ManagerUid}", LoadState.Pending, new object());
            Check(session.Bind(() =>
            {
                session.BeforeResourceOpen();
                Check(probe.IsChecking);
                binding = PortraitBinding.Open(target, lookup, ManagerUid, session.BeforeAssignment);
                return !binding.CanReplaceVanilla();
            }, () => "assign.warm"));
            Check(!probe.IsChecking && new FileInfo(evidencePath + ".lock").Length == 0);
            target.FinishVanilla();
            object vanilla = target.Presented;
            session.PollBinding(binding, false, () => throw new InvalidOperationException("retired pending binding"), () => { });
            Check(!probe.IsAssigned && ReferenceEquals(vanilla, target.Presented));

            portrait.State = LoadState.Ready;
            session.PollBinding(binding, false, () => throw new InvalidOperationException("retired ready binding"),
                () => Check(binding.HasPresented));
            Check(probe.IsAssigned && ReferenceEquals(portrait.Texture, target.Presented));

            target.RenderLateVanilla();
            target.LeavePortraitOnRebind = true;
            session.PollBinding(binding, false, () => throw new InvalidOperationException("treated fault as decline"), () => { });
            Check(session.Disabled && probe.IsBlocked && !probe.IsAssigned);
            Check(ReferenceEquals(vanilla, target.Presented) && portrait.Releases == 1);
            Check(stages.Count == 1 && stages[0] == "assign.binding-changed");
            Check(session.Bind(() => throw new InvalidOperationException("retry"), () => "binding.poll"));
        });

        WithProbe((probe, _) =>
        {
            bool restored = false;
            var session = new ProbeSession(probe, () => restored = true, (_, _) => { });
            Check(!session.Start(_ => throw new ProbeFault("interop.stale-cache")));
            Check(session.Disabled && probe.IsBlocked && restored && !probe.IsAssigned);
        });

        WithProbe((probe, _) =>
        {
            probe.Write("assigned", "binding.assigned");
            var session = new ProbeSession(probe, () => { }, (_, _) => { });
            Check(session.Start(checkpoint =>
            {
                checkpoint();
                Check(probe.IsAssigned && !probe.IsChecking);
            }));
            var target = new Target();
            var lookup = new Lookup();
            var portrait = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
            var binding = PortraitBinding.Open(target, lookup, ManagerUid, session.BeforeAssignment);
            Check(!session.Bind(() => !binding.CanReplaceVanilla(), () => "assign.warm"));
            Check(ReferenceEquals(target.Presented, portrait.Texture));
            session.Poll(() => Check(binding.TryRetire(true, false, error => throw error)), () => "binding.detach");
            Check(probe.IsAssigned && portrait.Releases == 1 && !session.Disabled
                && !ReferenceEquals(target.Presented, portrait.Texture));
        });
    }

    private static void ProbeKeepsOrdinaryDeclinesLocal()
    {
        foreach (bool priorAssignment in new[] { false, true })
        {
            Action<Target, Local>[] declines =
            {
                (target, _) => target.DeclineAssignment = true,  // texture or verified vanilla unavailable
                (target, _) => target.IsCurrent = false,         // row rebound before the setter
                (target, _) => target.RebindAndDisplace = true,  // row rebound during the setter
                (_, portrait) => portrait.State = LoadState.Failed,
                (_, portrait) => portrait.IsStillSelected = false,
            };
            foreach (var decline in declines)
            {
                WithProbe((probe, _) =>
                {
                    if (priorAssignment)
                        probe.Write("assigned", "binding.assigned");
                    var stages = new List<string>();
                    var session = new ProbeSession(probe, () => throw new InvalidOperationException("restored all bindings"),
                        (stage, _) => stages.Add(stage));
                    Check(session.Start(checkpoint => checkpoint()));

                    var target = new Target();
                    target.FinishVanilla();
                    object vanilla = target.Presented;
                    var lookup = new Lookup();
                    var portrait = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
                    var binding = PortraitBinding.Open(target, lookup, ManagerUid, session.BeforeAssignment);
                    decline(target, portrait);

                    session.PollBinding(binding, false,
                        () => Check(binding.TryRetire(true, true, error => throw error)),
                        () => throw new InvalidOperationException("certified a declined assignment"));
                    Check(!session.Disabled && !probe.IsBlocked && !probe.IsChecking && probe.IsAssigned == priorAssignment);
                    Check(portrait.Releases == 1 && ReferenceEquals(vanilla, target.Presented));
                    Check(stages.Count == 0);

                    // An unrelated manager with a usable mapping can still be bound.
                    lookup.Add($"newgen_{OtherManagerUid}", LoadState.Ready, new object());
                    var usable = new Target();
                    usable.FinishVanilla();
                    using var retry = PortraitBinding.Open(usable, lookup, OtherManagerUid, session.BeforeAssignment);
                    session.PollBinding(retry, false,
                        () => throw new InvalidOperationException("declined usable assignment"),
                        () => Check(retry.HasPresented));
                    Check(probe.IsAssigned && !session.Disabled);
                });
            }
        }
    }

    private static void ProbeBlocksConfirmedWidgetRejection()
    {
        WithProbe((probe, _) =>
        {
            var target = new Target { WidgetRejectsAssignment = true };
            target.FinishVanilla();
            object vanilla = target.Presented;
            var lookup = new Lookup();
            var portrait = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
            PortraitBinding binding = null;
            var stages = new List<string>();
            var session = new ProbeSession(probe,
                () => Check(binding.TryRetire(true, true, error => throw error)), (stage, _) => stages.Add(stage));
            Check(session.Start(checkpoint => checkpoint()));
            binding = PortraitBinding.Open(target, lookup, ManagerUid, session.BeforeAssignment);

            session.PollBinding(binding, false, () => throw new InvalidOperationException("treated fault as decline"), () => { });
            Check(session.Disabled && probe.IsBlocked && !probe.IsAssigned);
            Check(stages.Count == 1 && stages[0] == "assign.widget-rejected");
            Check(portrait.Releases == 1 && ReferenceEquals(vanilla, target.Presented));
        });
    }

    private static void ProbeSurvivesConcurrentEvidenceReader()
    {
        WithProbe((probe, path) =>
        {
            var stages = new List<string>();
            var session = new ProbeSession(probe, () => throw new InvalidOperationException("unexpected restore"),
                (stage, _) => stages.Add(stage));
            probe.Write("pending", "binding.awaiting-opportunity");

            // Match a normal reader that grants read/write access but omits
            // FILE_SHARE_DELETE. Replacement must hit the Windows sharing failure.
            using (var reader = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            {
                Check(session.Start(checkpoint => checkpoint()));
                Check(session.Bind(() =>
                {
                    session.BeforeResourceOpen();
                    return true;
                }, () => "resource.open"));
                session.Poll(() => { session.BeforeAssignment(); session.RecordAssignment(); }, () => "assign.widget");
                Check(!session.Disabled && !probe.IsBlocked && !probe.IsChecking && !probe.IsAssigned);
                Check(new FileInfo(path + ".lock").Length == 0);
                Check(stages.Count >= 4 && stages.TrueForAll(stage => stage == "session.evidence"));
            }

            session.Poll(() => { }, () => "binding.poll");
            Check(probe.IsAssigned && !session.Disabled);
        });

    }

    private static void WithProbe(Action<ProbeEvidence, string> test, Action<ProbeEvidence> afterRestart = null)
    {
        string temp = Directory.CreateTempSubdirectory("kitshot-session-").FullName;
        try
        {
            string game = Directory.CreateDirectory(Path.Combine(temp, "fm")).FullName;
            string app = Directory.CreateDirectory(Path.Combine(temp, "app")).FullName;
            string key = ProbeEvidence.InstallationKey(game);
            var identity = new ProbeIdentity(key, new string('a', 64), new string('b', 64), new string('c', 64),
                FixtureLoaderIdentity, FixtureLoaderDigest, new string('d', 64), 123);
            using (var probe = ProbeEvidence.Open(app, game, identity))
            {
                try
                {
                    using var competitor = ProbeEvidence.Open(app, game, identity);
                    throw new InvalidOperationException("Two sessions acquired the same writer lock.");
                }
                catch (IOException) { }
                test(probe, Path.Combine(app, "Kitshot", "manager-portrait", key + ".json"));
            }
            if (afterRestart != null)
            {
                using var restarted = ProbeEvidence.Open(app, game, identity);
                afterRestart(restarted);
            }

        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    private static void VerifyCacheGeneration()
    {
        string expected = new string('a', 32);
        DateTime metadata = new DateTime(2026, 12, 15, 2, 35, 17, DateTimeKind.Utc);
        DateTime generated = metadata.AddSeconds(45);
        DateTime stamp = generated.AddSeconds(3);
        Check(RuntimeProbe.CacheMatches(expected, expected, metadata, stamp));
        Check(!RuntimeProbe.CacheMatches(expected, new string('b', 32), metadata, stamp));
        Check(!RuntimeProbe.CacheMatches(expected, expected, stamp, metadata));
        Check(RuntimeProbe.InGeneration(generated, metadata, stamp));
        Check(!RuntimeProbe.InGeneration(metadata.AddSeconds(-1), metadata, stamp));
        Check(!RuntimeProbe.InGeneration(stamp.AddSeconds(1), metadata, stamp));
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

        var failedTarget = new Target { DeclineAssignment = true };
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

    private static void ProbeKeepsVanillaWhenFaultReportingThrows()
    {
        WithProbe((probe, path) =>
        {
            var target = new Target { ThrowOnAssignment = true };
            var lookup = new Lookup();
            var portrait = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
            PortraitBinding binding = null;
            var session = new ProbeSession(probe,
                () => Check(binding.TryRetire(true, true, error => throw error)),
                (_, _) => throw new InvalidOperationException("Injected diagnostics failure."));
            Check(session.Start(checkpoint => checkpoint()));
            binding = PortraitBinding.Open(target, lookup, ManagerUid, session.BeforeAssignment);

            Check(session.Bind(() => !binding.CanReplaceVanilla(), () => "assign.warm"));
            Check(session.Disabled && probe.IsBlocked && portrait.Releases == 1 && target.Completions == 0);
            Check(File.ReadAllText(path).Contains("\"stage\":\"assign.warm\""));
        });

        WithProbe((probe, path) =>
        {
            var target = new Target { ThrowOnAssignment = true };
            target.FinishVanilla();
            object vanilla = target.Presented;
            var lookup = new Lookup();
            var portrait = lookup.Add($"newgen_{ManagerUid}", LoadState.Ready, new object());
            PortraitBinding binding = null;
            var session = new ProbeSession(probe,
                () => Check(binding.TryRetire(true, true, error => throw error)), (_, _) => { });
            Check(session.Start(checkpoint => checkpoint()));
            binding = PortraitBinding.Open(target, lookup, ManagerUid, session.BeforeAssignment);

            session.PollBinding(binding, false, () => throw new InvalidOperationException("retired without a fault"), () => { });
            Check(session.Disabled && probe.IsBlocked && portrait.Releases == 1 && target.Completions == 1);
            Check(ReferenceEquals(vanilla, target.Presented));
            Check(File.ReadAllText(path).Contains("\"stage\":\"binding.poll\""));
        });

        WithProbe((probe, path) =>
        {
            var target = new Target();
            var missing = new Lookup { ThrowOnOpen = true };
            var session = new ProbeSession(probe, () => { }, (_, _) => { });
            Check(session.Start(checkpoint => checkpoint()));
            Check(session.Bind(() => PortraitBinding.Open(target, missing, ManagerUid) == null, () => "resource.open"));
            Check(session.Disabled && probe.IsBlocked && target.Completions == 0);
            Check(File.ReadAllText(path).Contains("\"stage\":\"resource.open\""));
        });

        WithProbe((probe, path) =>
        {
            var session = new ProbeSession(probe, () => { }, (_, _) => { });
            Check(session.Start(checkpoint => checkpoint()));
            Check(session.Bind(() => throw new ProbeFault("interop.native-hook"), () => "resource.open"));
            Check(session.Disabled && probe.IsBlocked);
            Check(File.ReadAllText(path).Contains("\"stage\":\"resource.open\""));
        });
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
        public bool DeclineAssignment { get; set; }
        public bool WidgetRejectsAssignment { get; set; }
        public bool RebindAndDisplace { get; set; }
        public bool LeavePortraitOnRebind { get; set; }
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
            if (DeclineAssignment)
                return false;
            if (WidgetRejectsAssignment)
                return RuntimeContract.CheckAssignment(widgetHoldsPortrait: false, sameBinding: true);
            if (RebindAndDisplace)
            {
                IsCurrent = false;
                return RuntimeContract.CheckAssignment(widgetHoldsPortrait: false, sameBinding: false);
            }
            visual.Presented = texture;
            if (LeavePortraitOnRebind)
            {
                IsCurrent = false;
                return RuntimeContract.CheckAssignment(widgetHoldsPortrait: true, sameBinding: false);
            }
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
