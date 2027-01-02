using System;
using System.IO;
using System.Reflection;
using System.Reflection.Emit;

namespace Kitshot.ManagerPortrait;

internal static class ReflectionFixtures
{
    public static void Run()
    {
        ReplayKnownAndNewRuntimePreflight();
        RejectMissingOrRetypedLoaderMember();
        RejectMissingOrRetypedMember();
        RejectStaleOrAmbiguousNativeHook();
        RejectOtherInteropAssemblyOrigins();
        ResolveHiddenSwitchMethod();
        ResolvePropertyAndTypedIndexer();
        RejectSameTypeAmbiguity();
        RateLimitPerOutcome();
        NormalizeLocalResourcePaths();
    }

    private static void ReplayKnownAndNewRuntimePreflight()
    {
        string temp = Directory.CreateTempSubdirectory("kitshot-interop-").FullName;
        try
        {
            string steam = Directory.CreateDirectory(Path.Combine(temp, "steamapps")).FullName;
            string root = Directory.CreateDirectory(Path.Combine(steam, "common", "Football Manager 27")).FullName;
            string cache = Directory.CreateDirectory(Path.Combine(root, "BepInEx", "interop")).FullName;
            string metadata = RuntimeProbe.MetadataPath(root);
            Directory.CreateDirectory(Path.GetDirectoryName(metadata));
            string assembly = Path.Combine(root, "GameAssembly.dll");
            string stub = Path.Combine(cache, "FM.UI.dll");
            string stamp = Path.Combine(cache, "assembly-hash.txt");
            string gamePlugin = Path.Combine(root, "fm_Data", "Plugins", "x86_64", "game_plugin.dll");
            Directory.CreateDirectory(Path.GetDirectoryName(gamePlugin));
            File.WriteAllText(gamePlugin, "synthetic version resource");
            const string manifest = "\"appid\" \"4530370\" \"name\" \"Football Manager 27\" "
                + "\"installdir\" \"Football Manager 27\"";
            string manifestFile = Path.Combine(steam, "appmanifest_4530370.acf");
            File.WriteAllText(manifestFile, manifest);
            DateTime date = new DateTime(2026, 12, 19, 0, 0, 0, DateTimeKind.Utc);
            foreach (var (version, checksum, day) in new[] {
                ("27.2.1+2536568", new string('a', 32), date),
                ("27.3.0+2700000", new string('b', 32), date.AddDays(1))
            })
            {
                File.WriteAllText(assembly, version);
                File.WriteAllText(metadata, version);
                File.WriteAllText(stub, version);
                File.WriteAllText(stamp, checksum);
                File.SetLastWriteTimeUtc(assembly, day);
                File.SetLastWriteTimeUtc(metadata, day);
                File.SetLastWriteTimeUtc(stub, day.AddSeconds(10));
                File.SetLastWriteTimeUtc(stamp, day.AddSeconds(11));
                Check(RuntimeProbe.IsFm27Steam(root, _ => ("Football Manager 27", version)));
                Check(RuntimeProbe.ValidateInteropFiles(root, assembly, metadata, cache, stamp, () => checksum) == cache);
                Check(RuntimeProbe.ValidateInterop(root, Path.Combine(root, "BepInEx"), Path.Combine(root, "fm_Data"),
                    "fm", LoaderFixture(root, checksum, "")) == cache);
                Reject("hook.interop", () => RuntimeProbe.ValidateInterop(root, Path.Combine(root, "BepInEx"),
                    Path.Combine(root, "fm_Data"), "fm", LoaderFixture(root, checksum, "hash-null")));
                Check(RuntimeProbe.InteropStamp(root) == day.AddSeconds(11).ToFileTimeUtc());
                Reject("interop.redirected", () =>
                    RuntimeProbe.ValidateInteropFiles(root, assembly, temp, cache, stamp, () => checksum));
                Reject("interop.stale-cache", () =>
                    RuntimeProbe.ValidateInteropFiles(root, assembly, metadata, cache, stamp, () => new string('c', 32)));
                File.SetLastWriteTimeUtc(stub, day.AddSeconds(-1));
                Reject("interop.mixed-cache", () =>
                    RuntimeProbe.ValidateInteropFiles(root, assembly, metadata, cache, stamp, () => checksum));
                File.SetLastWriteTimeUtc(stub, day.AddSeconds(10));
                File.SetLastWriteTimeUtc(metadata, day.AddSeconds(12));
                Reject("interop.stale-cache", () =>
                    RuntimeProbe.ValidateInteropFiles(root, assembly, metadata, cache, stamp, () => checksum));
            }
            using (var updater = new FileStream(manifestFile, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
            {
                try
                {
                    RuntimeProbe.IsFm27Steam(root, _ => ("Football Manager 27", "27.3.0+2700000"));
                    throw new InvalidOperationException("Expected transient manifest sharing failure.");
                }
                catch (IOException) { }
            }

            Check(!RuntimeProbe.IsFm27Steam(root, _ => ("Football Manager 28", "28.1.0+2899999")));
            File.WriteAllText(manifestFile, manifest + " \"appid\" \"4530370\"");
            Check(!RuntimeProbe.IsFm27Steam(root, _ => ("Football Manager 27", "27.3.0+2700000")));
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    private static void RejectMissingOrRetypedLoaderMember()
    {
        string temp = Directory.CreateTempSubdirectory("kitshot-loader-").FullName;
        try
        {
            string root = Directory.CreateDirectory(Path.Combine(temp, "fm")).FullName;
            string app = Directory.CreateDirectory(Path.Combine(temp, "app")).FullName;
            string key = ProbeEvidence.InstallationKey(root);
            string path = Path.Combine(app, "Kitshot", "manager-portrait", key + ".json");
            var identity = new ProbeIdentity(key, new string('a', 64), new string('b', 64), new string('c', 64),
                "6.0.0-be.794+fixture", new string('d', 64), new string('e', 64), 123);

            int combination = 0;
            foreach (string fault in new[] { "manager", "GameAssemblyPath", "IL2CPPInteropAssemblyPath", "HashPath",
                "path-type", "path-null", "path-no-getter", "GlobalMetadataPath", "metadata-null", "Value",
                "value-type", "value-null", "value-throws", "ComputeHash", "hash-type", "hash-parameter",
                "hash-generic" })
            {
                Assembly loader = LoaderFixture(root, new string('a', 32), fault);
                void Validate() => RuntimeProbe.ValidateInterop(root, Path.Combine(root, "BepInEx"),
                    Path.Combine(root, "fm_Data"), "fm", loader);

                Reject("hook.interop", Validate);
                using (var probe = ProbeEvidence.Open(app, root, identity))
                {
                    bool restored = false;
                    var session = new ProbeSession(probe, () => restored = true, (_, _) => { });
                    Check(!session.Start(_ => Validate()));
                    Check(session.Disabled && restored && probe.IsBlocked);
                    var written = System.Text.Json.JsonSerializer.Deserialize<ProbeResult>(File.ReadAllText(path));
                    Check(written.Matches(identity) && written.state == "incompatible" && written.stage == "hook.interop");
                }
                using (var restarted = ProbeEvidence.Open(app, root, identity))
                    Check(!restarted.Prepare() && restarted.IsBlocked);

                // Changing the loader digest permits a new probe after each failed combination.
                identity = identity with { loader_sha256 = (++combination).ToString("x64") };
                using var changed = ProbeEvidence.Open(app, root, identity);
                Check(changed.Prepare() && !changed.IsBlocked);
            }
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    private static Assembly LoaderFixture(string root, string checksum, string fault)
    {
        var loader = AssemblyBuilder.DefineDynamicAssembly(new AssemblyName("LoaderFixture"), AssemblyBuilderAccess.Run);
        var module = loader.DefineDynamicModule("LoaderFixture");
        if (fault == "manager")
            return loader;

        var type = module.DefineType("BepInEx.Unity.IL2CPP.Il2CppInteropManager");
        const MethodAttributes access = MethodAttributes.Private | MethodAttributes.Static;
        void PathProperty(string name, string value)
        {
            if (fault == name)
                return;
            Type result = fault == "path-type" ? typeof(int) : typeof(string);
            var property = type.DefineProperty(name, PropertyAttributes.None, result, Type.EmptyTypes);
            if (fault == "path-no-getter")
            {
                var setter = type.DefineMethod("set_" + name, access | MethodAttributes.SpecialName,
                    typeof(void), new[] { result });
                setter.GetILGenerator().Emit(OpCodes.Ret);
                property.SetSetMethod(setter);
                return;
            }
            var getter = type.DefineMethod("get_" + name, access | MethodAttributes.SpecialName, result, Type.EmptyTypes);
            var body = getter.GetILGenerator();
            if (result == typeof(int))
                body.Emit(OpCodes.Ldc_I4_0);
            else if (fault == "path-null")
                body.Emit(OpCodes.Ldnull);
            else
                body.Emit(OpCodes.Ldstr, value);
            body.Emit(OpCodes.Ret);
            property.SetGetMethod(getter);
        }

        string cache = Path.Combine(root, "BepInEx", "interop");
        PathProperty("GameAssemblyPath", Path.Combine(root, "GameAssembly.dll"));
        PathProperty("IL2CPPInteropAssemblyPath", cache);
        PathProperty("HashPath", Path.Combine(cache, "assembly-hash.txt"));

        object setting = fault switch
        {
            "Value" => new object(),
            "value-type" => new Lazy<int>(() => 0),
            "value-null" => new Lazy<string>(() => null),
            "value-throws" => new Lazy<string>(() => throw new InvalidOperationException("Altered loader getter.")),
            _ => new Lazy<string>(() => "{GameDataPath}/il2cpp_data/Metadata/global-metadata.dat"),
        };
        if (fault != "GlobalMetadataPath")
            type.DefineField("GlobalMetadataPath", setting.GetType(), FieldAttributes.Private | FieldAttributes.Static);

        if (fault != "ComputeHash")
        {
            Type result = fault == "hash-type" ? typeof(int) : typeof(string);
            var method = type.DefineMethod("ComputeHash", access, result,
                fault == "hash-parameter" ? new[] { typeof(int) } : Type.EmptyTypes);
            if (fault == "hash-generic")
                method.DefineGenericParameters("T");
            var body = method.GetILGenerator();
            if (result == typeof(int))
                body.Emit(OpCodes.Ldc_I4_0);
            else if (fault == "hash-null")
                body.Emit(OpCodes.Ldnull);
            else
                body.Emit(OpCodes.Ldstr, checksum);
            body.Emit(OpCodes.Ret);
        }

        Type manager = type.CreateType();
        manager.GetField("GlobalMetadataPath", BindingFlags.Static | BindingFlags.NonPublic)
            ?.SetValue(null, fault == "metadata-null" ? null : setting);
        return loader;
    }

    private static void RejectMissingOrRetypedMember()
    {
        void CheckWidget(Type type) =>
            Fm27.ValidateWidgetSurface(type, typeof(object), typeof(object), typeof(object), typeof(object),
                typeof(object), typeof(object));

        CheckWidget(typeof(WidgetSurface));
        foreach (Type type in new[] { typeof(RetypedWidget), typeof(ReadOnlyWidget), typeof(MissingWidget) })
        {
            try
            {
                CheckWidget(type);
                throw new InvalidOperationException("An incompatible widget surface passed preflight.");
            }
            catch (MissingMemberException) { }
        }
    }

    private static void RejectStaleOrAmbiguousNativeHook()
    {
        void Apply(int[] native, int wrapper)
        {
            int index = 0;
            RuntimeContract.RequireNativeHook(() => index < native.Length ? (IntPtr)native[index++] : IntPtr.Zero,
                method => method == (IntPtr)12 || method == (IntPtr)20, () => (IntPtr)wrapper);
        }
        Apply(new[] { 7, 12, 14 }, wrapper: 12);
        Reject("interop.native-hook", () => Apply(new[] { 7, 14 }, wrapper: 12));
        Reject("interop.native-hook", () => Apply(new[] { 7, 12, 14 }, wrapper: 20));
        Reject("interop.ambiguous-native-hook", () => Apply(new[] { 7, 12, 14, 20 }, wrapper: 12));
    }

    private static void RejectOtherInteropAssemblyOrigins()
    {
        Assembly target = typeof(string).Assembly;
        var name = target.GetName();
        Assembly duplicate = AssemblyBuilder.DefineDynamicAssembly(new AssemblyName(name.Name), AssemblyBuilderAccess.Run);
        RuntimeProbe.VerifyAssemblyOrigin(name.Name, target.Location, target, new[] { target });
        Reject("interop.assembly-origin", () => RuntimeProbe.VerifyAssemblyOrigin(name.Name,
            Path.Combine(Path.GetTempPath(), name.Name + ".dll"), target, new[] { target }));
        Reject("interop.mixed-assemblies", () =>
            RuntimeProbe.VerifyAssemblyOrigin(name.Name, target.Location, target, new[] { target, duplicate }));
    }

    private static void Reject(string stage, Action run)
    {
        try
        {
            run();
        }
        catch (ProbeFault error)
        {
            Check(error.Stage == stage);
            return;
        }
        throw new InvalidOperationException("Expected probe fault " + stage);
    }

    private class MissingWidget
    {
        public string name => "PersonImage";
        public object m_bindingHandler => null;
        public object panel => null;
        public object parent => null;
        public object m_imageLoadingHandle { get; set; }
        public object schedule => null;
        public WidgetBinder m_binder => new();
    }

    private sealed class WidgetSurface : MissingWidget
    {
        public object image { get; set; }
    }

    private sealed class RetypedWidget : MissingWidget
    {
        public string image { get; set; }
    }

    private sealed class ReadOnlyWidget : MissingWidget
    {
        public object image => null;
    }

    private sealed class WidgetBinder
    {
        public bool IsReady => true;
    }

    private static void ResolveHiddenSwitchMethod()
    {
        Type type = typeof(DerivedSwitch);
        int inheritedMatches = 0;
        foreach (MethodInfo method in type.GetMethods())
        {
            if (method.Name == "IsVisible" && method.GetParameters().Length == 1)
                inheritedMatches++;
        }
        Check(inheritedMatches == 2);

        MethodInfo resolved = RuntimeContract.SelectNativeMethod(type, "IsVisible",
            method => method.GetParameters()[0].ParameterType == typeof(int), 1);
        Check(resolved.DeclaringType == type);
        Check((bool)resolved.Invoke(new DerivedSwitch(), new object[] { 0 }));
    }

    private static void ResolvePropertyAndTypedIndexer()
    {
        Type type = typeof(DerivedSwitch);
        PropertyInfo derived = RuntimeContract.SelectNativeProperty(type, "Value", false);
        Check(derived.DeclaringType == type && derived.PropertyType == typeof(int));
        PropertyInfo intIndexer = RuntimeContract.SelectNativeProperty(type, "Item", false, typeof(int));
        Check(intIndexer.DeclaringType == typeof(BaseSwitch));
        PropertyInfo stringIndexer = RuntimeContract.SelectNativeProperty(type, "Item", false, typeof(string));
        Check(stringIndexer.DeclaringType == type);
        Check(RuntimeContract.SelectNativeProperty(type, "Item", false, typeof(long)) == null);
        Check(RuntimeContract.SelectNativeProperty(type, "Value", true) == null);
    }

    private static void RejectSameTypeAmbiguity()
    {
        var module = AssemblyBuilder.DefineDynamicAssembly(new AssemblyName("NativeReflectionFixture"),
            AssemblyBuilderAccess.Run).DefineDynamicModule("NativeReflectionFixture");
        var type = module.DefineType("DoubleNativeMethod");
        foreach (var returnType in new[] { typeof(int), typeof(long) })
        {
            var body = type.DefineMethod("Lookup", MethodAttributes.Public | MethodAttributes.Static,
                returnType, Type.EmptyTypes).GetILGenerator();
            body.Emit(OpCodes.Ldc_I4_0);
            if (returnType == typeof(long))
                body.Emit(OpCodes.Conv_I8);
            body.Emit(OpCodes.Ret);
        }

        bool threw = false;
        try
        {
            RuntimeContract.SelectNativeMethod(type.CreateType(), "Lookup", _ => true, 0);
        }
        catch (AmbiguousMatchException)
        {
            threw = true;
        }
        Check(threw);
    }

    private static void RateLimitPerOutcome()
    {
        var throttle = new OutcomeThrottle();
        Check(throttle.ShouldLog("hook.entered", 17));
        Check(throttle.ShouldLog("binding.context-missing", 18));
        Check(!throttle.ShouldLog("hook.entered", 19));
        Check(!throttle.ShouldLog("hook.entered", 60_016));
        Check(throttle.ShouldLog("hook.entered", 60_017));
        Check(!throttle.ShouldLog("binding.context-missing", 60_017));
        Check(throttle.ShouldLog("binding.context-missing", 60_018));
    }

    private static void NormalizeLocalResourcePaths()
    {
        string canonical = Path.Combine(Path.GetTempPath(), "Kitshot QA", "marked # portrait.png");
        string fileUri = new Uri(canonical).AbsoluteUri;
        Check(RuntimeContract.TryLocalPath(canonical, out string direct, out _) && direct == canonical);
        Check(RuntimeContract.TryLocalPath(fileUri, out string escaped, out _) && escaped == canonical);
        string localhostUri = "file://localhost/" + new Uri(fileUri).AbsolutePath.TrimStart('/');
        Check(RuntimeContract.TryLocalPath(localhostUri, out string loopback, out _) && loopback == canonical);
        Check(!RuntimeContract.TryLocalPath("packs/relative.png", out _, out string relative)
            && relative == "local-path-not-absolute");
        Check(!RuntimeContract.TryLocalPath("https://example.invalid/portrait.png", out _, out string nonFile)
            && nonFile == "location-non-file-scheme");
        Check(!RuntimeContract.TryLocalPath("file://example.invalid/pack/portrait.png", out _, out string remote)
            && remote == "file-uri-remote-host");
    }

    private static void Check(bool success)
    {
        if (!success)
            throw new InvalidOperationException("Native reflection or diagnostics throttle fixture failed.");
    }

    private class BaseSwitch
    {
        public string Value => "base";
        public string this[int index] => "base";
        public bool IsVisible(int index) => false;
    }

    private sealed class DerivedSwitch : BaseSwitch
    {
        public new int Value => 1;
        public string this[string name] => "derived";
        public new bool IsVisible(int index) => true;
    }
}
