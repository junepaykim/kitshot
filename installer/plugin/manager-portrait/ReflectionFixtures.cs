using System;
using System.IO;
using System.Reflection;
using System.Reflection.Emit;

namespace Kitshot.ManagerPortrait;

internal static class ReflectionFixtures
{
    public static void Run()
    {
        ResolveHiddenSwitchMethod();
        ResolvePropertyAndTypedIndexer();
        RejectSameTypeAmbiguity();
        RateLimitPerOutcome();
        NormalizeLocalResourcePaths();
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
