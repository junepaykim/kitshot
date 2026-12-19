using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;

namespace Kitshot.ManagerPortrait;

internal static class RuntimeContract
{
    public const string LoaderIdentity = "6.0.0-be.793+dbc82f05b8ea34833de5b6a723eb60dd8398e0b1";

    public static bool TryLocalPath(string location, out string path, out string rejection)
    {
        path = null;
        rejection = "local-path-not-absolute";
        if (string.IsNullOrWhiteSpace(location))
            return false;

        if (!Path.IsPathFullyQualified(location))
        {
            if (!Uri.TryCreate(location, UriKind.Absolute, out Uri uri))
                return false;
            if (!uri.IsFile)
            {
                rejection = "location-non-file-scheme";
                return false;
            }
            if (uri.Host.Length != 0)
            {
                if (!string.Equals(uri.Host, "localhost", StringComparison.OrdinalIgnoreCase))
                {
                    rejection = "file-uri-remote-host";
                    return false;
                }
                // Treat the standard localhost spelling as an empty authority, avoiding a UNC path.
                uri = new Uri("file:///" + uri.AbsolutePath.TrimStart('/'));
            }
            location = uri.LocalPath;
            if (!Path.IsPathFullyQualified(location))
                return false;
        }

        try
        {
            path = Path.GetFullPath(location);
            rejection = null;
            return true;
        }
        catch (Exception error) when (error is ArgumentException or NotSupportedException or PathTooLongException)
        {
            rejection = "local-path-invalid";
            return false;
        }
    }

    internal static bool CheckAssignment(bool widgetHoldsPortrait, bool sameBinding)
    {
        if (sameBinding)
        {
            if (!widgetHoldsPortrait)
                throw new ProbeFault("assign.widget-rejected");
            return true;
        }

        // An ordinary rebind can displace the local image during the setter.
        // It is unsafe only if the old portrait still sits on the new binding.
        if (widgetHoldsPortrait)
            throw new ProbeFault("assign.binding-changed");
        return false;
    }


    public static MethodInfo SelectNativeMethod(Type type, string name, Func<MethodInfo, bool> matches,
        int parameterCount)
    {
        for (Type declaring = type; declaring != null; declaring = declaring.BaseType)
        {
            MethodInfo result = null;
            foreach (MethodInfo method in declaring.GetMethods(BindingFlags.DeclaredOnly | BindingFlags.Public
                | BindingFlags.Instance | BindingFlags.Static))
            {
                if (method.Name != name || method.GetParameters().Length != parameterCount || !matches(method))
                    continue;
                if (result != null)
                    throw new AmbiguousMatchException(declaring.FullName + "." + name);
                result = method;
            }
            if (result != null)
                return result;
        }
        throw new MissingMethodException(type.FullName, name);
    }

    public static PropertyInfo SelectNativeProperty(Type type, string name, bool isStatic, params Type[] indices)
    {
        BindingFlags member = isStatic ? BindingFlags.Static : BindingFlags.Instance;
        for (Type declaring = type; declaring != null; declaring = declaring.BaseType)
        {
            PropertyInfo result = null;
            foreach (PropertyInfo property in declaring.GetProperties(BindingFlags.DeclaredOnly | BindingFlags.Public | member))
            {
                if (property.Name != name || !HasParameters(property.GetIndexParameters(), indices))
                    continue;
                if (result != null)
                    throw new AmbiguousMatchException(declaring.FullName + "." + name);
                result = property;
            }
            if (result != null)
                return result;
        }
        return null;
    }

    private static bool HasParameters(ParameterInfo[] parameters, Type[] types)
    {
        if (parameters.Length != types.Length)
            return false;
        for (int i = 0; i < types.Length; i++)
        {
            if (parameters[i].ParameterType != types[i])
                return false;
        }
        return true;
    }

    public static void RequireSignature(MethodInfo method, Type returnType, bool isStatic)
    {
        if (method.ReturnType != returnType || method.IsStatic != isStatic
            || (method.CallingConvention & CallingConventions.VarArgs) != 0)
            throw new MissingMethodException(method.DeclaringType.FullName, method.Name);
    }


    internal static void RequireNativeHook(Func<IntPtr> next, Func<IntPtr, bool> matches, Func<IntPtr> generated)
    {
        IntPtr hook = IntPtr.Zero;
        for (IntPtr pointer = next(); pointer != IntPtr.Zero; pointer = next())
        {
            if (!matches(pointer))
                continue;
            if (hook != IntPtr.Zero)
                throw new ProbeFault("interop.ambiguous-native-hook");
            hook = pointer;
        }

        // A stale wrapper can expose the expected managed signature while
        // resolving an old token to a completely different native method.
        if (hook == IntPtr.Zero || generated() != hook)
            throw new ProbeFault("interop.native-hook");
    }


    public static MethodInfo SelectHook(Type generator, Type image, Type settings)
    {
        MethodInfo target = null;
        foreach (MethodInfo method in generator.GetMethods(BindingFlags.DeclaredOnly | BindingFlags.Static
            | BindingFlags.Public))
        {
            if (method.Name != "SetManagerCloseupImage" || method.ReturnType != typeof(void)
                || method.IsGenericMethod)
                continue;

            ParameterInfo[] parameters = method.GetParameters();
            if (parameters.Length != 3 || parameters[0].ParameterType != image
                || parameters[1].ParameterType != settings || parameters[2].ParameterType != typeof(int))
                continue;
            if (target != null || (method.CallingConvention & CallingConventions.VarArgs) != 0)
                return null;
            target = method;
        }
        return target;
    }
}

internal sealed class OutcomeThrottle
{
    private const long IntervalMilliseconds = 60_000;
    private readonly Dictionary<string, long> last = new();

    public bool ShouldLog(string outcome, long now)
    {
        lock (last)
        {
            if (last.TryGetValue(outcome, out long seen) && now - seen < IntervalMilliseconds)
                return false;
            last[outcome] = now;
            return true;
        }
    }
}
