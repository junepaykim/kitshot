using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;

namespace Kitshot.ManagerPortrait;

internal static class RuntimeContract
{
    public const string LoaderIdentity = "6.0.0-be.793+dbc82f05b8ea34833de5b6a723eb60dd8398e0b1";

    public static bool Matches(bool isWindowsX64, string loaderIdentity, string gameAssemblyHash,
        string fmExeHash, string metadataHash)
        => isWindowsX64 && loaderIdentity == LoaderIdentity
            && (gameAssemblyHash, fmExeHash, metadataHash) is
                // Steam 27154886 (27.2.0.2531741)
                ("451A2B1DE7ECECEE94DB9031C1F607541C967D0876033F8BCAC907071C37A7CB",
                 "0F9E23144B3F79D28641A21090781C80960F9921E078ECC466850778A00C4547",
                 "169A6769949FE20CCFD0DC82C22A665A5B9BD7F2BCE74B0B3801475992AF4068")
                // Steam 27314995 (27.2.1+2536568)
                or ("D37ABAE9AC7AFB94024D56F8268D754CA5BE002DA306DC368C976D3C53109F02",
                    "D843C9ECF27056198A91BEBC6037CC63E7EFF6D0B3CCA77DFF23C81C93F2014F",
                    "E3AF42F015C7E189078E5F9918ABB00138D1B6A411150F945B721F0ADD30A78E");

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

    public static bool RunOrUseVanilla(Func<bool> run, Action<Exception> handleError)
    {
        try
        {
            return run();
        }
        catch (Exception error)
        {
            try
            {
                handleError(error);
            }
            catch (Exception)
            {
                // The original must run even when diagnostics or cleanup fail.
            }
            return true;
        }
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
            if (target != null)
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
