using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;

namespace Kitshot.ManagerPortrait;

internal sealed class Fm27
{
    // The stock PersonPicture switch lists manager-portrait as logical child zero.
    private const int ManagerBranchIndex = 0;
    private const string ManagerGraph = "67e0cb60-c440-4723-9d04-f2415edd62a6";
    private const string Bindable = "SI.Bindable";
    private const string Core = "SI.Core";
    private const string Interop = "Il2CppInterop.Runtime";
    private const string Elements = "UnityEngine.UIElementsModule";
    private const string Scripting = "SI.VisualScripting";

    private readonly Type imageType;
    private readonly Type dynamicReference;
    private readonly Type managerNode;
    private readonly Type resourceType;
    private readonly Type delegateType;
    private readonly Type weakReferenceType;
    private readonly Type textureType;
    private readonly Type unityObject;
    private readonly Type application;
    private readonly Type renderAction;
    private readonly Type switchType;
    private readonly Type detachType;
    private readonly Type trickleDownType;

    private readonly Func<string, Assembly> assemblyFor;
    private readonly Type il2CppObject;
    private readonly NativeHook nativeHook;
    private readonly Type generatorType;
    private readonly Type bindingHandlerType;
    private readonly MethodInfo tryCast;
    private readonly MethodInfo convertDelegate;
    private readonly MethodInfo toNativeString;
    private readonly MethodInfo getResources;
    private readonly PropertyInfo resourcesInitialised;
    private readonly PropertyInfo resourcesShuttingDown;
    private readonly MethodInfo branchIsVisible;
    private readonly MethodInfo tryLocate;
    private readonly MethodInfo load;
    private readonly MethodInfo setTexture;
    private readonly MethodInfo convertPersonKey;
    private readonly MethodInfo registerDetach;
    private readonly MethodInfo unregisterDetach;
    private readonly MethodInfo execute;
    private readonly MethodInfo toIl2CppType;
    private object textureIl2CppType;
    private object resourceIl2CppType;
    private readonly object personTable;
    private object resources;
    private readonly Action<string, int> trace;

    public Fm27(Func<string, Assembly> assemblyFor, Action<string, int> trace)
    {
        this.trace = trace;
        this.assemblyFor = assemblyFor;
        imageType = TypeIn(Bindable, "SI.Bindable.SIImage");
        dynamicReference = TypeIn(Bindable, "SI.Bindable.DynamicReference");
        managerNode = TypeIn("FM.UI", "FM.UI.ManagerCloseupShotGenerator_SetManagerCloseupImage");
        resourceType = TypeIn(Core, "SI.Core.ResourcesSubsystem");
        delegateType = TypeIn("Il2Cppmscorlib", "Il2CppSystem.Action");
        weakReferenceType = TypeIn("Il2Cppmscorlib", "Il2CppSystem.WeakReference");
        textureType = TypeIn("UnityEngine.CoreModule", "UnityEngine.Texture2D");
        unityObject = TypeIn("UnityEngine.CoreModule", "UnityEngine.Object");
        application = TypeIn("UnityEngine.CoreModule", "UnityEngine.Application");
        renderAction = TypeIn("UnityEngine.CoreModule", "UnityEngine.Events.UnityAction");
        switchType = TypeIn(Bindable, "SI.Bindable.BindableSwitchElement");
        detachType = TypeIn(Elements, "UnityEngine.UIElements.DetachFromPanelEvent");
        trickleDownType = TypeIn(Elements, "UnityEngine.UIElements.TrickleDown");
        generatorType = TypeIn("FM.UI", "FM.UI.ManagerCloseupShotGenerator");
        Hook = RuntimeContract.SelectHook(generatorType, imageType, dynamicReference);
        if (Hook == null)
            throw new MissingMethodException("FM manager closeup overload");

        il2CppObject = TypeIn("Il2Cppmscorlib", "Il2CppSystem.Object");
        Type objectBase = TypeIn(Interop, "Il2CppInterop.Runtime.InteropTypes.Il2CppObjectBase");
        Type il2CppType = TypeIn("Il2Cppmscorlib", "Il2CppSystem.Type");
        Type location = TypeIn("Unity.ResourceManager", "UnityEngine.ResourceManagement.ResourceLocations.IResourceLocation");

        tryCast = Method(objectBase, "TryCast", binding => binding.IsGenericMethodDefinition,
            parameterCount: 0);
        convertDelegate = Method(TypeIn(Interop, "Il2CppInterop.Runtime.DelegateSupport"),
            "ConvertDelegate", typeof(Delegate));
        toNativeString = Method(TypeIn(Interop, "Il2CppInterop.Runtime.IL2CPP"),
            "ManagedStringToIl2Cpp", typeof(string));

        bindingHandlerType = TypeIn(Bindable, "SI.Bindable.BindingHandler`1").MakeGenericType(imageType);
        Type sortMode = TypeIn("UnityEngine.CoreModule", "UnityEngine.FindObjectsSortMode");
        getResources = Method(unityObject, "FindObjectsByType", il2CppType, sortMode);
        resourcesInitialised = Property(resourceType, "IsInitialised", isStatic: true);
        resourcesShuttingDown = Property(resourceType, "IsShuttingDown", isStatic: true);
        branchIsVisible = Method(switchType, "IsVisible", typeof(int));
        toIl2CppType = Method(TypeIn(Interop, "Il2CppInterop.Runtime.Il2CppType"),
            "From", typeof(Type));

        tryLocate = Method(resourceType, "TryLocate", il2CppObject, il2CppType,
            location.MakeByRefType(), il2CppObject);
        load = Method(resourceType, "LoadAssetAsync", binding => binding.IsStatic
            && binding.IsGenericMethodDefinition && binding.GetGenericArguments().Length == 1
            && binding.GetParameters()[0].ParameterType == il2CppObject, 3).MakeGenericMethod(textureType);
        setTexture = Method(imageType, "SetImage", textureType);

        Type personTableType = TypeIn("FM.UI", "FM.UI.DatabaseTableType");
        personTable = Enum.Parse(personTableType, "Person");
        convertPersonKey = Method(TypeIn("FM.UI", "FM.UI.DatabaseObjectImageHelpers"),
            "ConvertObjectIDToAddressableID", typeof(int), personTableType);

        Type handler = TypeIn(Elements, "UnityEngine.UIElements.CallbackEventHandler");
        registerDetach = Callback(handler, "RegisterCallback");
        unregisterDetach = Callback(handler, "UnregisterCallback");
        execute = Method(TypeIn(Elements, "UnityEngine.UIElements.IVisualElementScheduler"),
            "Execute", delegateType);
        ValidateMembers(objectBase, location, il2CppType);
        nativeHook = new NativeHook(Hook, TypeIn(Interop, "Il2CppInterop.Runtime.IL2CPP"),
            TypeIn("Il2CppInterop.Common", "Il2CppInterop.Common.Il2CppInteropUtils"));
    }

    private void ValidateMembers(Type objectBase, Type location, Type il2CppType)
    {
        CheckRead(objectBase, "Pointer", typeof(IntPtr));
        CheckMethod(tryCast, tryCast.GetGenericArguments()[0], isStatic: false);
        CheckMethod(convertDelegate, convertDelegate.GetGenericArguments()[0], isStatic: true);
        CheckMethod(toNativeString, typeof(IntPtr), isStatic: true);
        CheckMethod(toIl2CppType, il2CppType, isStatic: true);
        CheckMethod(tryLocate, typeof(bool), isStatic: false);
        CheckMethod(branchIsVisible, typeof(bool), isStatic: false);
        CheckMethod(setTexture, typeof(void), isStatic: false);
        CheckMethod(convertPersonKey, typeof(string), isStatic: true);
        CheckMethod(registerDetach, typeof(void), isStatic: false);
        CheckMethod(unregisterDetach, typeof(void), isStatic: false);
        CheckMethod(Method(unityObject, "op_Implicit", unityObject), typeof(bool), isStatic: true);
        CheckMethod(Method(application, "add_onBeforeRender", renderAction), typeof(void), isStatic: true);
        CheckMethod(Method(application, "remove_onBeforeRender", renderAction), typeof(void), isStatic: true);

        Type visualElement = TypeIn(Elements, "UnityEngine.UIElements.VisualElement");
        Type panel = TypeIn(Elements, "UnityEngine.UIElements.IPanel");
        Type texture = TypeIn("UnityEngine.CoreModule", "UnityEngine.Texture");
        Type scheduled = TypeIn(Elements, "UnityEngine.UIElements.IVisualElementScheduledItem");
        Type handle = TypeIn(Core, "SI.Core.ResourceHandle`1").MakeGenericType(textureType);
        Type loadComplete = TypeIn(Core, "SI.Core.ResourcesSubsystem+LoadComplete`1").MakeGenericType(textureType);
        CheckMethod(load, handle, isStatic: true);
        Type detachCallback = TypeIn(Elements, "UnityEngine.UIElements.EventCallback`1").MakeGenericType(detachType);
        if (load.GetParameters()[1].ParameterType != loadComplete
            || load.GetParameters()[2].ParameterType != il2CppObject
            || registerDetach.GetParameters()[0].ParameterType != detachCallback
            || unregisterDetach.GetParameters()[0].ParameterType != detachCallback)
            throw new ProbeFault("interop.signature");

        ValidateWidgetSurface(imageType, TypeIn(Bindable, "SI.Bindable.IBindingHandler"), panel, visualElement,
            texture, handle, execute.DeclaringType);

        CheckMethod(execute, scheduled, isStatic: false);
        CheckMethod(Method(scheduled, "Every", typeof(long)), scheduled, isStatic: false);
        CheckMethod(Method(scheduled, "Pause"), typeof(void), isStatic: false);

        CheckRead(bindingHandlerType, "IsBound", typeof(bool));
        Type state = MemberType(MemberType(bindingHandlerType, "m_state"), "VisualFunction");
        Type context = MemberType(state, "Context");
        Type graphHandle = MemberType(state, "m_handle");
        CheckRead(graphHandle, "IsValid", typeof(bool));
        Type graph = MemberType(graphHandle, "Result");
        CheckRead(graph, "Name", typeof(string));
        CheckRead(graph, "Id", TypeIn("Il2Cppmscorlib", "Il2CppSystem.Guid"));
        CheckItems(MemberType(graph, "Nodes"), managerNode.BaseType);
        foreach (var (property, result) in new[] {
            ("m_dataInImage", imageType), ("m_dataInCharacterSettings", dynamicReference), ("m_dataInUniqueId", typeof(int))
        })
        {
            CheckMethod(Method(MemberType(managerNode, property), "Get", m => !m.IsGenericMethod
                && m.GetParameters()[0].ParameterType == context, 1), result, isStatic: false);
        }

        CheckRead(generatorType, "Instance", generatorType, isStatic: true);
        Type request = MemberType(generatorType, "m_currentRequest");
        CheckRead(request, "IsDefault", typeof(bool));
        CheckRead(MemberType(request, "OnTextureAvailable"), "Target", il2CppObject);
        Type queue = MemberType(generatorType, "m_closeupRequests");
        MethodInfo toArray = Method(queue, "ToArray");
        CheckMethod(toArray, toArray.ReturnType, isStatic: false);
        CheckItems(toArray.ReturnType, request);
        CheckFind(MemberType(generatorType, "m_closeupCache"), typeof(int), textureType);
        CheckRead(weakReferenceType, "Target", il2CppObject);
        foreach (var (type, parameter) in new[] { (weakReferenceType, il2CppObject), (il2CppObject, typeof(IntPtr)) })
        {
            if (type.GetConstructor(new[] { parameter }) == null)
                throw new MissingMethodException(type.FullName, ".ctor");
        }

        CheckRead(resourceType, "IsInitialised", typeof(bool), isStatic: true);
        CheckRead(resourceType, "IsShuttingDown", typeof(bool), isStatic: true);
        CheckRead(resourceType, "s_localAssetProviderId", typeof(string), isStatic: true);
        CheckMethod(getResources, getResources.ReturnType, isStatic: true);
        CheckItems(getResources.ReturnType, unityObject);
        Type localPaths = MemberType(resourceType, "m_localPaths");
        Type registration = localPaths.GetGenericArguments()[0];
        CheckItems(localPaths, registration);
        CheckRead(registration, "IsScanning", typeof(bool));
        CheckRead(registration, "ScanGeneration", typeof(int));
        if (!objectBase.IsAssignableFrom(MemberType(registration, "Index")))
            throw new ProbeFault("interop.signature");
        Type map = MemberType(resourceType, "m_resourceMap");
        Type locations = map.GetGenericArguments()[1];
        CheckFind(map, il2CppObject, locations);
        CheckRead(locations, "_version", typeof(int));
        CheckRead(location, "ProviderId", typeof(string));
        CheckRead(location, "InternalId", typeof(string));
        CheckRead(handle, "IsValid", typeof(bool));
        CheckRead(handle, "IsCompleted", typeof(bool));
        CheckRead(handle, "IsLocalFile", typeof(bool));
        CheckRead(handle, "Result", textureType);
        Type status = MemberType(handle, "Status");
        if (!status.IsEnum || !Enum.IsDefined(status, "Succeeded"))
            throw new ProbeFault("interop.signature");
        CheckMethod(Method(handle, "Release"), typeof(void), isStatic: false);
        CheckMethod(Method(handle, "Equals", handle), typeof(bool), isStatic: false);
        CheckRead(textureType, "width", typeof(int));
        CheckRead(textureType, "height", typeof(int));
    }

    internal static void ValidateWidgetSurface(Type imageType, Type bindingHandler, Type panel, Type visualElement,
        Type texture, Type handle, Type scheduler)
    {

        CheckRead(imageType, "name", typeof(string));
        CheckRead(imageType, "m_bindingHandler", bindingHandler);
        CheckRead(imageType, "panel", panel);
        CheckRead(imageType, "parent", visualElement);
        CheckRead(imageType, "image", texture, writable: true);
        CheckRead(imageType, "m_imageLoadingHandle", handle, writable: true);
        CheckRead(imageType, "schedule", scheduler);
        CheckRead(MemberType(imageType, "m_binder"), "IsReady", typeof(bool));
    }

    private static Type MemberType(Type type, string name)
    {
        PropertyInfo property = Property(type, name);
        if (property.GetMethod?.IsPublic != true)
            throw new MissingMethodException(type.FullName, "get_" + name);
        return property.PropertyType;
    }

    private static void CheckRead(Type type, string name, Type expected, bool writable = false, bool isStatic = false)
    {
        PropertyInfo property = Property(type, name, isStatic);
        if (property.PropertyType != expected || property.GetMethod?.IsPublic != true
            || (writable && property.SetMethod?.IsPublic != true))
            throw new MissingMemberException(type.FullName, name);
    }

    private static void CheckMethod(MethodInfo method, Type result, bool isStatic) =>
        RuntimeContract.RequireSignature(method, result, isStatic);

    private static void CheckFind(Type map, Type key, Type result) =>
        CheckMethod(Method(map, "TryGetValue", key, result.MakeByRefType()), typeof(bool), isStatic: false);

    private static void CheckItems(Type collection, Type item)
    {
        PropertyInfo count = RuntimeContract.SelectNativeProperty(collection, "Count", false) ?? Property(collection, "Length");
        PropertyInfo indexer = Property(collection, "Item", false, typeof(int));
        if (count.GetMethod?.IsPublic != true || count.PropertyType != typeof(int)
            || indexer.GetMethod?.IsPublic != true || indexer.PropertyType != item)
            throw new ProbeFault("interop.collection-signature");
    }

    public void Initialize()
    {
        nativeHook.Validate();
        textureIl2CppType = toIl2CppType.Invoke(null, new object[] { textureType });
        resourceIl2CppType = toIl2CppType.Invoke(null, new object[] { resourceType });
        if (Pointer(textureIl2CppType) == IntPtr.Zero || Pointer(resourceIl2CppType) == IntPtr.Zero)
            throw new ProbeFault("interop.native-type");
    }

    private sealed class NativeHook
    {
        private readonly MethodInfo hook;
        private readonly FieldInfo generatedPointer;
        private readonly MethodInfo getClass;
        private readonly MethodInfo getMethod;
        private readonly MethodInfo methodName;
        private readonly MethodInfo returnType;
        private readonly MethodInfo parameterCount;
        private readonly MethodInfo parameterType;
        private readonly MethodInfo typeName;
        private readonly MethodInfo flags;
        private readonly MethodInfo isGeneric;

        internal NativeHook(MethodInfo hook, Type il2cpp, Type utils)
        {
            this.hook = hook;
            MethodInfo getPointer = Method(utils, "GetIl2CppMethodInfoPointerFieldForGeneratedMethod", typeof(MethodBase));
            CheckMethod(getPointer, typeof(FieldInfo), isStatic: true);
            generatedPointer = (FieldInfo)getPointer.Invoke(null, new object[] { hook });
            if (generatedPointer == null || !generatedPointer.IsStatic || generatedPointer.FieldType != typeof(IntPtr)
                || generatedPointer.DeclaringType != hook.DeclaringType)
                throw new ProbeFault("interop.hook-pointer");

            MethodInfo Find(string name, Type result, params Type[] parameters)
            {
                MethodInfo method = Method(il2cpp, name, parameters);
                CheckMethod(method, result, isStatic: true);
                return method;
            }

            getClass = Find("GetIl2CppClass", typeof(IntPtr), typeof(string), typeof(string), typeof(string));
            getMethod = Find("il2cpp_class_get_methods", typeof(IntPtr), typeof(IntPtr), typeof(IntPtr).MakeByRefType());
            methodName = Find("il2cpp_method_get_name_", typeof(string), typeof(IntPtr));
            returnType = Find("il2cpp_method_get_return_type", typeof(IntPtr), typeof(IntPtr));
            parameterCount = Find("il2cpp_method_get_param_count", typeof(uint), typeof(IntPtr));
            parameterType = Find("il2cpp_method_get_param", typeof(IntPtr), typeof(IntPtr), typeof(uint));
            typeName = Find("il2cpp_type_get_name_", typeof(string), typeof(IntPtr));
            flags = Find("il2cpp_method_get_flags", typeof(uint), typeof(IntPtr), typeof(uint).MakeByRefType());
            isGeneric = Find("il2cpp_method_is_generic", typeof(bool), typeof(IntPtr));
        }

        internal void Validate()
        {
            Type owner = hook.DeclaringType;
            IntPtr nativeClass = (IntPtr)getClass.Invoke(null,
                new object[] { owner.Assembly.GetName().Name + ".dll", owner.Namespace, owner.Name });
            if (nativeClass == IntPtr.Zero)
                throw new ProbeFault("interop.native-hook");

            object[] iterator = { nativeClass, IntPtr.Zero };
            ParameterInfo[] parameters = hook.GetParameters();
            bool Matches(IntPtr pointer)
            {
                object[] method = { pointer };
                if ((string)methodName.Invoke(null, method) != hook.Name
                    || (uint)parameterCount.Invoke(null, method) != parameters.Length
                    || (bool)isGeneric.Invoke(null, method))
                    return false;
                var access = (MethodAttributes)(uint)flags.Invoke(null, new object[] { pointer, 0U });
                if ((access & (MethodAttributes.MemberAccessMask | MethodAttributes.Static))
                        != (MethodAttributes.Public | MethodAttributes.Static)
                    || NativeTypeName(returnType.Invoke(null, method)) != hook.ReturnType.FullName)
                    return false;
                for (uint i = 0; i < parameters.Length; i++)
                {
                    if (NativeTypeName(parameterType.Invoke(null, new object[] { pointer, i }))
                        != parameters[i].ParameterType.FullName)
                        return false;
                }
                return true;
            }

            RuntimeContract.RequireNativeHook(() => (IntPtr)getMethod.Invoke(null, iterator), Matches,
                () => (IntPtr)generatedPointer.GetValue(null));
        }

        private string NativeTypeName(object type) => (IntPtr)type == IntPtr.Zero ? null
            : (string)typeName.Invoke(null, new[] { type });
    }

    public MethodInfo Hook { get; }

    public Target Describe(object image, object settings, int uniqueId)
    {
        Target Skip(string outcome)
        {
            trace(outcome, uniqueId);
            return null;
        }

        if (uniqueId <= 0)
            return Skip("target.invalid-uid");
        if (Pointer(image) == IntPtr.Zero)
            return Skip("target.missing-image");
        if (Pointer(settings) == IntPtr.Zero)
            return Skip("target.missing-human-settings");
        if (Read(image, "name") is not "PersonImage")
            return Skip("target.unrelated-element");

        // Require the shared PersonPicture branch as well as its actual bind graph.
        object parent = Read(image, "parent");
        if (parent == null || Read(parent, "name") is not "manager-portrait")
            return Skip("target.unrelated-branch");
        object selector = Cast(Read(parent, "parent"), switchType);
        object panel = Read(image, "panel");
        object handler = Cast(Read(image, "m_bindingHandler"), bindingHandlerType);
        object generator = ReadStatic(generatorType, "Instance");
        if (selector == null)
            return Skip("target.missing-switch");
        if (panel == null)
            return Skip("target.detached");
        if (handler == null)
            return Skip("target.missing-binding-handler");
        if (!Alive(generator))
            return Skip("target.missing-generator");

        // Require the game's own numeric graphics key to agree with this graph's UID.
        // The graph supplies an Int32 signed value. Unknown/nonpositive keys use vanilla.
        string numericAlias = "person_" + uniqueId.ToString(CultureInfo.InvariantCulture);
        if (!string.Equals(numericAlias, (string)convertPersonKey.Invoke(null,
            new[] { (object)uniqueId, personTable }), StringComparison.Ordinal))
            return Skip("target.numeric-key-mismatch");

        var target = new Target(this, image, settings, uniqueId, panel, selector, handler, generator);
        return IsBoundPortrait(target, entering: true, reportFailure: true) ? target : null;
    }

    private bool ResourcesReady => (bool)resourcesInitialised.GetValue(null)
        && !(bool)resourcesShuttingDown.GetValue(null);

    public Lookup OpenLookup(Action beforeLoad)
    {
        if (!ResourcesReady)
            return null;
        if (!Alive(resources))
        {
            var found = getResources.Invoke(null, new[] {
                resourceIl2CppType,
                Enum.ToObject(getResources.GetParameters()[1].ParameterType, 0)
            });
            resources = Count(found) == 1 ? Cast(Item(found, 0), resourceType) : null;
        }
        return Alive(resources) ? new Lookup(this, resources, beforeLoad) : null;
    }

    private object Locate(object owner, object key, string alias = null)
    {
        object Skip(string outcome)
        {
            ReportAlias(alias, outcome);
            return null;
        }

        if (!ResourcesReady || !Alive(owner))
            return Skip("owner-unavailable");
        object[] args = { key, textureIl2CppType, null, null };
        if (!(bool)tryLocate.Invoke(owner, args) || args[2] == null)
            return Skip("key-unmapped");
        object location = args[2];
        string provider = (string)ReadStatic(resourceType, "s_localAssetProviderId");
        if (string.IsNullOrEmpty(provider) || !Equals(provider, Read(location, "ProviderId")))
            return Skip("nonlocal-provider");
        string locationId = (string)Read(location, "InternalId");
        if (!RuntimeContract.TryLocalPath(locationId, out string path, out string rejection))
            return Skip(rejection);
        if (!File.Exists(path))
            return Skip("local-file-unavailable");
        ReportAlias(alias, "local-selected");
        return location;
    }

    private void ReportAlias(string alias, string outcome)
    {
        if (alias == null)
            return;
        int separator = alias.IndexOf('_');
        if (separator > 0 && int.TryParse(alias.AsSpan(separator + 1), NumberStyles.None,
            CultureInfo.InvariantCulture, out int uid))
            trace("resource." + alias[..separator] + "." + outcome, uid);
    }

    private MappingStamp CaptureMapping(object owner, object key, object preferredKey, out bool scanning)
    {
        scanning = false;
        if (!ResourcesReady || !Alive(owner))
            return null;

        object paths = Read(owner, "m_localPaths");
        var scans = new PathScan[Count(paths)];
        for (int i = 0; i < scans.Length; i++)
        {
            object entry = Item(paths, i);
            if ((bool)Read(entry, "IsScanning"))
            {
                scanning = true;
                return null;
            }
            scans[i] = new PathScan(Pointer(entry), (int)Read(entry, "ScanGeneration"), Pointer(Read(entry, "Index")));
        }

        object map = Read(owner, "m_resourceMap");
        if (map == null)
            return null;
        Type[] genericTypes = map.GetType().GetGenericArguments();
        MethodInfo find = Method(map.GetType(), "TryGetValue", genericTypes[0], genericTypes[1].MakeByRefType());
        object LocationsFor(object alias)
        {
            if (alias == null)
                return null;
            object[] args = { alias, null };
            return (bool)find.Invoke(map, args) ? args[1] : null;
        }

        // TryLocate already proved the winning local provider. FM also has a separate local
        // file index, so an absent raw dictionary entry is a valid snapshot of this key.
        object locations = LocationsFor(key);
        object preferred = LocationsFor(preferredKey);
        return new MappingStamp(Pointer(map), Pointer(locations), ListVersion(locations), scans)
        {
            MapOwner = map, LocationsOwner = locations, PreferredOwner = preferred,
            PreferredLocations = Pointer(preferred), PreferredVersion = ListVersion(preferred)
        };
    }

    private static int ListVersion(object locations) => locations == null ? 0 : (int)Read(locations, "_version");

    internal sealed record PathScan(IntPtr Registration, int Generation, IntPtr Index);

    internal sealed record MappingStamp(IntPtr Map, IntPtr Locations, int Version, PathScan[] Scans)
    {
        // Retain wrappers while this snapshot is current so native address reuse cannot alias it.
        internal object MapOwner { get; init; }
        internal object LocationsOwner { get; init; }
        internal object PreferredOwner { get; init; }
        internal IntPtr PreferredLocations { get; init; }
        internal int PreferredVersion { get; init; }

        public bool Matches(MappingStamp current)
        {
            if (current == null || Map != current.Map || Locations != current.Locations || Version != current.Version
                || PreferredLocations != current.PreferredLocations || PreferredVersion != current.PreferredVersion
                || Scans.Length != current.Scans.Length)
                return false;
            for (int i = 0; i < Scans.Length; i++)
            {
                if (Scans[i] != current.Scans[i])
                    return false;
            }
            return true;
        }
    }

    private bool IsBoundPortrait(Target target, bool entering = false, bool allowDetached = false,
        bool reportFailure = false)
    {
        bool Skip(string reason)
        {
            if (reportFailure)
                trace(reason, target.UniqueId);
            return false;
        }
        if (!Alive(target.Generator) || !Same(target.Generator, ReadStatic(generatorType, "Instance")))
            return Skip("binding.generator-changed");
        if (!allowDetached && !Same(Read(target.Image, "panel"), target.Panel))
            return Skip("binding.panel-changed");

        object parent = Read(target.Image, "parent");
        if (parent == null || Read(parent, "name") is not "manager-portrait")
            return Skip("binding.parent-changed");
        if (!Same(Read(parent, "parent"), target.Selector))
            return Skip("binding.selector-changed");
        if (!Same(Read(target.Image, "m_bindingHandler"), target.Handler))
            return Skip("binding.handler-changed");
        if (!entering && !(bool)Read(target.Handler, "IsBound"))
            return Skip("binding.handler-unbound");
        if (!entering && !(bool)branchIsVisible.Invoke(target.Selector, new object[] { ManagerBranchIndex }))
            return Skip("binding.branch-hidden");

        // Read the same native visual-function sockets that supply the vanilla call.
        // The binding handler owns the context and replaces it when the row rebinds.
        object state = Read(Read(target.Handler, "m_state"), "VisualFunction");
        object handle = state == null ? null : Read(state, "m_handle");
        if (handle == null || !(bool)Read(handle, "IsValid"))
            return Skip("binding.graph-unavailable");
        object graph = Read(handle, "Result");
        if (graph == null)
            return Skip("binding.graph-unavailable");
        if (Read(graph, "Name") is not "BindManagerIconFromSettings"
            || !string.Equals(Read(graph, "Id")?.ToString(), ManagerGraph, StringComparison.OrdinalIgnoreCase))
            return Skip("binding.unrecognized-graph");

        if (!Same(graph, target.Graph))
        {
            object selectedNode = null;
            foreach (object node in Items(Read(graph, "Nodes")))
            {
                object match = Cast(node, managerNode);
                if (match == null)
                    continue;
                if (selectedNode != null)
                    return Skip("binding.ambiguous-node");
                selectedNode = match;
            }
            target.Graph = graph;
            target.Node = selectedNode;
        }
        if (target.Node == null)
            return Skip("binding.node-missing");
        object context = Read(state, "Context");
        if (context == null)
            return Skip("binding.context-missing");

        object currentImage = ReadInput(target.Node, "m_dataInImage", context);
        object currentSettings = ReadInput(target.Node, "m_dataInCharacterSettings", context);
        object currentUid = ReadInput(target.Node, "m_dataInUniqueId", context);
        return (Same(currentImage, target.Image) && Same(currentSettings, target.Settings)
            && currentUid is int id && id == target.UniqueId) || Skip("binding.socket-mismatch");
    }

    private static object ReadInput(object node, string socketName, object context)
    {
        object socket = Read(node, socketName);
        // The closed generic socket declares the typed Get overload above the base Get<T>.
        MethodInfo method = Method(socket.GetType(), "Get",
            m => !m.IsGenericMethod && m.GetParameters()[0].ParameterType == context.GetType(), 1);
        return method.Invoke(socket, new[] { context });
    }

    private bool HasPending(Target target)
    {
        if (TargetsImage(Read(target.Generator, "m_currentRequest"), target.Image))
            return true;
        object queue = Read(target.Generator, "m_closeupRequests");
        object snapshot = Call(queue, "ToArray", Type.EmptyTypes);
        foreach (object request in Items(snapshot))
        {
            if (TargetsImage(request, target.Image))
                return true;
        }
        return false;
    }

    private static bool TargetsImage(object request, object image)
    {
        if (request == null || (bool)Read(request, "IsDefault"))
            return false;
        object callback = Read(request, "OnTextureAvailable");
        return callback != null && Same(Read(callback, "Target"), image);
    }

    private bool HasVanillaImage(Target target)
    {
        object binder = Read(target.Image, "m_binder");
        if (binder == null || !(bool)Read(binder, "IsReady"))
            return false;
        return IsCurrentVanillaImage(target, Read(target.Image, "image"));
    }

    private bool IsCurrentVanillaImage(Target target, object vanilla) => Same(vanilla, CachedVanilla(target));

    private object CachedVanilla(Target target)
    {
        object cache = Read(target.Generator, "m_closeupCache");
        object[] args = { target.UniqueId, null };
        return (bool)Method(cache.GetType(), "TryGetValue", typeof(int), textureType.MakeByRefType())
            .Invoke(cache, args) && Alive(args[1]) ? args[1] : null;
    }

    private MethodInfo Callback(Type handler, string name) =>
        Method(handler, name, m => m.IsGenericMethodDefinition && m.GetGenericArguments().Length == 1
            && m.GetParameters()[1].ParameterType == trickleDownType, 2).MakeGenericMethod(detachType);

    private object NativeDelegate(Delegate callback, Type type) =>
        convertDelegate.MakeGenericMethod(type).Invoke(null, new object[] { callback });

    internal object WatchRetired(Action callback)
    {
        object listener = NativeDelegate(callback, renderAction);
        Method(application, "add_onBeforeRender", renderAction).Invoke(null, new[] { listener });
        return listener;
    }

    internal void StopRetirementWatch(object listener) =>
        Method(application, "remove_onBeforeRender", renderAction).Invoke(null, new[] { listener });

    private void Watch(Target target, Action tick, Action detach)
    {
        object onTick = NativeDelegate(tick, delegateType);
        object scheduler = Read(target.Image, "schedule");
        target.Scheduled = execute.Invoke(scheduler, new[] { onTick });
        try
        {
            Call(target.Scheduled, "Every", new[] { typeof(long) }, 80L);
            var listener = new DetachListener(detach);
            MethodInfo listenerMethod = typeof(DetachListener).GetMethod(nameof(DetachListener.Invoke)).MakeGenericMethod(detachType);
            Delegate detachAction = listenerMethod.CreateDelegate(typeof(Action<>).MakeGenericType(detachType), listener);
            target.Detach = NativeDelegate(detachAction, registerDetach.GetParameters()[0].ParameterType);
            registerDetach.Invoke(target.Image, new[] { target.Detach, Enum.ToObject(trickleDownType, 0) });
        }
        catch
        {
            target.StopWatching();
            throw;
        }
    }

    private sealed class DetachListener
    {
        private readonly Action callback;

        internal DetachListener(Action callback) => this.callback = callback;

        public void Invoke<T>(T _) => callback();
    }

    private object Cast(object value, Type type)
    {
        if (value == null || Pointer(value) == IntPtr.Zero)
            return null;
        if (type.IsInstanceOfType(value))
            return value;

        return tryCast.MakeGenericMethod(type).Invoke(value, null);
    }

    private bool Alive(object value) => Pointer(value) != IntPtr.Zero
        && (bool)Method(unityObject, "op_Implicit", unityObject).Invoke(null, new[] { value });

    internal sealed class Target : IPortraitTarget
    {
        private readonly Fm27 fm;
        private object displayed;
        private object vanillaImage;
        private object image;
        private object weakImage;

        internal Target(Fm27 fm, object image, object settings, int uniqueId, object panel,
            object selector, object handler, object generator)
        {
            this.fm = fm;
            this.image = image;
            Settings = settings;
            UniqueId = uniqueId;
            Panel = panel;
            Selector = selector;
            Handler = handler;
            Generator = generator;
        }

        internal object Image => image ?? fm.Cast(Read(weakImage, "Target"), fm.imageType);
        internal object Settings { get; private set; }
        internal int UniqueId { get; }
        internal object Panel { get; private set; }
        internal object Selector { get; private set; }
        internal object Handler { get; private set; }
        internal object Generator { get; private set; }
        internal object Graph { get; set; }
        internal object Node { get; set; }
        internal object Scheduled { get; set; }
        internal object Detach { get; set; }
        public bool IsCurrent => fm.IsBoundPortrait(this, reportFailure: true);
        public bool HasPendingVanilla => fm.HasPending(this);
        public bool HasVanillaImage => fm.HasVanillaImage(this);
        public bool IsPresenting(object texture) => Same(Read(Image, "image"), texture);

        internal void WeakenRetiredTarget()
        {
            weakImage = Activator.CreateInstance(fm.weakReferenceType, image);
            image = null;
            Settings = null;
            Panel = null;
            Selector = null;
            Handler = null;
            Generator = null;
            Graph = null;
            Node = null;
            vanillaImage = null;
        }

        internal void StartWatching(Action tick, Action detach) => fm.Watch(this, tick, detach);

        internal void SlowWatch() => Call(Scheduled, "Every", new[] { typeof(long) }, 500L);

        internal void StopWatching()
        {
            object timer = Scheduled;
            object eventHandler = Detach;
            Scheduled = null;
            Detach = null;
            try
            {
                if (timer != null)
                    Call(timer, "Pause", Type.EmptyTypes);
            }
            finally
            {
                if (eventHandler != null)
                    fm.unregisterDetach.Invoke(Image, new[] { eventHandler, Enum.ToObject(fm.trickleDownType, 0) });
            }
        }

        public bool TryPresent(object texture, bool completeBinding)
        {
            if (!fm.Alive(texture))
            {
                fm.trace("assign.texture-unavailable", UniqueId);
                return false;
            }
            if (!fm.IsBoundPortrait(this, entering: completeBinding))
                return false;
            object widget = Image;
            object previous = Read(widget, "image");
            // Retain a same-person vanilla fallback before skipping any native work.
            object fallback = completeBinding ? fm.CachedVanilla(this) : previous;
            if (!fm.IsCurrentVanillaImage(this, fallback))
            {
                fm.trace("assign.waiting-for-vanilla-cache", UniqueId);
                return false;
            }
            var imageProperty = Property(widget.GetType(), "image");
            vanillaImage = fallback;
            displayed = texture;
            try
            {
                // The native overload sets the image and calls Binder.SetElementReady.
                // On the cold path vanilla has already completed the binder.
                if (completeBinding)
                    fm.setTexture.Invoke(widget, new[] { texture });
                else
                    imageProperty.SetValue(widget, texture);

                if (!RuntimeContract.CheckAssignment(Same(Read(widget, "image"), texture),
                    fm.IsBoundPortrait(this, entering: completeBinding)))
                    return false;
            }
            catch
            {
                try
                {
                    if (Same(Read(widget, "image"), texture))
                    {
                        // Clear a stale portrait on a rebound widget. Its old UID's
                        // fallback is valid only while the original binding survives.
                        object safeImage = Image != null && fm.IsBoundPortrait(this, entering: true) ? fallback : null;
                        imageProperty.SetValue(widget, safeImage);
                    }
                }
                catch (Exception)
                {
                    // Retirement can retry. Preserve the original binding fault.
                    fm.trace("assign.rollback-failed", UniqueId);
                }
                throw;
            }
            fm.trace(completeBinding ? "assign.warm-success" : "assign.after-vanilla-success", UniqueId);
            return true;
        }

        public void RestoreVanilla(bool restart)
        {
            if (weakImage != null || !Same(Read(Image, "image"), displayed))
                return;
            if (!fm.IsBoundPortrait(this, entering: true, allowDetached: true))
            {
                Property(Image.GetType(), "image").SetValue(Image, null);
                return;
            }

            // Detach can be followed by reattachment without a fresh data bind. Restore
            // the verified vanilla picture even on a detached widget with the same context.
            object cached = fm.IsCurrentVanillaImage(this, vanillaImage) ? vanillaImage : fm.CachedVanilla(this);
            if (cached == null && !restart)
                return;

            Property(Image.GetType(), "image").SetValue(Image, cached);
            if (cached == null && IsCurrent)
                fm.Hook.Invoke(null, new[] { Image, Settings, (object)UniqueId });
        }

        public bool TryAcceptLease(ILocalPortrait portrait) =>
            portrait is LocalPortrait local && local.TryTransferTo(this);
    }

    internal sealed class Lookup : IPortraitLookup
    {
        private readonly Fm27 fm;
        private readonly object resourceOwner;
        private readonly Action beforeLoad;

        internal Lookup(Fm27 fm, object resourceOwner, Action beforeLoad)
        {
            this.fm = fm;
            this.resourceOwner = resourceOwner;
            this.beforeLoad = beforeLoad;
        }

        public ILocalPortrait Open(string key)
        {
            object nativeKey = fm.NativeKey(key);
            object location = fm.Locate(resourceOwner, nativeKey, key);
            if (location == null)
                return null;
            object preferredKey = key.StartsWith("person_", StringComparison.Ordinal)
                ? fm.NativeKey("newgen_" + key.Substring("person_".Length)) : null;
            MappingStamp mapping = fm.CaptureMapping(resourceOwner, nativeKey, preferredKey, out _);
            PortraitFile selected = PortraitFile.FromLocation(location);
            if (mapping == null || selected == null)
            {
                fm.ReportAlias(key, "mapping-unconfirmed");
                return null;
            }
            beforeLoad();
            var handle = fm.load.Invoke(null, new[] { nativeKey, null, null });
            return new LocalPortrait(fm, resourceOwner, nativeKey, preferredKey, mapping, selected, handle);
        }
    }

    private object NativeKey(string key)
    {
        IntPtr ptr = (IntPtr)toNativeString.Invoke(null, new object[] { key });
        return Activator.CreateInstance(il2CppObject, ptr);
    }

    private sealed record PortraitFile(string PathName, long Size, DateTime Modified)
    {
        internal static PortraitFile FromLocation(object location)
        {
            if (location == null || !RuntimeContract.TryLocalPath((string)Read(location, "InternalId"),
                out string path, out _))
                return null;
            var file = new FileInfo(path);
            return file.Exists ? new PortraitFile(file.FullName, file.Length, file.LastWriteTimeUtc) : null;
        }

        internal bool Matches(PortraitFile other) => other != null
            && string.Equals(PathName, other.PathName, StringComparison.OrdinalIgnoreCase)
            && Size == other.Size && Modified == other.Modified;
    }

    private sealed class LocalPortrait : ILocalPortrait
    {
        private readonly Fm27 fm;
        private readonly object owner;
        private readonly object key;
        private readonly object preferredKey;
        private readonly MappingTracker mapping;
        private readonly PortraitFile selected;
        private object handle;

        internal LocalPortrait(Fm27 fm, object owner, object key, object preferredKey, MappingStamp mapping,
            PortraitFile selected, object handle)
        {
            this.fm = fm;
            this.owner = owner;
            this.key = key;
            this.preferredKey = preferredKey;
            this.mapping = new MappingTracker(mapping, SameWinningFile);
            this.selected = selected;
            this.handle = handle;
        }

        private bool SameWinningFile() => (preferredKey == null || fm.Locate(owner, preferredKey) == null)
            && selected.Matches(PortraitFile.FromLocation(fm.Locate(owner, key)));

        public LoadState State
        {
            get
            {
                if (handle == null || !(bool)Read(handle, "IsValid"))
                    return LoadState.Failed;
                if (mapping.Scanning || !(bool)Read(handle, "IsCompleted"))
                    return LoadState.Pending;
                return (bool)Read(handle, "IsLocalFile") && Read(handle, "Status").ToString() == "Succeeded"
                    && fm.Alive(Texture) && (int)Read(Texture, "width") > 0 && (int)Read(Texture, "height") > 0
                    ? LoadState.Ready : LoadState.Failed;
            }
        }

        public bool IsStillSelected
        {
            get
            {
                var snapshot = fm.CaptureMapping(owner, key, preferredKey, out bool scanning);
                return mapping.IsSelected(snapshot, scanning);
            }
        }
        public object Texture => Read(handle, "Result");

        internal bool TryTransferTo(Target target)
        {
            object targetImage = target.Image;
            if (targetImage == null || handle == null || !(bool)Read(handle, "IsValid")
                || !Same(Read(targetImage, "image"), Texture))
                return false;
            var slot = Property(targetImage.GetType(), "m_imageLoadingHandle");
            object previous = slot.GetValue(targetImage);
            if (previous != null && (bool)Read(previous, "IsValid"))
            {
                if (!(bool)Method(handle.GetType(), "Equals", handle.GetType()).Invoke(handle, new[] { previous }))
                    return false;
                // The widget already owns the same handle. Relinquish the local claim below.
            }
            else
            {
                // ClearImage and unbinding release this slot through ReleaseLoadingHandles.
                slot.SetValue(targetImage, handle);
            }
            handle = null;
            return true;
        }

        public void Dispose()
        {
            object owned = handle;
            handle = null;
            if (owned != null && (bool)Read(owned, "IsValid"))
                Call(owned, "Release", Type.EmptyTypes);
        }
    }

    internal static IntPtr Pointer(object value) =>
        value == null ? IntPtr.Zero : (IntPtr)Read(value, "Pointer");

    private static bool Same(object left, object right) =>
        Pointer(left) != IntPtr.Zero && Pointer(left) == Pointer(right);

    private static int Count(object collection) =>
        Convert.ToInt32((RuntimeContract.SelectNativeProperty(collection.GetType(), "Count", false)
            ?? Property(collection.GetType(), "Length")).GetValue(collection), CultureInfo.InvariantCulture);

    private static object Item(object collection, int index) =>
        Property(collection.GetType(), "Item", false, typeof(int)).GetValue(collection, new object[] { index });

    private static IEnumerable<object> Items(object collection)
    {
        for (int i = 0, count = Count(collection); i < count; i++)
            yield return Item(collection, i);
    }

    private Type TypeIn(string assembly, string name) =>
        assemblyFor(assembly).GetType(name, throwOnError: true);

    private static object Read(object value, string property) =>
        value == null ? null : Property(value.GetType(), property).GetValue(value);

    private static object ReadStatic(Type type, string property) =>
        Property(type, property, isStatic: true).GetValue(null);

    private static PropertyInfo Property(Type type, string name, bool isStatic = false, params Type[] indices) =>
        RuntimeContract.SelectNativeProperty(type, name, isStatic, indices)
            ?? throw new MissingMemberException(type.FullName, name);

    private static object Call(object value, string method, Type[] signature, params object[] args) =>
        Method(value.GetType(), method, signature).Invoke(value, args);

    private static MethodInfo Method(Type type, string name, params Type[] signature) =>
        Method(type, name, method =>
        {
            ParameterInfo[] parameters = method.GetParameters();
            for (int i = 0; i < parameters.Length; i++)
            {
                if (parameters[i].ParameterType != signature[i])
                    return false;
            }
            return true;
        }, signature.Length);

    private static MethodInfo Method(Type type, string name, Func<MethodInfo, bool> matches, int parameterCount) =>
        RuntimeContract.SelectNativeMethod(type, name, matches, parameterCount);
}
