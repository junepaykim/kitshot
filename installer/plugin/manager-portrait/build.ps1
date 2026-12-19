param(
    [Parameter(Mandatory)]
    [string] $OutputDirectory,
    [string] $BepInExDirectory
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ($PSVersionTable.PSVersion.ToString() -ne '7.7.0' -or
    -not $IsWindows -or [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -ne 'X64') {
    throw 'Use Windows x64 PowerShell 7.7.0 to build Kitshot.ManagerPortrait.'
}
if (-not $BepInExDirectory) {
    $BepInExDirectory = $env:KITSHOT_BEPINEX_BUILD_ROOT
}
if (-not $BepInExDirectory) {
    throw 'Set KITSHOT_BEPINEX_BUILD_ROOT or pass -BepInExDirectory with the extracted Windows x64 BepInEx 6.0.0-be.793 distribution root.'
}

function Get-PinnedFile([string] $Root, [string] $RelativePath, [string] $ExpectedHash) {
    $path = Join-Path $Root $RelativePath
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -cne $ExpectedHash) {
        throw "Build reference digest does not match: $RelativePath"
    }
    return $path
}

$compiler = [ordered]@{
    'Microsoft.CodeAnalysis.dll' = 'EB9D986835B6F50561E89C128F68FBD35CDAC83FEA3F2988DA12B38DB31D09B6'
    'Microsoft.CodeAnalysis.CSharp.dll' = '8849F5576BDD587CB142C85E88123A24E4FACFC83290CC7E49C28F941288D8D6'
}
foreach ($name in $compiler.Keys) {
    [void][Reflection.Assembly]::LoadFrom((Get-PinnedFile $PSHOME $name $compiler[$name]))
}
$inputs = [ordered]@{
    'dotnet/System.Private.Uri.dll' = '4B80767452017DA1726302DF729D9918C95BA8B5B05EE75A4807B17D88EF96A6'
    'dotnet/System.Private.CoreLib.dll' = '2CAA46D2AE726E135592033B6C682232A08698C23DBD1A9207F86C4CCA081AD7'
    'dotnet/System.Runtime.dll' = '5EE7ED5290D8B1F8E47854D4A9CAEFF68A503DEEACE7B36451988F80B5141504'
    'dotnet/System.Runtime.InteropServices.RuntimeInformation.dll' = '00B0F34E391F998E0DF534D32E7ABCB62D524E84BD3276C8526924231EE22D6A'
    'dotnet/System.Collections.dll' = '628A180F7C368A1011608B422DD1C8DE37064F21B59CBC26BD62E9B065C2E7BE'
    'dotnet/System.Memory.dll' = '108F424CA216F2D057C722F686BCC25DBC02B221B2CBCEEAE21DDB456FD97EAF'
    'dotnet/System.Text.Json.dll' = 'B1F14F11DD6F2BDF15705FAE316A945C9B97C5CE5DA67C29BF998353287B76DF'
    'dotnet/System.Diagnostics.FileVersionInfo.dll' = 'B9E7B0073C546037A4F28439E8C3800C93F442E22CA706790D90AD71E7C319B6'
    'dotnet/System.Text.RegularExpressions.dll' = '581EE84E5CA9E283BF1B61B94C495732153B5FBEC98A51FC5D35C9865604ED0C'
    'dotnet/netstandard.dll' = '2666C3D2972E95B2306CFAB72DFF26704CE89F1A25B55BA05DAEFAC2F7654575'
    'dotnet/System.Security.Cryptography.Algorithms.dll' = '667EF15B3831A6D7BC1A940911E428FE1344182D9FB14EFB5D429107BDA57D85'
    'dotnet/System.Security.Cryptography.Primitives.dll' = 'A65F2DC2405B377AA9AECDB3E892ADF3C8569CEB4452ADDC924C9B16045B0DA6'
    'BepInEx/core/BepInEx.Core.dll' = 'A81868A4ADB94DB733A1EB08FAAEF1C6E0E209495BA85239354E88B5A4794323'
    'BepInEx/core/BepInEx.Unity.IL2CPP.dll' = 'BD556379B6AD83F5FDC57B768776C1138BAD45EEF491D18F832806D5F1FFECAE'
    'BepInEx/core/0Harmony.dll' = '6C898933B52149E8BCF6722305C7E4D94ADD47C9E53B364096F91721624C0877'
}
[Microsoft.CodeAnalysis.MetadataReference[]] $references = foreach ($name in $inputs.Keys) {
    [Microsoft.CodeAnalysis.MetadataReference]::CreateFromFile((Get-PinnedFile $BepInExDirectory $name $inputs[$name]))
}

$parseOptions = [Microsoft.CodeAnalysis.CSharp.CSharpParseOptions]::new(
    [Microsoft.CodeAnalysis.CSharp.LanguageVersion]::CSharp10
)
[Microsoft.CodeAnalysis.SyntaxTree[]] $trees = foreach ($name in 'PortraitBinding.cs', 'RetirementQueue.cs', 'MappingTracker.cs', 'RuntimeContract.cs', 'RuntimeProbe.cs', 'ProbeEvidence.cs', 'ProbeSession.cs', 'Fm27.cs', 'Plugin.cs') {
    $source = [IO.File]::ReadAllText((Join-Path $PSScriptRoot $name))
    [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText($source, $parseOptions, $name)
}

$options = [Microsoft.CodeAnalysis.CSharp.CSharpCompilationOptions]::new(
    [Microsoft.CodeAnalysis.OutputKind]::DynamicallyLinkedLibrary
).WithPlatform([Microsoft.CodeAnalysis.Platform]::X64
).WithOptimizationLevel([Microsoft.CodeAnalysis.OptimizationLevel]::Release
).WithGeneralDiagnosticOption([Microsoft.CodeAnalysis.ReportDiagnostic]::Error
).WithDeterministic($true)
$compilation = [Microsoft.CodeAnalysis.CSharp.CSharpCompilation]::Create(
    'Kitshot.ManagerPortrait', $trees, $references, $options
)

$outputFolder = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
$stream = [IO.MemoryStream]::new()
try {
    $result = $compilation.Emit($stream)
    $result.Diagnostics | ForEach-Object { Write-Host $_ }
    if (-not $result.Success) { throw 'Compilation failed.' }
    [void][IO.Directory]::CreateDirectory($outputFolder)
    $output = Join-Path $outputFolder 'Kitshot.ManagerPortrait.dll'
    [IO.File]::WriteAllBytes($output, $stream.ToArray())
    Get-FileHash -LiteralPath $output -Algorithm SHA256
}
finally {
    $stream.Dispose()
}
