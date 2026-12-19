param([string] $Fm27ReadOnlyFixture)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

Add-Type -Path @(
    (Join-Path $PSScriptRoot 'PortraitBinding.cs')
    (Join-Path $PSScriptRoot 'RetirementQueue.cs')
    (Join-Path $PSScriptRoot 'MappingTracker.cs')
    (Join-Path $PSScriptRoot 'MappingTrackerTests.cs')
    (Join-Path $PSScriptRoot 'ReflectionFixtures.cs')
    (Join-Path $PSScriptRoot 'Fm27.cs')
    (Join-Path $PSScriptRoot 'RuntimeProbe.cs')
    (Join-Path $PSScriptRoot 'ProbeSession.cs')
    (Join-Path $PSScriptRoot 'ProbeEvidence.cs')
    (Join-Path $PSScriptRoot 'RuntimeContract.cs')
    (Join-Path $PSScriptRoot 'FixtureTests.cs')
)
[Kitshot.ManagerPortrait.FixtureTests]::Run()

if ($IsWindows) {
    $pathFixture = [IO.Directory]::CreateTempSubdirectory('kitshot-junction-')
    $destination = $pathFixture.CreateSubdirectory('library')
    $game = $destination.CreateSubdirectory('game')
    $aliasPath = Join-Path $pathFixture.FullName 'alias'
    try {
        [void](New-Item -Path $aliasPath -ItemType Junction -Target $destination.FullName)
        [Kitshot.ManagerPortrait.FixtureTests]::VerifyCanonicalAlias((Join-Path $aliasPath 'game'), $game.FullName)
    }
    finally {
        if ([IO.Directory]::Exists($aliasPath)) {
            [IO.Directory]::Delete($aliasPath)
        }
        $game.Delete()
        $destination.Delete()
        $pathFixture.Delete()
    }
}


if ($Fm27ReadOnlyFixture) {
    [Kitshot.ManagerPortrait.FixtureTests]::ValidateInteropSurface($Fm27ReadOnlyFixture)
}
