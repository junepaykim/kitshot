$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

Add-Type -Path @(
    (Join-Path $PSScriptRoot 'PortraitBinding.cs')
    (Join-Path $PSScriptRoot 'RetirementQueue.cs')
    (Join-Path $PSScriptRoot 'MappingTracker.cs')
    (Join-Path $PSScriptRoot 'MappingTrackerTests.cs')
    (Join-Path $PSScriptRoot 'ReflectionFixtures.cs')
    (Join-Path $PSScriptRoot 'Fm27.cs')
    (Join-Path $PSScriptRoot 'RuntimeContract.cs')
    (Join-Path $PSScriptRoot 'FixtureTests.cs')
)
[Kitshot.ManagerPortrait.FixtureTests]::Run()
