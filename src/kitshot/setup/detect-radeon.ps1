param([string]$DataDir)

function Get-VideoControllers {
    param([int]$TimeoutMs = 5000)

    # Use a separate process so a stuck local CIM provider cannot hold up setup.
    $query = @'
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$adapters = @(Get-CimInstance Win32_VideoController | Select-Object Name, PNPDeviceID)
ConvertTo-Json -InputObject @{ adapters = $adapters } -Compress
'@
    $encodedQuery = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($query))
    $process = [Diagnostics.Process]::new()
    try {
        $process.StartInfo.FileName = Join-Path $PSHOME 'powershell.exe'
        $process.StartInfo.Arguments = '-NoLogo -NoProfile -NonInteractive -EncodedCommand ' + $encodedQuery
        $process.StartInfo.UseShellExecute = $false
        $process.StartInfo.CreateNoWindow = $true
        $process.StartInfo.RedirectStandardOutput = $true
        $process.StartInfo.RedirectStandardError = $true
        $process.StartInfo.StandardOutputEncoding = [Text.Encoding]::UTF8
        [void]$process.Start()
        $output = $process.StandardOutput.ReadToEndAsync()
        [void]$process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit($TimeoutMs)) {
            $process.Kill()
            return
        }
        if ($process.ExitCode -ne 0 -or -not $output.Wait(250)) {
            return
        }
        $result = ConvertFrom-Json -InputObject $output.Result -ErrorAction Stop
        if ($result.adapters -is [array]) {
            $result.adapters
        }
    } finally {
        $process.Dispose()
    }
}

function Get-RadeonDetection {
    param([object[]]$Adapters)

    # These group names are the supported uv groups in gpu_backend.py.
    $groups = @{
        '9070' = 'amd-gfx1201'
        '9060' = 'amd-gfx1200'
        '7900' = 'amd-gfx1100'
        '7800' = 'amd-gfx1101'
        '7700' = 'amd-gfx1101'
        '7600' = 'amd-gfx1102'
    }
    $fallback = [pscustomobject]@{ State = 'default'; Group = $null; Name = $null }
    $selection = $null
    $amdPresent = $false
    $missingDriver = $false
    foreach ($adapter in $Adapters) {
        if ($null -eq $adapter -or $null -eq $adapter.PSObject.Properties['PNPDeviceID'] -or
            $null -eq $adapter.PSObject.Properties['Name']) {
            return $fallback
        }
        $deviceId = $adapter.PNPDeviceID
        $name = $adapter.Name
        if (($null -ne $deviceId -and $deviceId -isnot [string]) -or
            ($null -ne $name -and $name -isnot [string])) {
            return $fallback
        }

        if ($deviceId -match '(?:^|[\\&])VEN_10DE(?:&|$)') {
            return [pscustomobject]@{ State = 'nvidia'; Group = $null; Name = $null }
        }
        if ($deviceId -notmatch '(?:^|[\\&])VEN_1002(?:&|$)') {
            continue
        }
        $amdPresent = $true
        $name = ([string]$name -replace '[\p{C}\p{Zl}\p{Zp}]', '').Trim()
        if ($name -eq 'Microsoft Basic Display Adapter') {
            $missingDriver = $true
        } elseif ($null -eq $selection -and $name -match '\bRX\s+(9070|9060|7900|7800|7700|7600)\b') {
            $selection = [pscustomobject]@{ State = 'amd'; Group = $groups[$Matches[1]]; Name = $name }
        }
    }

    if ($null -ne $selection) {
        return $selection
    }
    if ($missingDriver) {
        $fallback.State = 'missing-driver'
    } elseif ($amdPresent) {
        $fallback.State = 'unsupported'
    }
    return $fallback
}

function Test-RadeonConsole {
    return -not ([Console]::IsInputRedirected -or [Console]::IsOutputRedirected)
}

function Read-RadeonConfirmation {
    param([string]$Name)

    [Console]::Write("Detected $Name. Set up experimental AMD GPU support (~1.7 GB download)? [Y/n] ")
    $reply = [Console]::ReadLine()
    return $null -ne $reply -and $reply.Trim() -in ('', 'y', 'yes')
}

function Save-RadeonSelection {
    param([string]$Path, [string]$Group)

    $folder = [IO.Path]::GetDirectoryName($Path)
    [void][IO.Directory]::CreateDirectory($folder)
    $temp = Join-Path $folder ([IO.Path]::GetRandomFileName())
    try {
        [IO.File]::WriteAllText($temp, $Group + [Environment]::NewLine, [Text.Encoding]::ASCII)
        # Move without replacing a choice saved by another launcher meanwhile.
        [IO.File]::Move($temp, $Path)
    } catch {
        if (-not [IO.File]::Exists($Path)) {
            throw
        }
    } finally {
        [IO.File]::Delete($temp)
    }
}

function Invoke-RadeonFirstRun {
    param([string]$DataDir)

    $path = Join-Path $DataDir 'gpu-backend.txt'
    try {
        if ((Test-Path -LiteralPath $path -ErrorAction Stop) -or -not (Test-RadeonConsole)) {
            return 0
        }
        $detection = Get-RadeonDetection -Adapters @(Get-VideoControllers)
        if ($detection.State -eq 'missing-driver') {
            [Console]::WriteLine('Install the AMD graphics driver, then run Start.bat --amd to choose your Radeon series.')
        }
        if ($detection.State -ne 'amd' -or -not (Read-RadeonConfirmation -Name $detection.Name)) {
            return 0
        }
    } catch {
        return 0
    }

    try {
        Save-RadeonSelection -Path $path -Group $detection.Group
    } catch {
        [Console]::WriteLine('Could not save the Radeon setup in data\gpu-backend.txt. Check access to the data folder and try again.')
        return 3
    }
    return 0
}

if ($MyInvocation.InvocationName -ne '.') {
    exit (Invoke-RadeonFirstRun -DataDir $DataDir)
}
