#!/usr/bin/env pwsh
# ---------------------------------------------------------------------------------------------
# Build xe-serve on Windows (MSVC + Intel Level Zero SDK).
#
#   .\build.ps1                     # Release build: xe-serve.exe + the OpenCL kernel packs
#   .\build.ps1 -Package            # stage a release tree and zip it into build-win\dist\
#   .\build.ps1 -Config Debug       # debug build
#   .\build.ps1 -Clean              # wipe the build directory first (keeps the kernel archive)
#   .\build.ps1 -LevelZeroRoot "D:\SDK\LevelZeroSDK\1.33.1"
#
# The AOT kernel packs are NOT compiled on Windows: like ./install.sh on Linux, this script
# downloads the official SHA-256-verified pack for the pinned release tag from GitHub (the
# version, checksum and module list are read from install.sh) and unpacks it:
#
#   build-win\xe-serve-kernels-<tag>.tar.gz    the archive (the download cache)
#   build-win\kernels\                         the 75 .bin/.spv modules, extracted from it
#
# The archive is the cache: when it is already there it is not downloaded again, it is simply
# re-extracted into build-win\kernels\. The binaries are driver/ABI artifacts, so the Linux pack
# works unchanged on Windows. -Package reuses an existing executable and kernel pack, fetching
# only what is missing. It produces a self-contained tree: xe-serve.exe, ze_loader.dll, the four
# MSVC runtime DLLs, kernels\ (all AOT .bin/.spv) and start.ps1, zipped as
# build-win\dist\xe-serve-v<version>-win64.zip. Nothing needs installing or admin rights.
# -Clean keeps both the archive and build-win\kernels\.
#
# The Level Zero SDK is found through -LevelZeroRoot, %LEVEL_ZERO_ROOT%, or CMake's own search.
# ze_loader.dll ships with the Intel graphics driver (C:\Windows\System32), so the executable
# needs no extra runtime deployment.
#
# Linux keeps using ./install.sh and ./kernels/build_all.sh; this script is Windows-only.
# ---------------------------------------------------------------------------------------------
#Requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateSet('Release', 'RelWithDebInfo', 'MinSizeRel', 'Debug')]
    [string]$Config = 'Release',
    [string]$BuildDir = 'build-win',
    [string]$LevelZeroRoot = $env:LEVEL_ZERO_ROOT,
    [int]$Jobs = 0,
    [switch]$Package,
    [string]$PackageDir = '',
    [switch]$Clean,
    [switch]$NoConfigure
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$buildPath = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $root $BuildDir }

if ($Package -and $Config -eq 'Debug') {
    throw "-Package needs a release configuration: a Debug build imports the debug CRT, so the app-local release runtime cannot satisfy it. Use -Config Release (or RelWithDebInfo)."
}

function Find-VisualStudio {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path $vswhere) {
        $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
                              -property installationPath 2>$null
        if ($install) { return $install.Trim() }
    }
    foreach ($candidate in @(
        (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\Community'),
        (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\Professional'),
        (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\Enterprise'),
        (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\BuildTools')
    )) {
        if (Test-Path $candidate) { return $candidate }
    }
    throw "Visual Studio 2022 with the C++ workload was not found. Install it or pass a generator through CMAKE_GENERATOR."
}

function Find-CMake([string]$vsPath) {
    if ($vsPath) {
        $bundled = Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
        if (Test-Path $bundled) { return $bundled }
    }
    $onPath = Get-Command cmake.exe -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    throw "cmake.exe was not found. Install CMake 3.20+ or add it to PATH."
}

function Get-ReleaseVersion {
    $header = Join-Path $root 'src\version.hpp'
    $match = Select-String -Path $header -Pattern '#define\s+XE_SERVE_VERSION\s+"([^"]+)"' |
             Select-Object -First 1
    if (-not $match) { throw "Cannot read XE_SERVE_VERSION from $header" }
    return $match.Matches[0].Groups[1].Value
}

# The app-local CRT that ships beside the executable: the newest VC redist for the toolset.
function Find-VcRuntimeDir([string]$vsPath) {
    $redistRoot = Join-Path $vsPath 'VC\Redist\MSVC'
    if (-not (Test-Path $redistRoot)) { throw "VC redist directory not found: $redistRoot" }
    foreach ($toolset in Get-ChildItem $redistRoot -Directory | Sort-Object Name -Descending) {
        $x64 = Join-Path $toolset.FullName 'x64'
        if (-not (Test-Path $x64)) { continue }
        $crt = Get-ChildItem $x64 -Directory -Filter 'Microsoft.VC*.CRT' -ErrorAction SilentlyContinue |
               Select-Object -First 1
        if ($crt) { return $crt.FullName }
    }
    throw "No x64 Microsoft.VC*.CRT folder under $redistRoot; repair the Visual Studio C++ workload."
}

# Reads one pinned value from install.sh, so Linux and Windows fetch the same kernel release.
function Read-KernelPackValue([string]$text, [string]$name) {
    $match = [regex]::Match($text, ('(?m)^{0}="([^"]*)"' -f [regex]::Escape($name)))
    if (-not $match.Success) { throw "install.sh does not define $name" }
    return $match.Groups[1].Value
}

# The release tag, SHA-256 and module list of the prebuilt pack, pinned once in install.sh.
function Get-KernelPackInfo {
    $installer = Join-Path $root 'install.sh'
    if (-not (Test-Path $installer)) {
        throw "install.sh was not found at $installer; it pins the kernel pack version, SHA-256 and module list."
    }
    $text = Get-Content $installer -Raw
    $stems = @((Read-KernelPackValue $text 'KERNEL_STEMS') -split '\s+' | Where-Object { $_ })
    if ($stems.Count -eq 0) { throw "install.sh lists no KERNEL_STEMS" }
    return [pscustomobject]@{
        Stems   = $stems
        Version = Read-KernelPackValue $text 'KERNEL_PACK_VERSION'
        Sha256  = Read-KernelPackValue $text 'KERNELS_SHA256'
    }
}

# A complete pack carries all three files per module: bmg_g21 .bin, bmg_g31 .bin and portable .spv.
function Test-KernelPacks([string]$dir, [string[]]$stems) {
    foreach ($stem in $stems) {
        foreach ($suffix in @('_bmg_g21.bin', '_bmg_g31.bin', '.spv')) {
            if (-not (Test-Path (Join-Path $dir ($stem + $suffix)))) { return $false }
        }
    }
    return $true
}

# Fails closed when the AOT packs are missing or incomplete: a package without them cannot serve.
function Assert-KernelPacks([string]$dir, [string[]]$stems) {
    if (-not (Test-KernelPacks $dir $stems)) {
        $present = @(Get-ChildItem $dir -Filter '*_bmg_g21.bin' -ErrorAction SilentlyContinue).Count
        throw ("Kernel packs are incomplete in $dir ($present of $($stems.Count) bmg_g21 modules). " +
               "Rerun '.\build.ps1' to download the pinned pack again.")
    }
    return $stems.Count
}

function Save-KernelPackArchive([string]$url, [string]$destination) {
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -fsSL --retry 2 --connect-timeout 20 $url --output $destination | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "curl failed to download $url (exit $LASTEXITCODE)" }
        return
    }
    try {
        [Net.ServicePointManager]::SecurityProtocol =
            [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    } catch { }
    Invoke-WebRequest -Uri $url -OutFile $destination -UseBasicParsing
}

# The pack archive lives directly in the build directory and the modules are always extracted from
# it into <build dir>\kernels, so "archive present" is the cache condition: a rebuild re-extracts
# instead of downloading again.
function Get-KernelPackPaths([string]$buildDir, $pack) {
    $version = if ($pack.Version) { $pack.Version } else { 'v' + (Get-ReleaseVersion) }
    $tarball = "xe-serve-kernels-$version.tar.gz"
    return [pscustomobject]@{
        Tarball   = $tarball
        Version   = $version
        Archive   = Join-Path $buildDir $tarball
        Directory = Join-Path $buildDir 'kernels'
        Url       = "https://github.com/SergiioB/xe-serve/releases/download/$version/$tarball"
    }
}

# Re-extracts the archive into the kernel directory, replacing any earlier .bin/.spv set.
function Expand-KernelPack($paths, $pack) {
    $tar = Get-Command tar.exe -ErrorAction SilentlyContinue
    if (-not $tar) { throw "tar.exe was not found; extract $($paths.Tarball) into $($paths.Directory) manually." }
    if (Test-Path $paths.Directory) {
        Get-ChildItem $paths.Directory -File |
            Where-Object { $_.Extension -in '.bin', '.spv' } |
            ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }
    } else {
        New-Item -ItemType Directory -Path $paths.Directory -Force | Out-Null
    }
    & $tar.Source -xzf $paths.Archive -C $paths.Directory | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "tar failed to extract $($paths.Tarball) (exit $LASTEXITCODE)" }
    if (-not (Test-KernelPacks $paths.Directory $pack.Stems)) {
        throw ("Kernel pack $($paths.Version) lacks binaries this checkout needs; the pack and the " +
               "working tree must be the same release. Build the kernels on Linux with " +
               "'bash kernels/build_all.sh', or check out the matching release tag.")
    }
}

# Ensures <build dir>\<tarball> exists (downloading and SHA-256-verifying it when absent, or
# replacing it when the hash does not match the pin) and re-extracts it into <build dir>\kernels.
# Mirrors install.sh: the AOT binaries are release artifacts, not something this port compiles.
function Install-KernelPacks([string]$buildDir, $pack) {
    $paths = Get-KernelPackPaths $buildDir $pack
    $expected = if ($pack.Sha256) { $pack.Sha256.ToLowerInvariant() } else { '' }

    $download = $true
    if (Test-Path $paths.Archive) {
        $actual = (Get-FileHash -Algorithm SHA256 -Path $paths.Archive).Hash.ToLowerInvariant()
        if ($expected -and $actual -eq $expected) {
            Write-Host "[kernels] Reusing $($paths.Tarball) in $buildDir"
            $download = $false
        } else {
            Write-Host "[kernels] $($paths.Tarball) does not match the pinned SHA-256 (got $actual); downloading again"
            Remove-Item -LiteralPath $paths.Archive -Force
        }
    }

    if ($download) {
        if (-not $expected) {
            throw ("No compatible prebuilt kernel pack is pinned in install.sh. Put " +
                   "xe-serve-kernels-<tag>.tar.gz into $buildDir, or build the kernels on Linux " +
                   "with 'bash kernels/build_all.sh'.")
        }
        New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
        $partial = $paths.Archive + '.part'
        Write-Host "[kernels] Downloading SHA-256-verified pack ($($paths.Tarball))"
        try {
            Save-KernelPackArchive $paths.Url $partial
        } catch {
            Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
            throw ("$($_.Exception.Message)`nFailed to download $($paths.Url). Download it manually " +
                   "into $buildDir, or build the kernels on Linux with 'bash kernels/build_all.sh'.")
        }
        $actual = (Get-FileHash -Algorithm SHA256 -Path $partial).Hash.ToLowerInvariant()
        if ($actual -ne $expected) {
            Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
            throw "SHA-256 mismatch for $($paths.Tarball): got $actual, expected $($pack.Sha256)"
        }
        Move-Item -LiteralPath $partial -Destination $paths.Archive -Force
    }

    Expand-KernelPack $paths $pack
    Write-Host "[kernels] Extracted $($pack.Stems.Count) modules into $($paths.Directory)"
    return $pack.Stems.Count
}

# Level Zero loader: from the SDK when -LevelZeroRoot is known, else the driver copy in System32.
function Find-ZeLoader([string]$lzRoot) {
    $candidates = @()
    if ($lzRoot) { $candidates += (Join-Path $lzRoot 'bin\ze_loader.dll') }
    $candidates += (Join-Path $env:SystemRoot 'System32\ze_loader.dll')
    $loader = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $loader) {
        throw "ze_loader.dll not found. Looked in: $($candidates -join ', '). Install the Intel graphics driver or pass -LevelZeroRoot."
    }
    return $loader
}

# The package is only runnable with the app-local CRT beside the executable.
function Assert-VcRuntimeDlls([string]$crtDir) {
    $runtimeDlls = @('msvcp140.dll', 'msvcp140_atomic_wait.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')
    foreach ($dll in $runtimeDlls) {
        if (-not (Test-Path (Join-Path $crtDir $dll))) { throw "$dll is missing from $crtDir" }
    }
    return $runtimeDlls
}

function Write-TextFile([string]$path, [string]$text) {
    $normalized = ($text -replace "`r`n", "`n") -replace "`n", "`r`n"
    [System.IO.File]::WriteAllText($path, $normalized, (New-Object System.Text.UTF8Encoding($false)))
}

# Launcher placed in the release tree. Arguments pass straight through; the engine finds kernels\
# next to the executable, so nothing has to be injected. Assembled line by line: a here-string would
# need CRLF line endings to parse under Windows PowerShell 5.1.
$startScriptTemplate = (@(
    '#!/usr/bin/env pwsh',
    '# Start xe-serve from this folder. Every argument is passed straight through.',
    '#',
    '#   .\start.ps1 --list-devices',
    '#   .\start.ps1 serve --model D:\models\Qwen4-35B-A3B-XeBit4.3 --mtp-k 2',
    '#',
    '# Keep kernels\ next to xe-serve.exe: the engine loads the AOT .bin/.spv modules by name.',
    '[CmdletBinding()]',
    'param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)',
    '',
    '$exe = Join-Path $PSScriptRoot "xe-serve.exe"',
    'if (-not (Test-Path $exe)) { throw "xe-serve.exe is missing next to start.ps1; re-extract the archive." }',
    '',
    '& $exe @Rest',
    'exit $LASTEXITCODE'
) -join "`n") + "`n"

# Top-level entry of $path inside $parent, or $null when $path is outside $parent.
function Get-ChildNameUnder([string]$path, [string]$parent) {
    $base = $parent.TrimEnd('\', '/')
    $prefix = $base + '\'
    if (-not $path.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) { return $null }
    return ($path.Substring($prefix.Length) -split '[\\/]')[0]
}

# Configures (unless -NoConfigure) and compiles the C++ targets. Returns the executable path.
# Tool output goes to the host, so the only pipeline output is that path.
function Build-Exe {
    if ($Clean -and (Test-Path $buildPath)) {
        Write-Host "[build] Removing $buildPath"
        # The kernel archive and its extracted modules are inputs, not build artifacts: keep both.
        $keep = @(
            (Get-ChildNameUnder $kernelPack.Directory $buildPath),
            (Get-ChildNameUnder $kernelPack.Archive $buildPath)
        ) | Where-Object { $_ }
        if ($keep.Count -gt 0) {
            Get-ChildItem $buildPath -Force |
                Where-Object { $keep -notcontains $_.Name } |
                ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force -Confirm:$false }
        } else {
            Remove-Item -LiteralPath $buildPath -Recurse -Force -Confirm:$false
        }
    }

    if (-not $NoConfigure) {
        $configureArgs = @('-S', $root, '-B', $buildPath, '-G', 'Visual Studio 17 2022', '-A', 'x64')
        if ($LevelZeroRoot) { $configureArgs += @("-DLEVEL_ZERO_ROOT=$LevelZeroRoot") }
        Write-Host "[build] Configuring: $cmake $($configureArgs -join ' ')"
        & $cmake @configureArgs | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "CMake configure failed (exit $LASTEXITCODE)" }
    }

    $buildArgs = @('--build', $buildPath, '--config', $Config)
    if ($Jobs -gt 0) { $buildArgs += @('--parallel', "$Jobs") } else { $buildArgs += '--parallel' }
    Write-Host "[build] Compiling: $cmake $($buildArgs -join ' ')"
    & $cmake @buildArgs | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Build failed (exit $LASTEXITCODE)" }

    $built = Join-Path $buildPath "$Config\xe-serve.exe"
    if (-not (Test-Path $built)) { throw "Expected executable not found after the build: $built" }
    return $built
}

$vs = Find-VisualStudio
$cmake = Find-CMake $vs
$pack = Get-KernelPackInfo
$kernelPack = Get-KernelPackPaths $buildPath $pack
$exe = Join-Path $buildPath "$Config\xe-serve.exe"

Write-Host "[build] Visual Studio : $vs"
Write-Host "[build] CMake         : $cmake"
Write-Host "[build] Configuration : $Config"
Write-Host "[build] Build dir     : $buildPath"
Write-Host "[build] Kernel archive: $($kernelPack.Archive)"
Write-Host "[build] Kernel modules: $($kernelPack.Directory)"

# -Package is a packaging run: it only rebuilds what is absent.
$buildExe = $true
if ($Package) {
    $buildExe = $Clean -or -not (Test-Path $exe)
    Write-Host "[pack] Rebuild exe    : $(if ($buildExe) { 'yes' } else { 'no (reusing)' })"
    Write-Host "[pack] Fetch kernels  : $(if (Test-Path $kernelPack.Archive) { 'no (re-extracting)' } else { 'yes' })"
}

if ($buildExe) {
    $exe = Build-Exe
}
Write-Host "[build] Built: $exe"
& $exe --version | Out-Host

$modules = Install-KernelPacks $buildPath $pack
Write-Host "[kernels] $modules modules ($($modules * 2) .bin + $modules .spv) in $($kernelPack.Directory)"

if ($Package) {
    $version = Get-ReleaseVersion
    $distPath = if (-not $PackageDir) {
        Join-Path $buildPath 'dist'
    } elseif ([System.IO.Path]::IsPathRooted($PackageDir)) {
        $PackageDir
    } else {
        Join-Path $root $PackageDir
    }
    $stage = Join-Path $distPath 'xe-serve'
    $zipPath = Join-Path $distPath "xe-serve-v$version-win64.zip"

    $modules = Assert-KernelPacks $kernelPack.Directory $pack.Stems
    $crtDir = Find-VcRuntimeDir $vs
    $loader = Find-ZeLoader $LevelZeroRoot
    $runtimeDlls = Assert-VcRuntimeDlls $crtDir

    Write-Host "[pack] Version      : $version"
    Write-Host "[pack] Staging      : $stage"
    Write-Host "[pack] Kernel packs : $modules modules ($($modules * 2) .bin + $modules .spv)"

    if (Test-Path $stage) { Remove-Item -Recurse -Force -Confirm:$false $stage }
    $stageKernels = Join-Path $stage 'kernels'
    New-Item -ItemType Directory -Path $stageKernels -Force | Out-Null

    Copy-Item $exe $stage -Force
    foreach ($dll in $runtimeDlls) { Copy-Item (Join-Path $crtDir $dll) $stage -Force }
    Copy-Item $loader $stage -Force
    $kernelFiles = @(Get-ChildItem (Join-Path $kernelPack.Directory '*.bin'), (Join-Path $kernelPack.Directory '*.spv') -File)
    $kernelFiles | Copy-Item -Destination $stageKernels -Force
    if (Test-Path (Join-Path $root 'LICENSE')) { Copy-Item (Join-Path $root 'LICENSE') $stage -Force }

    Write-TextFile (Join-Path $stage 'start.ps1') $startScriptTemplate

    if (Test-Path $zipPath) { Remove-Item -Force -Confirm:$false $zipPath }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $stage, $zipPath, [System.IO.Compression.CompressionLevel]::Optimal, $true)

    $archive = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
    $entryCount = $archive.Entries.Count
    $uncompressed = ($archive.Entries | Measure-Object Length -Sum).Sum
    $archive.Dispose()

    Write-Host ''
    Write-Host "[pack] Archive      : $zipPath"
    Write-Host ("[pack] Contents     : {0} entries, {1:N1} MiB uncompressed, {2:N1} MiB zipped" -f `
                $entryCount, ($uncompressed / 1MB), ((Get-Item $zipPath).Length / 1MB))
    Get-ChildItem $stage | Sort-Object Name | ForEach-Object {
        $size = if ($_.PSIsContainer) {
            $sub = (Get-ChildItem $_.FullName -Recurse -File | Measure-Object Length -Sum).Sum
            "{0,8:N1} MiB" -f ($sub / 1MB)
        } else {
            "{0,8:N1} MiB" -f ($_.Length / 1MB)
        }
        Write-Host ("  {0,-26} {1}" -f $_.Name, $size)
    }
}

Write-Host ''
Write-Host "Run it from the build tree (kernels\ sits next to the exe's folder, so no flag is needed):"
Write-Host "  $exe serve --model <model-dir>"
Write-Host "Or point at the pack explicitly:"
Write-Host "  $exe serve --model <model-dir> --kernels $($kernelPack.Directory)"
