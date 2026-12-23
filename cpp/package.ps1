# Make the Windows package: one zip that runs on a PC with no compiler, Python or MPI. Unpack it, start Fenice.exe.
#
#   .\cpp\package.ps1                    # build\package\Fenice-<version>-windows-x64.zip
#   .\cpp\package.ps1 -Version 1.0.0     # the version in the name (default: the commit)
#
# In the package: Fenice.exe (the workbench), bin\ (the solver, OpenMP only), runtime\ (Python and the libraries of the interface),
# gui\, python\, cases\. The solver is run by path or from the workbench; results go to results\ in the same folder.
param([string]$Version = "")
$ErrorActionPreference = "Stop"
$root  = Split-Path $PSScriptRoot -Parent
$build = Join-Path $root "build\package"
$cache = Join-Path $build "downloads"

# Python and the libraries the workbench imports, by exact version
$pyVersion = "3.11.9"
$pySha256  = "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b"
$wheels    = @("PyQt6==6.11.0", "PyQt6-Qt6==6.11.1", "PyQt6-sip==13.11.1", "numpy==2.2.0", "matplotlib==3.10.9", "pillow==12.2.0")

& (Join-Path $PSScriptRoot "build.ps1") -Config Package
if (-not $Version) { $Version = (git -C $root rev-parse --short HEAD) }
$name = "Fenice-$Version-windows-x64"
$out  = Join-Path $build "Fenice"
if (Test-Path $out) { Remove-Item -Recurse -Force $out }
New-Item -ItemType Directory -Force $cache, "$out\bin", "$out\cpp", "$out\licenses" | Out-Null

# Python, from python.org
$zip = Join-Path $cache "python-$pyVersion-embed-amd64.zip"
if (-not (Test-Path $zip)) {
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -UseBasicParsing "https://www.python.org/ftp/python/$pyVersion/python-$pyVersion-embed-amd64.zip" -OutFile $zip
}
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $pySha256) { throw "$zip is not the expected file: delete it and run again" }
Expand-Archive $zip "$out\runtime"
# The folders Python looks in, relative to runtime\: nothing of a Python installed on the PC is read
Set-Content -Encoding ascii "$out\runtime\python311._pth" @("python311.zip", ".", "Lib\site-packages", "..\python", "..")

# --platform: the wheels of this Python, whatever version runs pip
$ErrorActionPreference = "Continue"   # pip writes notes to the error stream; its exit code is checked
python -m pip install --no-user --quiet --disable-pip-version-check --no-compile --only-binary=:all: --platform win_amd64 --python-version 3.11 `
    --implementation cp --cache-dir (Join-Path $cache "pip") --target "$out\runtime\Lib\site-packages" @wheels
if ($LASTEXITCODE -ne 0) { throw "pip failed" }
$ErrorActionPreference = "Stop"
# Not used by the workbench: Qt Quick, the designer and PDF parts, the libraries' own tests
$site = "$out\runtime\Lib\site-packages"
Remove-Item -Recurse -Force "$site\bin", "$site\PyQt6\Qt6\qml", "$site\PyQt6\Qt6\translations", "$site\PyQt6\Qt6\qsci" -ErrorAction SilentlyContinue
Get-ChildItem "$site\PyQt6\Qt6\bin" -Filter "Qt6*.dll" | Where-Object { $_.Name -match "^Qt6(Quick|Qml|Designer|Pdf|Multimedia|Labs|Help|SpatialAudio|Bluetooth|Nfc|Sensors|RemoteObjects|WebSockets|WebChannel)" } | Remove-Item -Force
Get-ChildItem $site -Recurse -Directory -Filter "tests" | Where-Object { $_.FullName -match "\\(numpy|matplotlib|mpl_toolkits)\\" } | Remove-Item -Recurse -Force

# The solver and the libraries of the compiler it needs
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$redist = Get-ChildItem "$vs\VC\Redist\MSVC\*\x64" -Directory | Sort-Object FullName | Select-Object -Last 1
Copy-Item "$build\fenice.exe" "$out\bin"
Copy-Item "$build\fenice_launcher.exe" "$out\Fenice.exe"
foreach ($dll in "msvcp140.dll", "msvcp140_2.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll") {
    Copy-Item (Get-ChildItem $redist.FullName -Recurse -Filter $dll | Select-Object -First 1).FullName "$out\bin"
}

# The interface, the Python package and the cases: the tracked files only
foreach ($f in (git -C $root ls-files -- gui python/fenice cases cpp/logo.txt | Where-Object { $_ -notlike "cases/validation/*" })) {
    $to = Join-Path $out $f
    New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null
    Copy-Item (Join-Path $root $f) $to
}

Copy-Item "$root\LICENSE" "$out\licenses\Fenice.txt"
Copy-Item "$root\cpp\third_party\tomlplusplus\LICENSE" "$out\licenses\tomlplusplus.txt"
Copy-Item "$root\cpp\third_party\tinyexpr\LICENSE" "$out\licenses\tinyexpr.txt"
Copy-Item "$out\runtime\LICENSE.txt" "$out\licenses\Python.txt"
Set-Content -Encoding ascii "$out\README.txt" @"
Fenice $Version

Start Fenice.exe. Pick a case on the empty canvas, press Build workflow, then F5 to run it.
Results are written to the results folder here. Nothing is installed: to remove Fenice, delete this folder.

The solver alone:   bin\fenice.exe --list-cases
                    bin\fenice.exe --case "Sod Shock Tube"
Documentation:      https://edotaglialatela.github.io/fenice
Source code:        https://github.com/edotaglialatela/fenice

Licences: Fenice is under the MIT licence (licenses\Fenice.txt). The package also contains PyQt6, which is under the GNU GPL
version 3, so the package as a whole may be passed on under the terms of that licence. The licences of the Python libraries are in
runtime\Lib\site-packages, in the *.dist-info folders.
"@

$archive = Join-Path $build "$name.zip"
if (Test-Path $archive) { Remove-Item $archive }
& "$env:SystemRoot\System32\tar.exe" -a -c -f $archive -C $build Fenice
if ($LASTEXITCODE -ne 0) { throw "The zip could not be written" }
# Check it as a user meets it: unpacked elsewhere, in a folder with a space and an accent, with only Windows on the PATH
$try = Join-Path ([IO.Path]::GetTempPath()) ("Fenice pr" + [char]0xF3 + "va " + $PID)
New-Item -ItemType Directory -Force $try | Out-Null
$saved = @{ PATH = $env:PATH; PYTHONPATH = $env:PYTHONPATH; FENICE_EXE = $env:FENICE_EXE; FENICE_CASES = $env:FENICE_CASES }
$ErrorActionPreference = "Continue"
try {
    & "$env:SystemRoot\System32\tar.exe" -xf $archive -C $try
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
    $env:PYTHONPATH = $env:FENICE_CASES = $null
    & "$try\Fenice\bin\fenice.exe" --case "Sod Shock Tube" --no-logo | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "The packaged solver does not run" }
    if (-not (Get-ChildItem "$try\Fenice\results" -Recurse -Filter "*.vtr")) { throw "The packaged solver wrote no results in its folder" }
    $env:FENICE_EXE = "$try\Fenice\bin\fenice.exe"
    & "$try\Fenice\runtime\python.exe" -c "import sys; import gui.workbench; from gui.modules import discover; from gui.solver import available_cases; bad = [(m.title, m.missing(), m.description) for m in discover() if m.factory is None or m.missing()]; print(bad or 'modules ok'); sys.exit(bool(bad) or not available_cases())"
    if ($LASTEXITCODE -ne 0) { throw "The packaged workbench does not load" }
} finally {
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    Remove-Item -Recurse -Force $try -ErrorAction SilentlyContinue
}
Write-Host ("Package: {0} ({1:N0} MB, unpacked {2:N0} MB)" -f $archive, ((Get-Item $archive).Length / 1MB),
            ((Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB))
