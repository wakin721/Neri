param(
  [Parameter(Mandatory = $true)][string]$ToolkitPath,
  [string]$PythonExecutable = "python"
)

$ErrorActionPreference = "Stop"

$pythonInfo = & $PythonExecutable -I -S -B -c 'import json, sys, sysconfig; print(json.dumps(dict(root=sys.base_prefix, version=list(sys.version_info[:2]), platform=sysconfig.get_platform())))'
if ($LASTEXITCODE -ne 0) { throw "Unable to locate the Windows Python installation." }
$runtime = ConvertFrom-Json -InputObject $pythonInfo
if (($runtime.version -join ".") -ne "3.13" -or $runtime.platform -ne "win-amd64") {
  throw "Lite packaging requires Windows x64 Python 3.13. Found $($runtime.platform) Python $($runtime.version -join '.')."
}
$pythonRoot = $runtime.root

New-Item -ItemType Directory -Path $ToolkitPath | Out-Null
# Keep the portable interpreter and native build files used by optional pip installs.
$runtimeItems = @(
  "python.exe", "pythonw.exe", "python3.dll", "python313.dll", "LICENSE.txt",
  "DLLs", "include", "libs"
)
foreach ($name in $runtimeItems) {
  Copy-Item -LiteralPath (Join-Path $pythonRoot $name) -Destination $ToolkitPath -Recurse
}
Get-ChildItem -LiteralPath $pythonRoot -Filter "vcruntime*.dll" -File |
  Copy-Item -Destination $ToolkitPath

# Only the standard library comes from the base interpreter. Its site-packages
# and Scripts directories can contain the CI test environment or local tools.
$sourceLib = Join-Path $pythonRoot "Lib"
$toolkitLib = Join-Path $ToolkitPath "Lib"
New-Item -ItemType Directory -Path $toolkitLib | Out-Null
$excludedLibItems = @(
  "site-packages", "sitecustomize.py", "usercustomize.py", "__pycache__",
  "test", "idlelib", "turtledemo", "tkinter"
)
Get-ChildItem -LiteralPath $sourceLib |
  Where-Object { $_.Name -notin $excludedLibItems } |
  Copy-Item -Destination $toolkitLib -Recurse

$toolkitPython = Join-Path $ToolkitPath "python.exe"
& $toolkitPython -I -B -m ensurepip
if ($LASTEXITCODE -ne 0) { throw "Could not bootstrap pip in the Lite toolkit." }

$repositoryRoot = Split-Path -Parent $PSScriptRoot
$lock = Join-Path $repositoryRoot "requirements-lite-win-amd64-py313.lock"
& $toolkitPython -I -B -m pip --isolated --disable-pip-version-check install `
  --index-url https://pypi.org/simple --only-binary=:all: --require-hashes --no-compile --no-warn-script-location -r $lock
if ($LASTEXITCODE -ne 0) { throw "Could not install locked Lite runtime dependencies." }
& $toolkitPython -I -B -m pip --isolated --disable-pip-version-check check
if ($LASTEXITCODE -ne 0) { throw "Lite runtime dependencies are inconsistent." }
& $toolkitPython -I -B -m pip --isolated --disable-pip-version-check install --dry-run --no-index --quiet `
  -r (Join-Path $repositoryRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "The Lite lock no longer satisfies requirements.txt." }

# pip is installed now. Drop its bootstrap wheel and bytecode from the copied
# standard library and the ensurepip subprocess before running package checks.
Remove-Item -LiteralPath (Join-Path $toolkitLib "ensurepip") -Recurse -Force
Get-ChildItem -LiteralPath $toolkitLib -Directory -Filter "__pycache__" -Recurse -Force |
  ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }
