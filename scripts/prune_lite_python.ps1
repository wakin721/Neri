param(
    [Parameter(Mandatory = $true)][string]$ToolkitPath
)

$ErrorActionPreference = "Stop"

$sitePackages = Join-Path $ToolkitPath "Lib\site-packages"
if (-not (Test-Path -LiteralPath $sitePackages -PathType Container)) {
    throw "Python site-packages directory is missing: $sitePackages"
}

$exactArtifacts = @(
    "torch",
    "torch.libs",
    "torchvision",
    "torchvision.libs",
    "torchaudio",
    "torchaudio.lib",
    "torchaudio.libs",
    "functorch",
    "torchgen",
    "sympy",
    "mpmath",
    "networkx",
    "pytest",
    "_pytest",
    "pluggy",
    "iniconfig",
    "httpx",
    "httpcore"
)
$metadataPatterns = @(
    "torch-*.dist-info",
    "torchvision-*.dist-info",
    "torchaudio-*.dist-info",
    "sympy-*.dist-info",
    "mpmath-*.dist-info",
    "networkx-*.dist-info",
    "pytest-*.dist-info",
    "pluggy-*.dist-info",
    "iniconfig-*.dist-info",
    "httpx-*.dist-info",
    "httpcore-*.dist-info"
)
$stdlibDirs = @(
    "Lib\test",
    "Lib\idlelib",
    "Lib\turtledemo",
    "Lib\tkinter",
    "Lib\ensurepip",
    "tcl"
)

foreach ($name in $exactArtifacts) {
    $path = Join-Path $sitePackages $name
    if (Test-Path -LiteralPath $path) {
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}

foreach ($pattern in $metadataPatterns) {
    Get-ChildItem -LiteralPath $sitePackages -Force |
        Where-Object { $_.Name -like $pattern } |
        ForEach-Object {
            Remove-Item -LiteralPath $_.FullName -Recurse -Force
        }
}

foreach ($relDir in $stdlibDirs) {
    $path = Join-Path $ToolkitPath $relDir
    if (Test-Path -LiteralPath $path) {
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}

$remaining = @()
foreach ($item in Get-ChildItem -LiteralPath $sitePackages -Force) {
    if ($exactArtifacts -contains $item.Name) {
        $remaining += $item
        continue
    }
    foreach ($pattern in $metadataPatterns) {
        if ($item.Name -like $pattern) {
            $remaining += $item
            break
        }
    }
}

foreach ($relDir in $stdlibDirs) {
    $path = Join-Path $ToolkitPath $relDir
    if (Test-Path -LiteralPath $path) {
        $remaining += $relDir
    }
}

if ($remaining.Count -gt 0) {
    $names = ($remaining | ForEach-Object { if ($_ -is [string]) { $_ } else { $_.Name } }) -join ", "
    throw "Pruned artifacts remain in lite toolkit: $names"
}
