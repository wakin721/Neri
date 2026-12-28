// Included in the self-contained installer. It runs after Flutter has closed,
// so no interpreter from the old installation is needed to repair it.
const windowsRuntimeUpdateFunctions = r'''
function Assert-RuntimeTree([string]$Root) {
    # Never recurse through a junction, including when discarding the backup.
    $Pending = New-Object 'System.Collections.Generic.Stack[System.IO.DirectoryInfo]'
    $Pending.Push([System.IO.DirectoryInfo]::new($Root))
    while ($Pending.Count) {
        $Directory = $Pending.Pop()
        foreach ($Entry in $Directory.EnumerateFileSystemInfos()) {
            if ($Entry.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "运行库包含重解析点，已取消更新：$($Entry.FullName)"
            }
            if ($Entry -is [IO.DirectoryInfo]) { $Pending.Push($Entry) }
        }
    }
}

function Assert-FullRuntime([string]$Root) {
    foreach ($Relative in @('python.exe', 'python313.dll', 'DLLs\_asyncio.pyd',
                            'Lib\os.py', 'Lib\site-packages\uvicorn\__init__.py')) {
        if (-not [IO.File]::Exists((Join-Path $Root $Relative))) {
            throw "更新包的 Python 运行库不完整，缺少 $Relative"
        }
    }
    foreach ($File in [IO.Directory]::EnumerateFiles($Root)) {
        if ([IO.Path]::GetFileName($File) -match '^(python(\d+)?\.(zip|_pth)|.+\.pyd|pyvenv\.cfg)$') {
            throw "更新包包含冲突的嵌入式 Python 文件：$File"
        }
    }
    $Version = [Diagnostics.FileVersionInfo]::GetVersionInfo((Join-Path $Root 'python313.dll')).FileVersion
    foreach ($Relative in @('python.exe','DLLs\_asyncio.pyd')) {
        $File = Join-Path $Root $Relative
        if (-not $Version -or [Diagnostics.FileVersionInfo]::GetVersionInfo($File).FileVersion -ne $Version) {
            throw "更新包 Python 版本不匹配：$Relative"
        }
    }
}

function Get-PackageKey([string]$Name) {
    # A distribution may change version, native extension suffix or .libs name.
    $Name = $Name -replace '-[0-9][^\\]*\.(dist|egg)-info$', ''
    $Name = $Name -replace '(\.cp\d+[^.]*)?\.(pyd|py|libs)$', ''
    $Key = ($Name -replace '[-_.]+', '_').ToLowerInvariant()
    if ($Key -match '^opencv_(contrib_)?python(_headless)?$') { return 'cv2' }
    return $Key
}

function Move-RuntimeExtras($State, [string]$Relative) {
    $Source = Join-Path $State.Backup $Relative
    if (-not [IO.Directory]::Exists($Source)) { return }
    $Destination = Join-Path $State.Staged $Relative
    [void][IO.Directory]::CreateDirectory($Destination)
    $Bundled = @{}
    foreach ($Item in Get-ChildItem -LiteralPath $Destination -Force) {
        $Bundled[(Get-PackageKey $Item.Name)] = $true
    }
    foreach ($Item in Get-ChildItem -LiteralPath $Source -Force) {
        if ($Item.Name -match '^(__pycache__|[~.])') { continue }
        if ($Bundled.ContainsKey((Get-PackageKey $Item.Name))) {
            # Independent distributions can share a namespace (e.g. protobuf
            # and a user-installed google.cloud). Never merge package bodies.
            $Incoming = Join-Path $Destination $Item.Name
            if ($Item.PSIsContainer -and [IO.Directory]::Exists($Incoming) -and
                ($Relative -match '^share(\\|$)' -or
                 ($Relative -eq 'Lib\site-packages' -and $Item.Name -in @('google', 'backports', 'mpl_toolkits')))) {
                Move-RuntimeExtras $State (Join-Path $Relative $Item.Name)
            }
            continue
        }
        # Keep installed .pth and editable .egg-link metadata. They are
        # distinct from the embedded interpreter's root python313._pth.
        if ($Item.Name -match '\.(pyc|pyo)$') { continue }
        Move-RuntimeExtra $State $Source $Destination $Item.Name
    }
}

function Move-RuntimeExtra($State, [string]$Source, [string]$Destination, [string]$Name) {
    $From = Get-SafeDirectChildPath $Source $Name
    $To = Get-SafeDirectChildPath $Destination $Name
    if (-not (Test-Path -LiteralPath $From)) { return }
    if (Test-Path -LiteralPath $To) { throw "可选组件与随包文件冲突：$Name" }
    Move-FileSystemEntry $From $To
    [void]$State.Moves.Add(@{From=$From; To=$To})
}

function Install-FullRuntime($State, [string]$Source) {
    Write-UpdateLog '正在检查完整 Python 运行库'
    Assert-RuntimeTree $Source
    Assert-FullRuntime $Source
    foreach ($Name in @('video_trt', 'dinov3_trt')) {
        if (Test-Path -LiteralPath (Join-Path $Source $Name)) {
            throw "更新包不应包含本机 TensorRT 引擎目录：$Name"
        }
    }
    if (Test-Path -LiteralPath $State.Live) {
        Assert-RuntimeTree $State.Live
        # A watcher may still be closing after the GUI has exited. Never kill
        # an unrelated Python, or swap a runtime in use by a pip worker.
        $Deadline = [DateTime]::UtcNow.AddSeconds(15)
        do {
            $Busy = @(Get-Process -Name python, pythonw -ErrorAction SilentlyContinue |
                Where-Object { $_.Path -and [IO.Path]::GetDirectoryName($_.Path) -eq $State.Live })
            if (-not $Busy.Count) { break }
            if ([DateTime]::UtcNow -ge $Deadline) {
                throw 'Python 运行库仍被占用，请等待其他 Neri 窗口或组件安装任务退出后重试。'
            }
            Start-Sleep -Milliseconds 250
        } while ($true)
    }
    # The download directory can be on another volume. Only rename siblings
    # during activation and rollback, never copy over a live interpreter.
    if ([IO.Path]::GetPathRoot($Source) -eq [IO.Path]::GetPathRoot($State.Live)) {
        [IO.Directory]::Move($Source, $State.Staged)
    } else {
        Copy-Item -LiteralPath $Source -Destination $State.Staged -Recurse -Force
    }
    if (Test-Path -LiteralPath $State.Live) {
        [IO.Directory]::Move($State.Live, $State.Backup)
        $State.Saved = $true
        foreach ($Name in @('video_trt','dinov3_trt','7z.exe','7z.dll')) {
            if (Test-Path -LiteralPath (Join-Path $State.Staged $Name)) { continue }
            Move-RuntimeExtra $State $State.Backup $State.Staged $Name
        }
        Move-RuntimeExtras $State 'Lib\site-packages'
        Move-RuntimeExtras $State 'Scripts'
        Move-RuntimeExtras $State 'share'
        Write-UpdateLog "已迁移 $($State.Moves.Count) 个可选组件及附属文件"
    }
    [IO.Directory]::Move($State.Staged, $State.Live)
    $State.Activated = $true
    Write-UpdateLog '已整体切换 Python 运行库，正在验证事件循环和依赖'
    Invoke-PythonRuntimeProbe (Join-Path $State.Live 'python.exe') $InstallRoot -FullRuntime
    Write-UpdateLog 'Python 运行库验证通过'
}

function Copy-ApplicationFiles($State, [IO.DirectoryInfo]$Source, [string]$Relative) {
    foreach ($Entry in $Source.EnumerateFileSystemInfos()) {
        $Path = $Relative + $Entry.Name
        if ($Path -match '^(temp|logs|repair-backups|toolkit|\.neri-[^\\]*)(\\|$)' -or
            $Path -match '^res\\(model_cls|dinov2|dinov3)(\\|$)' -or
            ($Path -match '^res\\model\\' -and $Path -notmatch '^res\\model\\((detect|cls)(\\bundled(\\.*)?)?|tracker\.yaml)$')) {
            continue
        }
        $Target = [IO.Path]::Combine($InstallRoot, $Path)
        if (($Entry.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            ((Test-Path -LiteralPath $Target) -and
             ([IO.File]::GetAttributes($Target) -band [IO.FileAttributes]::ReparsePoint))) {
            throw "程序文件包含重解析点，拒绝覆盖：$Path"
        }
        if ($Entry -is [IO.DirectoryInfo]) {
            if (-not [IO.Directory]::Exists($Target)) {
                [void][IO.Directory]::CreateDirectory($Target)
                [void]$State.CreatedFolders.Add($Target)
            }
            Copy-ApplicationFiles $State $Entry ($Path + '\')
            continue
        }
        $Previous = $null
        if ([IO.File]::Exists($Target)) {
            $Previous = [IO.Path]::Combine($State.AppBackup, $Path)
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Previous))
            [IO.File]::Move($Target, $Previous)
        }
        [void]$State.Files.Add(@{Target=$Target; Previous=$Previous})
        [IO.File]::Copy($Entry.FullName, $Target)
    }
}

function Undo-ApplicationFiles($State) {
    $Failures = @()
    for ($i = $State.Files.Count - 1; $i -ge 0; $i--) {
        $File = $State.Files[$i]
        try {
            if ([IO.File]::Exists($File.Target)) { [IO.File]::Delete($File.Target) }
            if ($File.Previous) { [IO.File]::Move($File.Previous, $File.Target) }
        } catch {
            $Failures += $File.Target
            Write-UpdateLog "还原文件失败 $($File.Target)：$($_.Exception.Message)"
        }
    }
    for ($i = $State.CreatedFolders.Count - 1; $i -ge 0; $i--) {
        # Remove only empty directories created by this installer.
        try { [IO.Directory]::Delete($State.CreatedFolders[$i], $false) } catch {}
    }
    if ($Failures.Count) { throw "有 $($Failures.Count) 个程序文件未能还原" }
    Clear-RuntimeDirectory $State.AppBackup
}

function Undo-FullRuntime($State) {
    if ($State.Activated) {
        [IO.Directory]::Move($State.Live, $State.Staged)
    }
    $Failures = @()
    for ($i = $State.Moves.Count - 1; $i -ge 0; $i--) {
        $Move = $State.Moves[$i]
        try {
            Move-FileSystemEntry $Move.To $Move.From
        } catch {
            $Failures += $Move
            Write-UpdateLog "还原可选组件失败 $($Move.To)：$($_.Exception.Message)"
        }
    }
    # Even if an optional DLL is locked, restore the interpreter first.
    if ($State.Saved) {
        [IO.Directory]::Move($State.Backup, $State.Live)
    }
    foreach ($Move in $Failures) {
        $Restored = $State.Live + $Move.From.Substring($State.Backup.Length)
        Move-FileSystemEntry $Move.To $Restored
    }
    Write-UpdateLog '故障恢复完成：已保留原 Python 运行库与可选组件'
    Clear-RuntimeDirectory $State.Staged
}

function Clear-RuntimeDirectory([string]$Directory) {
    try {
        if ([IO.Directory]::Exists($Directory)) {
            [void](Assert-NoReparseSegments $InstallRoot ([IO.Path]::GetFileName($Directory)) '运行库临时目录')
            Assert-RuntimeTree $Directory
            [IO.Directory]::Delete($Directory, $true)
        }
    } catch {
        Write-UpdateLog "未能清理运行库临时目录，已保留 $Directory：$($_.Exception.Message)"
    }
}
''';
