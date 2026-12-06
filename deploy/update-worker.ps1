# WarriorIQ - bring this PC's analysis worker up to the code on GitHub main.
# Run by double-clicking update-worker.bat in the worker's folder.
#
# Why: the website refuses a worker whose analysis code differs from its own
# (core/build_info.analysis_fingerprint). On 2026-10-14 the website was
# updated, `git pull` ran in a different folder from the one the worker ran
# from, and fights sat refused for twenty minutes. This updates the folder the
# worker actually runs from, in one step:
#   1. stops the workers running now (the start-worker.bat window and any
#      python worker.py), so no old code keeps asking for fights;
#   2. downloads main from GitHub into a temporary folder;
#   3. replaces core/ whole - a leftover file in it changes the fingerprint -
#      keeping the previous one as core_previous; copies app, tools, deploy,
#      models and the top-level scripts over the rest;
#   4. prints the new fingerprint and starts the worker again.
# .env, .venv, outputs and downloaded model weights are never touched.
#
# A folder that is a Git copy is updated with Git instead (2026-10-20): copying
# files over a Git copy left it half on one version and half on another, Git
# then refused to update it, and the website refused the worker for an hour.
# Changed files are put aside with `git stash`, never deleted.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "No .venv in $root - run this from the folder the worker runs from."
}

Write-Host 'Stopping the workers running now...'
Get-CimInstance Win32_Process -Filter "Name = 'cmd.exe'" |
    Where-Object { $_.CommandLine -like '*start-worker.bat*' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like '*worker.py*' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
$service = Get-ScheduledTask -TaskName 'WarriorIQ Analysis Worker' -ErrorAction SilentlyContinue
if ($service) {
    try { Stop-ScheduledTask -TaskName 'WarriorIQ Analysis Worker' } catch { Write-Host 'Could not stop the background worker (run as administrator to stop it); it restarts on the new code by itself.' }
}

if (Test-Path (Join-Path $root '.git')) {
    Write-Host 'This folder is a Git copy: updating it with Git...'
    git -C $root fetch --quiet origin main
    if ($LASTEXITCODE -ne 0) { throw 'git fetch failed - is this PC online and signed in to GitHub?' }
    if (git -C $root status --porcelain --untracked-files=no) {
        git -C $root stash push --quiet -m "update-worker $(Get-Date -Format s)"
        if ($LASTEXITCODE -ne 0) { throw 'git stash failed - nothing was changed.' }
        Write-Host 'Files changed in this folder were put aside with git stash (see: git stash list).'
    }
    # The worker copies new core files from the website by itself
    # (worker.py _sync_analysis_code), so a file GitHub main has just added can
    # already be here, untracked - and git then refuses to merge (2026-12-06:
    # core/bounces.py and core/referrals.py). Those copies are the same code;
    # move them aside, never delete them, and let git put main's in place.
    $incoming = @(git -C $root ls-tree -r --name-only origin/main)
    $untracked = @(git -C $root ls-files --others --exclude-standard)
    $clashing = @($untracked | Where-Object { $incoming -contains $_ })
    if ($clashing.Count -gt 0) {
        $aside = Join-Path $root ("logs\update-moved-aside-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
        foreach ($file in $clashing) {
            $target = Join-Path $aside $file
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
            Move-Item -LiteralPath (Join-Path $root $file) -Destination $target -Force
        }
        Write-Host "Moved $($clashing.Count) file(s) the worker had already copied to $aside, so GitHub's copy can go in."
    }
    git -C $root merge --ff-only --quiet origin/main
    if ($LASTEXITCODE -ne 0) { throw 'git could not move this folder to GitHub main - send the lines above to whoever maintains WarriorIQ.' }
    $commit = git -C $root rev-parse --short HEAD
} else {
    Write-Host 'Downloading the latest code from GitHub...'
    $source = Join-Path $env:TEMP 'warrioriq_main'
    if (Test-Path $source) { Remove-Item $source -Recurse -Force }
    git clone --quiet --depth 1 --branch main https://github.com/stavroutheo50/WarriorIQ.git $source
    if ($LASTEXITCODE -ne 0) { throw 'git clone failed - is Git installed and signed in to GitHub?' }

    Write-Host 'Copying it into this folder...'
    $previous = Join-Path $root 'core_previous'
    if (Test-Path $previous) { Remove-Item $previous -Recurse -Force }
    if (Test-Path (Join-Path $root 'core')) { Rename-Item (Join-Path $root 'core') 'core_previous' }
    # robocopy exit codes below 8 mean success.
    robocopy (Join-Path $source 'core') (Join-Path $root 'core') /MIR /NJH /NJS /NFL /NDL | Out-Null
    if ($LASTEXITCODE -ge 8) { throw 'Copying core failed.' }
    foreach ($folder in 'app', 'tools', 'deploy', 'models') {
        robocopy (Join-Path $source $folder) (Join-Path $root $folder) /E /NJH /NJS /NFL /NDL | Out-Null
        if ($LASTEXITCODE -ge 8) { throw "Copying $folder failed." }
    }
    robocopy $source $root *.py *.bat requirements*.txt /XF update-worker.bat /NJH /NJS /NFL /NDL | Out-Null
    if ($LASTEXITCODE -ge 8) { throw 'Copying the top-level files failed.' }

    $commit = git -C $source rev-parse --short HEAD
}
$fingerprint = & $python -c "from core.build_info import analysis_fingerprint as f; print(f())"
Write-Host ''
Write-Host "Worker updated to GitHub main $commit (code fingerprint $fingerprint)."
Write-Host 'The website must be deployed from the same commit, or it will refuse this worker.'

if ($service) {
    Start-ScheduledTask -TaskName 'WarriorIQ Analysis Worker'
    Write-Host 'The background worker has been restarted.'
} else {
    Start-Process (Join-Path $root 'start-worker.bat') -WorkingDirectory $root
    Write-Host 'The worker window has been started.'
}
