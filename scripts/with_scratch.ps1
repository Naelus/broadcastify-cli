[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][ValidateSet("installer", "benchmark")][string]$Kind,
    [Parameter(Mandatory = $true)][scriptblock]$Action
)

# No path or "clean old runs" option: only the calling job's new directory
# is disposable. A killed job must not silently start another pile of stages.
$ErrorActionPreference = "Stop"
$repo = [IO.DirectoryInfo]::new((Join-Path $PSScriptRoot ".."))
$tempRoot = [IO.DirectoryInfo]::new((Join-Path $repo.FullName ".tmp"))
$prefix = "scratch-$($Kind.ToLowerInvariant())-"

function Assert-PlainDirectory([IO.DirectoryInfo]$Directory) {
    for ($item = $Directory; $null -ne $item; $item = $item.Parent) {
        $attributes = [IO.File]::GetAttributes($item.FullName)
        if (-not ($attributes -band [IO.FileAttributes]::Directory) -or
            ($attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Not a plain directory: $($item.FullName)"
        }
    }
}

Assert-PlainDirectory $repo
$tempRoot.Create()
Assert-PlainDirectory $tempRoot
foreach ($previous in $tempRoot.EnumerateFileSystemInfos("$prefix*")) {
    throw "Active or interrupted $Kind job. Review this path before retrying: $($previous.FullName)"
}

$name = $prefix + [guid]::NewGuid().ToString("N").Substring(0, 12)
$work = Join-Path $tempRoot.FullName $name
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
Assert-PlainDirectory ([IO.DirectoryInfo]::new($work))
# Hold an exclusive ownership marker through the job. It is outside the
# packaged application and prevents directory replacement on Windows.
$marker = Join-Path $work ([guid]::NewGuid().ToString("N"))
$owner = [IO.File]::Open($marker, "CreateNew", "Write", "None")
$completed = $false
try {
    & $Action $work
    $completed = $true
}
finally {
    try {
        $root = [IO.DirectoryInfo]::new($work)
        Assert-PlainDirectory $root
        if ($root.Parent.FullName -ne $tempRoot.FullName -or $root.Name -cne $name -or
            -not [IO.File]::Exists($marker)) {
            throw "Scratch ownership changed."
        }
        # Inspect one level at a time; never follow a junction, including
        # on Windows PowerShell 5.1. Leave the entire run for review on doubt.
        $pending = [Collections.Generic.Stack[IO.DirectoryInfo]]::new()
        $pending.Push($root)
        while ($pending.Count) {
            foreach ($child in $pending.Pop().EnumerateFileSystemInfos()) {
                if ($child.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                    throw "Found a link or junction in scratch."
                }
                # Unlike packaging, a one-off probe has no fixed output schema.
                # Stop before removing anything if it wrote state that might
                # be needed for recovery or left a child process using a file.
                if ($Kind -eq "benchmark" -and $child.FullName -ne $marker) {
                    if ($child.Name -match '(^|[._-])(backups?|recovery|snapshots?)([._-]|$)' -or
                        $child.Name -match '^(archives?|library|account-sessions|settings\.json|cookies\.json|\.env(\..*)?)$' -or
                        $child.Name -match '\.(bak|enc|sqlite3?|db)(-(shm|wal|journal))?$') {
                        throw "Found possible library, credential or recovery material."
                    }
                    if ($child -is [IO.FileInfo] -and $child.Extension -in ".dll", ".exe") {
                        # A just-exited CUDA process can leave an image mapped
                        # briefly. An exclusive *read* may succeed even though
                        # Windows still denies deletion. Check without writing
                        # and leave the whole job for review if it stays busy.
                        for ($attempt = 0; ; $attempt++) {
                            try {
                                [IO.File]::Open($child.FullName, "Open", "ReadWrite", "None").Dispose()
                                break
                            }
                            catch {
                                $reason = $_.Exception.GetBaseException()
                                if ($attempt -ge 3 -or ($reason -isnot [IO.IOException] -and
                                    $reason -isnot [UnauthorizedAccessException])) { throw }
                                Start-Sleep -Milliseconds (100 * ($attempt + 1))
                            }
                        }
                    }
                    elseif ($child -is [IO.FileInfo]) {
                        [IO.File]::Open($child.FullName, "Open", "Read", "None").Dispose()
                    }
                }
                if ($child -is [IO.DirectoryInfo]) { $pending.Push($child) }
            }
        }
        $owner.Dispose()
        Remove-Item -LiteralPath $root.FullName -Recurse -Force -ErrorAction Stop
    }
    catch {
        # A published installer must not silently leave another expanded app.
        # If packaging already failed, preserve that error as the primary one.
        $message = "Scratch cleanup incomplete. Review $work before retrying. $($_.Exception.Message)"
        if ($Kind -eq "installer" -and $completed) { throw $message }
        Write-Warning $message
    }
    finally {
        $owner.Dispose()
    }
}
