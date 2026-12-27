"""Ask the installed PowerPoint what a deck.pptx really looks like.

PowerPoint is driven through a PowerShell script (COM automation), so the engine
needs no extra package. One run opens the deck without the repair path, exports
every slide as a PNG, reads each text box's line count and widths, tries an edit
on each text box (never saved), and closes the deck. All of it happens on a copy
in a temporary folder, so a deck.pptx the person has open is never the one edited.

Only a PowerPoint process that this run started is ever closed or killed. If the
person already has PowerPoint open, the deck is opened in that instance without
a window and closed again; the instance itself is left alone. Windows opens every
file a person double-clicks in the PowerPoint that is already running, also when
this run started it. As soon as it holds another document or shows a window it is
the person's: it stays open (`left_open`), and a timeout does not end it either.

Windows gives every caller in a session the same PowerPoint, so runs take turns:
one run finishes, closing the PowerPoint it started, before the next one connects.

No PowerPoint (or not Windows): the result says `skipped` with the reason.
"""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# "Local" = this Windows session, the same reach as the PowerPoint instance callers share.
TURN_MUTEX = r"Local\SlideEngine.PowerPoint"

# ASCII only: Windows PowerShell 5.1 reads a script without a byte order mark as ANSI.
PROBE_SCRIPT = r"""
param(
    [string]$Deck, [string]$OutDir, [string]$Result, [string]$PidFile,
    [int]$Width, [int]$Height, [int]$QuitWaitSeconds
)
$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding $false

function Get-PowerPointIds { @(Get-Process -Name POWERPNT -ErrorAction SilentlyContinue | ForEach-Object { $_.Id }) }
function Save-Result($data) {
    [System.IO.File]::WriteAllText($Result, ($data | ConvertTo-Json -Depth 8 -Compress), $utf8)
}

$out = [ordered]@{
    skipped = $null; error = $null; version = $null; started_by_us = $false; pids = @()
    opened_without_repair = $false; slide_count = 0; slides = @(); left_running = @(); left_open = $false
}
# The run edits a copy: opening a path that a person has open would return their presentation.
$copy = Join-Path (Split-Path -Parent $Result) 'probe_deck.pptx'

function Clear-ComObject($object) {
    try { $null = [System.Runtime.InteropServices.Marshal]::ReleaseComObject($object) } catch { }
}
# Does a person use this PowerPoint? An automated one has no window and holds the copy alone.
# One that does not answer may be showing that person a dialog.
function Test-InUse($app) {
    try {
        if ($app.Visible -ne 0 -or $app.ProtectedViewWindows.Count -gt 0) { return $true }
        foreach ($open in $app.Presentations) { if ($open.FullName -ne $copy) { return $true } }
        return $false
    } catch { return $true }
}
# A cell of a table is measured and edited like a text box, under the name table/row/column.
function Get-Places($slide) {
    foreach ($shape in $slide.Shapes) {
        @{ name = $shape.Name; shape = $shape }
        if ($shape.HasTable) {
            for ($r = 1; $r -le $shape.Table.Rows.Count; $r++) {
                for ($c = 1; $c -le $shape.Table.Columns.Count; $c++) {
                    @{ name = "$($shape.Name)/$r/$c"; shape = $shape.Table.Cell($r, $c).Shape }
                }
            }
        }
    }
}
function Get-Place($slide, $name) {
    $table, $r, $c = $name -split '/'
    if ($c) { $slide.Shapes.Item($table).Table.Cell([int]$r, [int]$c).Shape } else { $slide.Shapes.Item($name) }
}
$born = @{}                         # id -> start time of what this run started: Windows gives the id of an ended process to another one
function Get-StartedProcess {
    @(Get-Process -Name POWERPNT -ErrorAction SilentlyContinue | Where-Object {
        $born.ContainsKey($_.Id) -and ($null -eq $_.StartTime -or $_.StartTime -eq $born[$_.Id]) })
}
function Wait-Exit($ids) {
    $deadline = (Get-Date).AddSeconds($QuitWaitSeconds)
    while ((Get-Date) -lt $deadline -and @(Get-StartedProcess | Where-Object { $ids -contains $_.Id }).Count -gt 0) { Start-Sleep -Milliseconds 250 }
}
$before = Get-PowerPointIds
$app = $null
$pres = $null
$alerts = $null
try {
    Copy-Item -LiteralPath $Deck -Destination $copy
    try {
        $app = New-Object -ComObject PowerPoint.Application
    } catch {
        $out.skipped = 'PowerPoint is not installed or cannot be started: ' + $_.Exception.Message
        Save-Result $out
        exit 0
    }
    # One with a window is a person's, opened between the count above and the connection.
    $out.started_by_us = ($before.Count -eq 0 -and $app.Visible -eq 0)
    $mine = @(Get-PowerPointIds | Where-Object { $before -notcontains $_ })
    if (-not $out.started_by_us) { $mine = @() }
    $out.pids = $mine
    foreach ($process in @(Get-Process -Name POWERPNT -ErrorAction SilentlyContinue)) {
        if ($mine -contains $process.Id) { $born[$process.Id] = $process.StartTime }
    }
    [System.IO.File]::WriteAllText($PidFile, ($mine -join ','), $utf8)
    $out.version = [string]$app.Version + ' build ' + [string]$app.Build
    if ($out.started_by_us) {
        $alerts = $app.DisplayAlerts
        $app.DisplayAlerts = 1                              # ppAlertsNone: no dialog can block the run
    }

    # ReadOnly = true, Untitled = false, WithWindow = false, OpenAndRepair = false:
    # a file that needs repair raises an error here instead of being repaired quietly.
    $pres = $app.Presentations.Open2007($copy, -1, 0, 0, 0)
    $out.opened_without_repair = $true
    $out.slide_count = $pres.Slides.Count

    $slides = @()
    foreach ($slide in $pres.Slides) {
        $png = Join-Path $OutDir ('slide_{0:D2}.png' -f $slide.SlideIndex)
        $slide.Export($png, 'PNG', $Width, $Height)
        $shapes = @()
        foreach ($place in Get-Places $slide) {
            $shape = $place.shape
            $item = [ordered]@{
                name = $place.name; type = [int]$shape.Type
                left = [double]$shape.Left; top = [double]$shape.Top
                width = [double]$shape.Width; height = [double]$shape.Height
                has_text = $false
            }
            if ($shape.HasTextFrame -and $shape.TextFrame2.HasText) {
                $range = $shape.TextFrame2.TextRange
                $item.has_text = $true
                $item.text = [string]$range.Text
                $item.line_count = [int]$range.Lines().Count
                $item.paragraph_count = [int]$range.Paragraphs().Count
                $item.bound_left = [double]$range.BoundLeft
                $item.bound_top = [double]$range.BoundTop
                $item.bound_width = [double]$range.BoundWidth
                $item.bound_height = [double]$range.BoundHeight
                $item.word_wrap = [int]$shape.TextFrame2.WordWrap
                $item.auto_size = [int]$shape.TextFrame2.AutoSize
                $lines = @()
                for ($i = 1; $i -le $item.line_count; $i++) {
                    $line = $range.Lines($i, 1)
                    $lines += [ordered]@{
                        text = [string]$line.Text
                        left = [double]$line.BoundLeft; top = [double]$line.BoundTop
                        width = [double]$line.BoundWidth; height = [double]$line.BoundHeight
                    }
                }
                $item.lines = $lines
            }
            $shapes += $item
        }
        $slides += [ordered]@{ index = $slide.SlideIndex; png = $png; shapes = $shapes }
    }

    # Edit probe, after every measurement: type into each text box and read it back.
    # The deck was opened read-only and is closed without saving.
    $marker = ' [edit probe]'
    for ($s = 0; $s -lt $slides.Count; $s++) {
        $slide = $pres.Slides.Item($slides[$s].index)
        foreach ($item in $slides[$s].shapes) {
            if (-not $item.has_text) { continue }
            $null = (Get-Place $slide $item.name).TextFrame2.TextRange.InsertAfter($marker)
            $item.editable = ([string](Get-Place $slide $item.name).TextFrame2.TextRange.Text).EndsWith($marker)
        }
    }
    $out.slides = $slides
} catch {
    $out.error = $_.Exception.Message
} finally {
    if ($pres -ne $null) {
        try { $pres.Saved = -1; $pres.Close() } catch { }
        Clear-ComObject $pres
    }
    if ($app -ne $null) {
        if ($out.started_by_us) {
            if (Test-InUse $app) {
                $out.left_open = $true
                [System.IO.File]::WriteAllText($PidFile, '', $utf8)      # from here on it is not ours to end
                try { $app.DisplayAlerts = $alerts } catch { }
            } else {
                try { $app.Quit() } catch { }
            }
        }
        Clear-ComObject $app
    }
    [System.GC]::Collect()
    [System.GC]::WaitForPendingFinalizers()
    if ($out.started_by_us -and -not $out.left_open) {
        Wait-Exit $out.pids
        $stopped = @()
        foreach ($process in Get-StartedProcess) {
            if ($process.MainWindowHandle -ne 0) { $out.left_open = $true; continue }     # a person opened it meanwhile
            if ($null -eq $process.StartTime) { continue }                                # not certain that it is ours
            try { Stop-Process -Id $process.Id -Force } catch { }
            $stopped += $process.Id
        }
        Wait-Exit $stopped                                  # an ended process takes a moment to close
        $out.left_running = @(Get-StartedProcess | Where-Object { $_.MainWindowHandle -eq 0 } | ForEach-Object { $_.Id })
        if ($out.left_running.Count -eq 0) { [System.IO.File]::WriteAllText($PidFile, '', $utf8) }
    }
    Save-Result $out
}
"""


@contextmanager
def _powerpoint_turn() -> Iterator[None]:
    """Hold the session's one turn at PowerPoint; wait for whichever run has it now.

    The wait has no limit of its own: a run holds its turn no longer than its own timeout and
    cleanup, and Windows passes the turn on when the process holding it dies.
    """
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.ReleaseMutex.argtypes = kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    acquired, abandoned, still_waiting = 0x0, 0x80, 0x102      # WAIT_OBJECT_0, WAIT_ABANDONED, WAIT_TIMEOUT
    mutex = kernel32.CreateMutexW(None, False, TURN_MUTEX)
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # One second at a time, so Ctrl+C still works while waiting.
        while (state := kernel32.WaitForSingleObject(mutex, 1000)) == still_waiting:
            pass
        if state not in (acquired, abandoned):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            kernel32.ReleaseMutex(mutex)
    finally:
        kernel32.CloseHandle(mutex)


def _end_started_powerpoint(pid_file: Path, powershell: str, wait_seconds: float) -> tuple[list[int], list[int], list[int]]:
    """After a timeout: (processes that ended, processes left open, processes that did not end). Only those the probe
    recorded as its own are ended, and of these only one without a window: a window means that a person works in it.
    A process that started after the record was written is another one that got the same id; it is not touched.

    Waits until they are gone, so the next run does not connect to one that is closing.
    """
    ended, left, running = [], [], []
    if not pid_file.is_file():
        return ended, left, running
    recorded = pid_file.read_text(encoding="utf-8").split(",")
    # Windows file time: units of 100 ns since 1601.
    written = pid_file.stat().st_mtime_ns // 100 + 116_444_736_000_000_000
    for pid in (int(part) for part in recorded if part.strip().isdigit()):
        done = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command",
             f"$p = Get-Process -Id {pid} -ErrorAction SilentlyContinue; "
             f"if ($p -and $p.StartTime -and $p.StartTime.ToFileTimeUtc() -gt {written}) {{ $p = $null }}; "
             "if ($p -and $p.MainWindowHandle -ne 0) { 'in use' } elseif ($p) { "
             "if ($p.StartTime) { Stop-Process -InputObject $p -Force }; "
             f"if (-not $p.WaitForExit({int(wait_seconds * 1000)})) {{ 'still running' }} }}"],
            capture_output=True, text=True, check=False)
        (left if "in use" in done.stdout else running if "still running" in done.stdout else ended).append(pid)
    return ended, left, running


def probe_deck(pptx_path: Path, image_dir: Path, width: int, height: int,
               timeout_seconds: float, quit_wait_seconds: float) -> dict[str, Any]:
    """Open `pptx_path` in PowerPoint; export slide PNGs into `image_dir`; return what it reports.

    Runs in other processes wait their turn; `timeout_seconds` starts when this run gets it.
    The returned dict always has `skipped` (None or the reason) and `error` (None or the message). `left_open` is true
    when the PowerPoint this run started was not closed, because a person had opened something in it.
    """
    powershell = shutil.which("powershell")
    if sys.platform != "win32" or powershell is None:
        return {"skipped": "PowerPoint automation needs Windows with PowerShell", "error": None}
    pptx_path = Path(pptx_path).resolve()
    image_dir = Path(image_dir).resolve()
    image_dir.mkdir(parents=True, exist_ok=True)
    with _powerpoint_turn(), tempfile.TemporaryDirectory(
            prefix="slideengine_ppt_", ignore_cleanup_errors=True) as work:      # one left open still holds the copy
        script = Path(work, "probe.ps1")
        result = Path(work, "result.json")
        pid_file = Path(work, "pids.txt")
        script.write_text(PROBE_SCRIPT, encoding="ascii")
        command = [
            powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script),
            "-Deck", str(pptx_path), "-OutDir", str(image_dir), "-Result", str(result), "-PidFile", str(pid_file),
            "-Width", str(width), "-Height", str(height), "-QuitWaitSeconds", str(int(quit_wait_seconds)),
        ]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds, check=False)
        except subprocess.TimeoutExpired:
            ended, left, running = _end_started_powerpoint(pid_file, powershell, quit_wait_seconds)
            return {
                "skipped": None,
                "error": f"PowerPoint did not finish within {timeout_seconds:.0f} s "
                         f"(ended the PowerPoint processes this run started: {ended or 'none'}"
                         + (f"; left open, because a person is using it: {left})" if left else ")"),
                "left_open": bool(left), "left_running": running,
            }
        if not result.is_file():
            return {"skipped": None,
                    "error": f"PowerPoint probe wrote no result (exit {done.returncode}): {done.stderr.strip()[:500]}"}
        return json.loads(result.read_text(encoding="utf-8"))
