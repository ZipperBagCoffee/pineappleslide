"""One process at a time in a folder.

Two commands that worked in one folder at once would write into one record, and could take back each other's moves, for each would find the other's
notes and take them for those of a run that was killed (output.mend). So whoever makes or writes a report there holds a lock from beginning to end. The
operating system lets go of it when the process ends, however it ends. The file that is locked lies in the folder itself, where everybody finds the same.
It stays empty, for on Windows nobody can copy a file whose bytes are locked, and only an empty one is removed: one of that name that says anything is somebody's own.
"""

from __future__ import annotations

import errno
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from ..specs import SpecError

NAME = ".slideengine.lock"
BUSY = "Another command is making or writing a report in {} right now. Run this one again when it has ended, or choose another folder with --out; nothing is lost."
PATIENCE = 3                                # seconds: Windows lets go of what a program held a moment after it has ended
_MINE: set[tuple[str, int]] = set()         # the folders a thread of this process holds already


@contextmanager
def alone(folder: Path, wait: float = PATIENCE) -> Iterator[None]:
    """Nobody else makes or writes a report in this folder inside of it. Where somebody does, this one ends and says so. The folder is there inside, and is
    gone again when it was not there before and nothing was put into it."""
    folder = Path(folder).absolute()
    new = [place for place in (folder, *folder.parents) if not place.exists()]
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SpecError(f"{folder.as_posix()} cannot be written: {error}") from None
    folder = folder.resolve()
    key = os.path.normcase(str(folder)), threading.get_ident()
    if key in _MINE:
        yield
        return
    path = folder / NAME
    handle = _taken(path, time.monotonic() + wait)
    _MINE.add(key)
    try:
        yield
    finally:
        _MINE.discard(key)
        _let_go(handle, path)
        with suppress(OSError):                             # it holds a report, or somebody else has begun there
            for place in new:
                place.rmdir()


def _taken(path: Path, until: float) -> int:
    while True:
        try:
            if (handle := _locked(path)) is not None:
                return handle
            problem = BUSY.format(path.parent.as_posix())
        except OSError as error:                            # on Windows also for a moment, while the file is being removed
            problem = f"{path.parent.as_posix()} cannot be written: {error}"
        if time.monotonic() >= until:
            raise SpecError(problem)
        time.sleep(0.2)


def _locked(path: Path) -> int | None:
    """The open file, locked for this process, or None when another one has it. A file system that knows no locks lets everybody in, as before there were any."""
    handle = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)       # in a shared folder also for others
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            os.close(handle)
            return None
    if os.name == "nt" or path.exists() and os.fstat(handle).st_ino == path.stat().st_ino:        # else it was removed between opening and locking
        return handle
    os.close(handle)
    return None


def _let_go(handle: int, path: Path) -> None:
    ours = os.fstat(handle).st_size == 0
    if ours and os.name != "nt":
        path.unlink(missing_ok=True)                        # while it is still locked, so that nobody locks a file that is gone
    os.close(handle)
    if ours and os.name == "nt":
        try:
            path.unlink(missing_ok=True)                    # fails when the next one has opened it, and then it is theirs
        except OSError:
            pass
