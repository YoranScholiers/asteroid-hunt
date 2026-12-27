"""Tables that are read again and again (2026-12-23): each file is parsed once and remembered until it changes.

The dashboard's Overview re-read ~400 tables every 10 s, which got slower with every new run. The files stay the only
record; nothing is written here. All repeated reads for the dashboard go through this module, so a small database
(e.g. SQLite) could take its place later without touching the callers.
"""
import threading
from collections import OrderedDict
from pathlib import Path

MAX_TABLES = 2000            # per process, least recently used ones go first

_lock = threading.Lock()
_store = OrderedDict()       # (path, kind) -> (stamp, value)
_busy = {}                   # (path, kind) -> lock, so two requests never parse the same file at the same time


def stamp(path):
    """Changes when a file is rewritten or replaced."""
    st = Path(path).stat()
    return st.st_ino, st.st_mtime_ns, st.st_size


def cached(path, kind, make):
    """make(path), remembered until the file changes. The value is shared: callers must not modify it."""
    key = (str(path), kind)
    with _lock:
        busy = _busy.setdefault(key, threading.Lock())
    with busy:
        now = stamp(path)         # taken before reading: a file replaced meanwhile is read again next time
        with _lock:
            hit = _store.get(key)
            if hit and hit[0] == now:
                _store.move_to_end(key)
                return hit[1]
        value = make(path)
        with _lock:
            _store[key] = (now, value)
            _store.move_to_end(key)
            while len(_store) > MAX_TABLES:
                _busy.pop(_store.popitem(last=False)[0], None)
        return value


def _read(path):
    from astropy.table import Table
    return Table.read(path)


def table(path):
    """The astropy Table of a file, shared: read only."""
    return cached(path, "table", _read)
