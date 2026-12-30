"""Result bundles (user, 2026-12-15: "the clients need to work and feed the results back to the NAS").

A worker that finished a search zips the run folder's RESULTS (never the images) and uploads it to the work server;
the home PC collects the bundles from the server into its own runs/ folder, so linking, follow-up and the site see
every machine's work. Standard library only (used by the server image too).

What goes in: the run folder's top-level result files and cands/ (per-candidate tracks and stamps), by extension.
What never goes in: images, views/ (private pictures), log files, anything outside the run folder, links.
Both ends check a bundle the same way (check()): plain names only, fixed extensions, size and count limits.
"""
import io
import json
import re
import shutil
import time
import zipfile
from pathlib import Path

EXTS = {".json", ".ecsv", ".csv", ".png", ".npz", ".html"}
SUBDIRS = {"cands"}
MAX_FILES = 3000
MAX_BYTES = 100 * 1024 * 1024          # uncompressed total; a typical search is 5-60 MB
NAME = re.compile(r"^(?:(?:cands)/)?[A-Za-z0-9][A-Za-z0-9_.+-]{0,120}$")
RUN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,120}$")


class BadBundle(ValueError):
    pass


FLAGS = {"ARCHIVED"}                   # marker files without extension (an archived run must stay archived)


def finished(run_dir):
    """A search that ran to the end: run.json with its finish time, or (older runs, before 2026-12-15, which have no
    finish time) run.json plus candidates.ecsv (user, 2026-12-18: such runs were searched again and overwritten).
    A search that was cut off still has the 'incomplete' run.json from its start, whatever else is there."""
    d = Path(run_dir)
    try:
        info = json.loads((d / "run.json").read_text())
    except (OSError, ValueError):
        return False
    return info.get("status") != "incomplete" and (bool(info.get("finished")) or (d / "candidates.ecsv").exists())


def set_aside(run_dir, why):
    """Move a run folder to runs_superseded/<date>_<why>/ (never deleted). Returns the new place."""
    d = Path(run_dir)
    dest = d.parent.parent / "runs_superseded" / f"{time.strftime('%Y-%m-%d')}_{why}" / d.name
    if dest.exists():
        dest = dest.with_name(f"{d.name}_{time.strftime('%H%M%S')}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    d.rename(dest)
    return dest


def _wanted(rel):
    p = Path(rel)
    if rel in FLAGS:
        return True
    return (NAME.match(rel) is not None and p.suffix in EXTS and ".." not in rel
            and (len(p.parts) == 1 or p.parts[0] in SUBDIRS))


def make(run_dir):
    """Zip the results of one run folder. Returns bytes."""
    run_dir = Path(run_dir)
    if not RUN.match(run_dir.name) or not finished(run_dir):
        raise BadBundle(f"not a finished run folder: {run_dir.name}")
    files = []
    for p in sorted(run_dir.iterdir()):
        if p.is_symlink():
            continue
        if p.is_file() and _wanted(p.name):
            files.append((p.name, p))
        elif p.is_dir() and p.name in SUBDIRS:
            files += [(f"{p.name}/{q.name}", q) for q in sorted(p.iterdir())
                      if q.is_file() and not q.is_symlink() and _wanted(f"{p.name}/{q.name}")]
    if len(files) > MAX_FILES or sum(q.stat().st_size for _, q in files) > MAX_BYTES:
        raise BadBundle("run folder too large for a bundle")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("RUN", run_dir.name)
        for rel, q in files:
            z.write(q, rel)
    return buf.getvalue()


def check(data_or_file):
    """Validate a bundle (bytes or a file path). Returns (run name, [member names]) or raises BadBundle."""
    src = io.BytesIO(data_or_file) if isinstance(data_or_file, (bytes, bytearray)) else data_or_file
    try:
        with zipfile.ZipFile(src) as z:
            infos = z.infolist()
            if len(infos) > MAX_FILES + 1:
                raise BadBundle("too many files")
            if sum(i.file_size for i in infos) > MAX_BYTES:
                raise BadBundle("too large")
            names = [i.filename for i in infos]
            if names.count("RUN") != 1:
                raise BadBundle("no run name")
            run = z.read("RUN").decode("ascii", "replace").strip()
            if not RUN.match(run):
                raise BadBundle("bad run name")
            members = [n for n in names if n != "RUN"]
            bad = [n for n in members if not _wanted(n)]
            if bad:
                raise BadBundle(f"unexpected file {bad[0][:60]!r}")
            if "run.json" not in members:
                raise BadBundle("no run.json")
            if len(set(members)) != len(members):
                raise BadBundle("duplicate names")
    except zipfile.BadZipFile as e:
        raise BadBundle(f"not a zip file: {e}")
    return run, members


def extract(data_or_file, runs_dir, origin=None):
    """Write a checked bundle to runs_dir/<run>/ if that folder does not exist yet. Returns the run name, or None
    if the run is already there (e.g. this PC made it itself). origin: dict noted in <run>/ORIGIN.json."""
    run, members = check(data_or_file)
    dest = Path(runs_dir) / run
    if dest.exists():
        return None
    tmp = Path(runs_dir) / f".incoming-{run}"
    if tmp.exists():                          # our own half-unpacked copy, from a stop or a full disk
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    src = io.BytesIO(data_or_file) if isinstance(data_or_file, (bytes, bytearray)) else data_or_file
    with zipfile.ZipFile(src) as z:
        for n in members:
            out = tmp / n                     # names are checked: no '..', no absolute paths, one known subfolder
            out.parent.mkdir(exist_ok=True)
            with z.open(n) as f, open(out, "wb") as g:
                g.write(f.read())
    if origin:
        (tmp / "ORIGIN.json").write_text(json.dumps(origin))
    tmp.rename(dest)
    return run
