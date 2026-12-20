"""Private measurement identities for follow-up. Never export these keys."""
import hashlib
import json
import math

import numpy as np


def generation(directory):
    """Invalidate queued numeric ids if the candidate list or exposure manifest changes."""
    h = hashlib.sha256()
    for name in ("exposures.json", "candidates.ecsv"):
        path = directory / name
        if path.exists():
            h.update(path.read_bytes())
    return h.hexdigest()


def track_id(candidate, manifest):
    """Stable across renumbering. Different observations or fitted tracks get different keys."""
    values = [float(candidate[k]) for k in ("mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate")]
    return hashlib.sha256(json.dumps([manifest, values]).encode()).hexdigest()


def manifest_id(directory):
    return hashlib.sha256((directory / "exposures.json").read_bytes()).hexdigest()


def link_conflict(root, rows):
    """Withhold actions on stale link members or a positive other-night report."""
    from astropy.table import Table
    from .followup import OUT, dup_of, NOT_CHECKED, NO_DUP
    for row in rows:
        directory = root / str(row["run"])
        if "generation" in rows.colnames and generation(directory) != str(row["generation"]):
            return True
        path = directory / OUT
        if path.exists():
            t = current_rows(directory, Table.read(path))
            if any(int(r["id"]) == int(row["id"]) and dup_of(r) not in (NOT_CHECKED, NO_DUP) for r in t):
                return True
    return False


def current_rows(directory, table):
    """Do not reuse recovery measurements attached to a different candidate generation.

    Legacy tables have no track key. Cross-check their recorded offset against
    the current prediction, allowing the existing positional matching tolerance.
    Never silently remap an old number to a different candidate.
    """
    from astropy.table import Table
    from .followup import MATCH_ARCSEC
    if not len(table):
        return table
    cf = directory / "candidates.ecsv"
    if not cf.exists():
        return table[:0] if "track_id" in table.colnames else table
    candidates = {int(c["id"]): c for c in Table.read(cf)}
    manifest = manifest_id(directory) if "track_id" in table.colnames else None

    def matches(r):
        c = candidates.get(int(r["id"]))
        if c is None:
            return False
        if manifest and not np.ma.is_masked(r["track_id"]):
            return str(r["track_id"]) == track_id(c, manifest)
        if not {"offset_arcsec", "mjd_rec", "ra_rec", "dec_rec"} <= set(table.colnames):
            return True
        if not math.isfinite(float(r["offset_arcsec"])):
            return True
        dt = (float(r["mjd_rec"]) - float(c["mjd_mid"])) * 24
        cosd = math.cos(math.radians(float(c["dec_mid"])))
        dx = ((float(r["ra_rec"]) - c["ra_mid"] + 180) % 360 - 180) * cosd * 3600 - dt * c["ra_rate"]
        dy = (float(r["dec_rec"]) - c["dec_mid"]) * 3600 - dt * c["dec_rate"]
        return abs(math.hypot(dx, dy) - float(r["offset_arcsec"])) <= MATCH_ARCSEC

    return table[[matches(r) for r in table]]
