"""Private measurement identities for follow-up. Never export these keys."""
import hashlib
import json
import math

import numpy as np


# The columns that say WHICH candidates a run has. Annotation columns (status, known, jpl_*, mpc_dup, ...) are
# rewritten by mpc-check and later checks and must not change the fingerprint (2026-12-21: hashing the file bytes
# made every follow-up whose run was identity-checked again fail for good).
IDENTITY = ("id", "mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate")
_CACHE = {}         # (path, what) -> ((inode, mtime_ns, size), value): generation() runs every 5-min tick, in link and the site


def _cached(path, make):
    st = path.stat()
    stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
    key = (str(path), make.__name__)       # one file, several derived values (digest, current rows)
    hit = _CACHE.get(key)
    if hit and hit[0] == stamp:
        return hit[1]
    value = make(path)
    _CACHE[key] = (stamp, value)
    return value


def _candidates_digest(path):
    from astropy.table import Table
    t = Table.read(path)
    cols = [c for c in IDENTITY if c in t.colnames]

    def value(r, c):
        v = r[c]
        if np.ma.is_masked(v):
            return None
        return int(v) if c == "id" else repr(float(v))
    rows = sorted(([value(r, c) for c in cols] for r in t), key=lambda row: json.dumps(row))
    return hashlib.sha256(json.dumps([cols, rows]).encode()).hexdigest()


def generation(directory):
    """Fingerprint of a run's candidate list (ids and fitted tracks) and exposure manifest. It changes when a
    search or revet renumbers or refits candidates, not when checks annotate them."""
    h = hashlib.sha256()
    ex, cf = directory / "exposures.json", directory / "candidates.ecsv"
    if ex.exists():
        h.update(b"exposures:" + _cached(ex, lambda p: hashlib.sha256(p.read_bytes()).hexdigest()).encode())
    if cf.exists():
        h.update(b"candidates:" + _cached(cf, _candidates_digest).encode())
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
        try:
            changed = "generation" in rows.colnames and generation(directory) != str(row["generation"])
        except Exception:               # missing / half-written candidate list: withheld, looked at again later
            return True
        if changed:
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


# ------------------------------------------------------------------ current identity of link members
# links.ecsv stores each member's status/known AT LINK TIME. mpc-check (and later checks) can identify a member
# afterwards without changing generation() (on purpose: annotations are not a new candidate list). Before acting on
# a link (alert, ADES draft, "needs you", public label), read the members' CURRENT rows (2026-12-22 review).
OK, IDENTIFIED, UNKNOWN = "ok", "identified", "unknown"
REPORTED_ONLY = ("REPORTED", "mpc_dup")      # reasons that our own MPC report also causes


def _blank(v):
    return v is None or np.ma.is_masked(v) or str(v).strip() in ("", "--", "None", "nan")


def _candidate_rows(path):
    from astropy.table import Table
    t = Table.read(path)
    cols = [c for c in ("status", "known", "jpl_match", "mpc_dup") if c in t.colnames]
    return {int(r["id"]): {c: (None if np.ma.is_masked(r[c]) else r[c]) for c in cols} for r in t}


def member_identity(root, run, cid):
    """(state, reasons) of ONE link member from its run's current candidates.ecsv. state: OK (still unidentified),
    IDENTIFIED (status KNOWN/REPORTED, a non-empty known or jpl_match, or mpc_dup > 0), UNKNOWN (run, file or row
    missing or unreadable: never to be read as fine). reasons: short words, e.g. ['KNOWN', 'known=2015 TL436']."""
    path = root / str(run) / "candidates.ecsv"
    try:
        rows = _cached(path, _candidate_rows)
    except Exception as e:                      # missing / half-written / unreadable
        return UNKNOWN, [f"candidate list unreadable ({type(e).__name__})"]
    r = rows.get(int(cid))
    if r is None:
        return UNKNOWN, ["no such candidate now"]
    why = []
    if str(r.get("status") or "") in ("KNOWN", "REPORTED"):
        why.append(str(r["status"]))
    for c in ("known", "jpl_match"):
        if not _blank(r.get(c)):
            why.append(f"{c}={str(r[c]).strip()}")
    try:
        if not _blank(r.get("mpc_dup")) and float(r["mpc_dup"]) > 0:
            why.append("mpc_dup")
    except (TypeError, ValueError):
        pass
    return (IDENTIFIED if why else OK), why


def link_identity(root, members, own=()):
    """Current identity of a link: (state, {member: reasons}) over its 'run#id' members (or (run, id) pairs).
    IDENTIFIED if any member is identified now, else UNKNOWN if any member can't be read, else OK. A 'low' member
    is judged like any other: below the cut does not block, identified does. `own`: members of our own MPC
    submissions; for them a REPORTED / mpc_dup alone (our own report coming back) does not count."""
    from .names import member, parse_member
    own = set(own)
    worst, out = OK, {}
    for m in members:
        run, cid = parse_member(m)
        state, why = member_identity(root, run, cid)
        key = member(run, cid)
        if state == IDENTIFIED and key in own and all(w in REPORTED_ONLY for w in why):
            state, why = OK, [f"our own report ({', '.join(why)})"]
        if why:
            out[key] = why
        if state == IDENTIFIED:
            worst = IDENTIFIED
        elif state == UNKNOWN and worst == OK:
            worst = UNKNOWN
    return worst, out
