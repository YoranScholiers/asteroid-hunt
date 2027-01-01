"""The ONE place that builds and takes apart lead/link names (2026-12-18).

A lead is 'run#id'. A link (one object seen on several nights) is its leads joined with '+'.
Run names may themselves hold '+' (multi-night runs: multi_<night>+1n_...), so a link key must never be cut
with a plain split('+'): the earlier ad-hoc splits cut such run names in two and crashed jobs (15 Dec).
Everything that joins or splits members, or makes a file name or URL from them, goes through here."""
import math
import re
import urllib.parse

SEP = "+"
_MEMBER = re.compile(r"(?:^|\+)(.+?#\d+)(?=\+|$)")    # shortest 'name#digits' up to the next '+' or the end


def member(run, cid):
    """(run, id) -> 'run#id'."""
    run = str(run)
    if "#" in run:
        raise ValueError(f"run name must not contain '#': {run!r}")
    return f"{run}#{int(cid)}"


def parse_member(m):
    """'run#id' or (run, id) -> (run, id); a clear error instead of an IndexError on a malformed piece."""
    if not isinstance(m, str):
        run, cid = m
        return str(run), int(cid)
    run, sep, cid = m.rpartition("#")
    if not sep or not run or not cid.isdigit():
        raise ValueError(f"not a 'run#id' lead: {m!r}")
    return run, int(cid)


def join_members(members):
    """Leads ('run#id' strings or (run, id) pairs) -> one sorted link key."""
    return SEP.join(sorted(member(*parse_member(m)) for m in members))


def split_members(key):
    """Link key -> ['run#id', ...]; '+' inside a run name is kept. Raises if the key is not made of whole leads."""
    key = str(key)
    out = _MEMBER.findall(key)
    if not out or SEP.join(out) != key:
        raise ValueError(f"not a link key of 'run#id' leads: {key!r}")
    return out


def asteroid_key(name):
    """One key per known asteroid, however it is written: '(2016 AG370)' and '2016 AG370', '515701 (2014 QD201)' (JPL)
    and '2014 QD201' (SkyBoT), '433 Eros (A898 PA)' and 'Eros'."""
    s = str(name).strip()
    m = re.match(r"^(?:\d+\b)?\s*(.*?)\s*\(([^()]+)\)$", s)
    return " ".join(((m.group(1) or m.group(2)) if m else s).split()).lower()


COPY_PX = 10.0        # a copy comes this close to the stronger track at some moment of the night


def touches(a, b):
    """Do two tracks ((N, 2) pixel positions in the same images) come within COPY_PX of each other at some moment?"""
    import numpy as np
    return len(a) == len(b) and bool(np.nanmin(np.hypot(*(np.asarray(a) - np.asarray(b)).T), initial=np.inf) <= COPY_PX)


def is_owner(sep, lh, passed):
    """Is this lead, `sep` arcsec from where the asteroid should be and moving alike, the asteroid itself? A passing lead within
    20", or any strong one within 5": a track beside blanked stars fails the cuts but is real (2019-07-02 CCD 36, 2019 NC108)."""
    return bool(sep < 20.0 and passed or sep < 5.0 and lh >= 12.0)


def copies(rows, path, only=None):
    """{id: id of the stronger lead} for the leads of ONE search that follow an asteroid another lead follows better.
    A bright asteroid is also found, weaker, at a nearby trial speed: that track only crosses its path, so the dot slides
    through the picture (2013-08-06 CCD 34: #46 is a copy of #20, both 2016 AG370; user, 2027-01-01).
    The same name alone is not enough: with an uncertain orbit the name check accepts leads up to 10' away, so separate
    objects can carry one name (289 of 6350 leads never came within 40 px of the stronger one).
    rows: (id, name, status, lh); path(id): (N, 2) pixel positions per image, or None; only: the ids to judge (None = all).
    Only a lead with status KNOWN can be the stronger one."""
    groups, out, seen = {}, {}, {}
    for cid, name, status, lh in rows:
        k = asteroid_key(name)
        if k not in ("", "--", "none", "0", "0.0", "nan"):
            groups.setdefault(k, []).append((float(lh), int(cid), str(status) == "KNOWN"))

    def track(cid):
        if cid not in seen:
            seen[cid] = path(cid)
        return seen[cid]
    for g in groups.values():
        g.sort(key=lambda x: (-x[0], x[1]))
        for i, (_, cid, _) in enumerate(g):
            if i == 0 or (only is not None and cid not in only):
                continue
            mine = track(cid)
            for _, other, known in g[:i]:                       # the strongest one first
                p = track(other) if known and mine is not None else None
                if p is not None and touches(p, mine):
                    out[cid] = other
                    break
    return out


def safe_filename(s, limit=200):
    """A file-system-safe name: letters, digits and _ . # + - only ('+' is harmless in a file name)."""
    return re.sub(r"[^A-Za-z0-9_.#+-]", "_", str(s))[:limit]


def url_part(s):
    """One path segment or query value for a URL: '+' becomes %2B (a bare '+' in a query reads as a space)."""
    return urllib.parse.quote(str(s), safe="")


# ------------------------------------------------------------------ text that leaves this computer (phone pushes)
# Run names hold the field centre (RA/Dec) and run#id members point at unconfirmed leads, so a push (ntfy may be a
# public server) never carries them: they become plain words, e.g. '31 Aug 2019, detector 28 #189' (2026-12-22
# review). Coordinates, bare field keys and host paths are removed. Magnitudes, speeds, dates, trkSubs, S/N and
# counts stay. public_text() is idempotent; autopilot.notify runs every title and message through it.
_MON = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_NUM = r"\d{1,3}(?:\.\d+)?"
_SNUM = r"[+-]?\d{1,2}(?:\.\d+)?"
_RUN_RE = re.compile(r"\b(?:decam|cfht|ztf|multi)_(\d{4})-(\d\d)-(\d\d)(?:\+\d+n)?_" + _NUM + "_" + _SNUM
                     + r"_c(\d{1,2})(?:_[A-Za-z0-9-]+)*(?:#(\d+))?")
_LEFTOVER_RE = re.compile(r"\b(?:decam|cfht|ztf|multi)_[^\s,;:)\]}'\"]*")      # cut, odd or unknown run names
_FIELD_RE = re.compile(r"\b(\d{4})-(\d\d)-(\d\d)(?:\+\d+n)?_" + _NUM + "_" + _SNUM + r"(?:_c(\d{1,2}))?\b")
_RADEC_UNDERSCORE_RE = re.compile(r"(?<![\w.])" + _NUM + "_" + _SNUM + r"(?![\w.])")
_LABELLED_RE = re.compile(r"\b((?:ra|dec)(?:_mid|_rec|_deg)?)\s*(?:[=:]\s*|\s+(?=[+-]?\d+\.))[+-]?\d+(?:\.\d+)?(?:\s*(?:deg|°))?",
                          re.I)
_PAIR_RE = re.compile(r"(?<![\w.])\d{1,3}\.\d{3,}\s*[,/ ]\s*[+-]?\d{1,2}\.\d{3,}(?![\w.])")
_SEXA_RE = re.compile(r"\b\d{1,2}[:h ]\d{2}[:m ]\d{2}(?:\.\d+)?s?\s*,?\s*[+-]\d{1,2}[:d° ]\d{2}[:'′ ]\d{2}(?:\.\d+)?\"?"
                      r"|\b\d{1,2}h\d{2}m\d{2}(?:\.\d+)?s\s*,?\s*[+-]?\d{1,2}d\d{2}m\d{2}(?:\.\d+)?s?")
_PATH_RE = re.compile(r"(?:\$DATA_DIR|\$DATA|/data|/home|/mnt|/tmp|/work|/opt|/srv|/var|/root)/[^\s,;)\]}'\"]*")


def _date_words(y, m, d):
    return f"{int(d)} {_MON[int(m) - 1]} {y}" if 1 <= int(m) <= 12 else f"{y}-{m}-{d}"


def public_text(text):
    """Text safe to send off this computer: no run names, run#id members, field keys, RA/Dec or host paths."""
    s = str(text)
    s = re.sub(r"%2[Bb]", "+", re.sub(r"%23", "#", s))          # url-quoted members (names.url_part)

    def run(m):
        y, mo, d, ccd, cid = m.groups()
        return f"{_date_words(y, mo, d)}, detector {int(ccd)}" + (f" #{cid}" if cid else "")
    s = _RUN_RE.sub(run, s)
    s = re.sub(r"(#\d+)\+(?=\d{1,2} [A-Z][a-z]{2} \d{4}, detector)", r"\1 + ", s)    # '+'-joined link keys
    s = _LEFTOVER_RE.sub("a run", s)
    s = _FIELD_RE.sub(lambda m: _date_words(*m.groups()[:3]) + (f", detector {int(m.group(4))}" if m.group(4) else ""), s)
    s = _SEXA_RE.sub("(position withheld)", s)
    s = _PAIR_RE.sub("(position withheld)", s)
    s = _LABELLED_RE.sub(lambda m: m.group(1) + " (withheld)", s)
    s = _RADEC_UNDERSCORE_RE.sub("", s)
    s = _PATH_RE.sub("(a file)", s)
    return s


def is_public(text):
    """True if public_text would change nothing (used by tests and as a last check before sending)."""
    return public_text(text) == str(text)


# ------------------------------------------------------------------ the same patch of sky?
SAME_FIELD_DEG = 0.15        # a DECam search takes the images within this distance of its position (decam.find_exposures)


def same_field(a, b):
    """Two searches (run.json) look at the same patch of sky. Without a position (ZTF: numbered fields): yes."""
    try:
        ra1, dec1, ra2, dec2 = (float(x[k]) for x in (a, b) for k in ("ra", "dec"))
    except (KeyError, TypeError, ValueError):
        return True
    dra = ((ra1 - ra2 + 180) % 360 - 180) * math.cos(math.radians((dec1 + dec2) / 2))
    return math.hypot(dra, dec1 - dec2) <= SAME_FIELD_DEG


def field_keys(infos, key):
    """key(i) (a tuple: night, detector, ...) of every search, plus a number that tells the fields of a night apart: one
    night can hold several, and each has a detector 28."""
    centres, out = {}, []
    for i in infos:
        k = key(i)
        seen = centres.setdefault(k, [])
        n = next((n for n, c in enumerate(seen) if same_field(c, i)), None)
        if n is None:
            n = len(seen)
            seen.append(i)
        out.append((*k, n))
    return out
