"""The ONE place that builds and takes apart lead/link names (2026-12-18).

A lead is 'run#id'. A link (one object seen on several nights) is its leads joined with '+'.
Run names may themselves hold '+' (multi-night runs: multi_<night>+1n_...), so a link key must never be cut
with a plain split('+'): the earlier ad-hoc splits cut such run names in two and crashed jobs (15 Dec).
Everything that joins or splits members, or makes a file name or URL from them, goes through here."""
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


def safe_filename(s, limit=200):
    """A file-system-safe name: letters, digits and _ . # + - only ('+' is harmless in a file name)."""
    return re.sub(r"[^A-Za-z0-9_.#+-]", "_", str(s))[:limit]


def url_part(s):
    """One path segment or query value for a URL: '+' becomes %2B (a bare '+' in a query reads as a space)."""
    return urllib.parse.quote(str(s), safe="")
