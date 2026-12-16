"""Monthly library-update check: compare a CANDIDATE image (newer library versions) with the current one.

scripts/update_check.sh (host timer) builds the candidate image, runs the unit tests and the reference searches in
both images and writes the facts to /data/updates/<date>/facts.json. This module then

  * compares the two searches of each reference field (`compare_runs`),
  * writes report.md (plain words: what changed, what was checked, the verdict, how to adopt), and
  * tells the user: ONE push only when an update passed every check and is ready to adopt (that needs a yes);
    everything else (nothing new, a check that failed) goes to the quiet daily summary.

Nothing is adopted automatically: adopting = `scripts/update_check.sh --adopt <dir>` (copies the new lock files and
pins into the repo), then a normal rebuild with scripts/update.sh (which waits for an idle queue).

  python -m hunt.updatecheck compare RUN_A RUN_B     (run names or paths; prints JSON)
  python -m hunt.updatecheck changes /data/updates/<date>   (version differences -> facts.json; prints how many)
  python -m hunt.updatecheck report /data/updates/<date> [--no-notify]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

DATA = Path("/data")
RUNS = DATA / "runs"

# How close two searches of the same images must be to count as "the same results"
MATCH_ARCSEC = 1.0          # same track: mid-point within 1" ...
MATCH_RATE = 1.0            # ... and speed within 1"/h
LH_TOL = 0.03               # median likelihood ratio within 3 %
MAGLIM_TOL = 0.05           # depth within 0.05 mag
UNMATCHED_FRAC = 0.05       # at most 5 % (at least 1) of the KNOWN / PASS tracks may lack a partner


# ------------------------------------------------------------------ versions
def read_lock(path):
    """'name==version' lines -> {normalised name: version} (comments and other lines ignored)."""
    out = {}
    for ln in Path(path).read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "==" not in ln:
            continue
        name, ver = ln.split("==", 1)
        out[re.sub(r"[-_.]+", "-", name.strip()).lower()] = ver.strip()
    return out


def diff_versions(old, new):
    """Two {name: version} dicts -> {'changed': [(name, old, new)], 'added': [(name, new)], 'removed': [...]}"""
    return dict(changed=[(n, old[n], new[n]) for n in sorted(old) if n in new and old[n] != new[n]],
                added=[(n, new[n]) for n in sorted(new) if n not in old],
                removed=[(n, old[n]) for n in sorted(old) if n not in new])


def n_changes(d):
    return sum(len(v) for v in d.values())


def changes(d):
    """Fill facts.json 'changes' from the lock files the check saved in <d> (current-*.lock, candidate-*.lock) and
    the newer pins it found; returns the number of changes."""
    d = Path(d)
    facts = json.loads((d / "facts.json").read_text())
    ch = dict(worker=diff_versions(read_lock(d / "current-worker.lock"), read_lock(d / "candidate-worker.lock")),
              build=diff_versions(read_lock(d / "current-build.lock"), read_lock(d / "candidate-build.lock")),
              pins=facts.get("pins_found") or [])
    facts["changes"] = ch
    (d / "facts.json").write_text(json.dumps(facts, indent=1))
    return n_changes(ch["worker"]) + n_changes(ch["build"]) + len(ch["pins"])


# ------------------------------------------------------------------ comparing two searches
def _run_dir(r):
    p = Path(r)
    return p if p.is_dir() else RUNS / r


def _table(d):
    from astropy.table import Table
    return Table.read(d / "candidates.ecsv", format="ascii.ecsv")


def _identical(ta, tb):
    if len(ta) != len(tb) or ta.colnames != tb.colnames:
        return False
    for c in ta.colnames:
        a, b = np.asarray(ta[c]), np.asarray(tb[c])
        if a.dtype.kind in "fc":
            if not np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True):
                return False
        elif not np.array_equal(a.astype(str), b.astype(str)):
            return False
    return True


def _match(ta, tb):
    """Pairs (i, j) of tracks in A and B that are the same track (position + speed); greedy, nearest first."""
    if not len(ta) or not len(tb):
        return []
    cosd = np.cos(np.radians(float(np.median(ta["dec_mid"]))))
    # B's positions moved to A's mid-times (rates are on-sky "/h), so a different set of exposures still matches
    dt_h = (np.asarray(ta["mjd_mid"])[:, None] - np.asarray(tb["mjd_mid"])[None, :]) * 24
    xb = np.asarray(tb["ra_mid"])[None, :] * cosd * 3600 + np.asarray(tb["ra_rate"])[None, :] * dt_h
    yb = np.asarray(tb["dec_mid"])[None, :] * 3600 + np.asarray(tb["dec_rate"])[None, :] * dt_h
    dx = np.asarray(ta["ra_mid"])[:, None] * cosd * 3600 - xb
    dy = np.asarray(ta["dec_mid"])[:, None] * 3600 - yb
    dist = np.hypot(dx, dy)
    drate = np.abs(np.asarray(ta["rate_arcsec_h"])[:, None] - np.asarray(tb["rate_arcsec_h"])[None, :])
    ok = (dist <= MATCH_ARCSEC) & (drate <= MATCH_RATE)
    pairs, used_a, used_b = [], set(), set()
    for k in np.argsort(np.where(ok, dist, np.inf), axis=None):
        i, j = np.unravel_index(k, dist.shape)
        if not ok[i, j]:
            break
        if i in used_a or j in used_b:
            continue
        pairs.append((int(i), int(j)))
        used_a.add(i)
        used_b.add(j)
    return pairs


def compare_runs(a, b):
    """Two searches of the same images (current image vs candidate image) -> dict with 'verdict':
    'identical' (every number the same), 'same' (same known objects, same tracks within small tolerances) or
    'different', plus plain-word 'notes' saying what differs."""
    da, db = _run_dir(a), _run_dir(b)
    ja, jb = (json.loads((d / "run.json").read_text()) for d in (da, db))
    ta, tb = _table(da), _table(db)
    out = dict(a=da.name, b=db.name, notes=[])
    notes = out["notes"]
    ka, kb = set(ja.get("known_recovered") or []), set(jb.get("known_recovered") or [])
    if ka != kb:
        notes.append(f"known objects found: {len(ka)} vs {len(kb)}"
                     + (f" (only current: {', '.join(sorted(ka - kb))})" if ka - kb else "")
                     + (f" (only candidate: {', '.join(sorted(kb - ka))})" if kb - ka else ""))
    for key, tol, what in (("maglim_median", MAGLIM_TOL, "depth (mag)"),):
        va, vb = ja.get(key), jb.get(key)
        if va is not None and vb is not None and abs(va - vb) > tol:
            notes.append(f"{what}: {va:.2f} vs {vb:.2f}")
    for key, what in (("exposures_used", "exposures used"), ("epochs", "epochs")):
        if ja.get(key) != jb.get(key):
            notes.append(f"{what}: {ja.get(key)} vs {jb.get(key)}")
    if not notes and _identical(ta, tb):
        out["verdict"] = "identical"
        out["summary"] = f"identical: all {len(ta)} tracks, every number the same"
        return out
    out["counts"] = {}
    lh_ratios = []
    for status in ("KNOWN", "PASS"):
        sa, sb = ta[ta["status"] == status], tb[tb["status"] == status]
        pairs = _match(sa, sb)
        lone_a, lone_b = len(sa) - len(pairs), len(sb) - len(pairs)
        out["counts"][status] = dict(current=len(sa), candidate=len(sb), matched=len(pairs))
        lh_ratios += [float(sb["lh"][j]) / float(sa["lh"][i]) for i, j in pairs if float(sa["lh"][i]) > 0]
        allowed = max(1, int(UNMATCHED_FRAC * max(len(sa), len(sb))))   # known OBJECTS are compared exactly above
        if lone_a > allowed or lone_b > allowed:
            word = "known-object tracks" if status == "KNOWN" else "passing unknown tracks"
            notes.append(f"{word}: {len(sa)} vs {len(sb)}, {len(pairs)} the same "
                         f"({lone_a} only in the current image, {lone_b} only in the candidate)")
    if lh_ratios:
        med = float(np.median(lh_ratios))
        out["lh_ratio_median"] = round(med, 4)
        if abs(med - 1) > LH_TOL:
            notes.append(f"track strength (likelihood) changed: candidate/current median {med:.3f}")
    c = out["counts"]
    out["verdict"] = "different" if notes else "same"
    out["summary"] = ("same results: " if not notes else "DIFFERENT: ") + (
        f"known objects {len(ka)}/{len(kb)}, known tracks {c['KNOWN']['matched']} matched of "
        f"{c['KNOWN']['current']}/{c['KNOWN']['candidate']}, passing unknown {c['PASS']['matched']} matched of "
        f"{c['PASS']['current']}/{c['PASS']['candidate']}"
        + (f", strength ratio {out['lh_ratio_median']:.3f}" if "lh_ratio_median" in out else ""))
    return out


# ------------------------------------------------------------------ report
def verdict(facts):
    """facts.json (written by scripts/update_check.sh, plus 'comparisons') -> (state, one-line summary).
    state: 'nothing_new' | 'ready' (passed every check: propose it) | 'failed' (keep the current versions)."""
    if facts.get("error"):
        return "failed", f"the check could not finish: {facts['error']}"
    ch = facts.get("changes") or {}
    n = n_changes(ch.get("worker") or {}) + n_changes(ch.get("build") or {}) + len(ch.get("pins") or [])
    if n == 0:
        return "nothing_new", "no newer versions than the ones we use"
    tests = facts.get("tests") or {}
    if not (tests.get("candidate") or {}).get("ok"):
        if not (tests.get("current") or {}).get("ok"):
            return "failed", f"{n} newer versions, but the tests already fail with the CURRENT image: fix that first"
        return "failed", f"{n} newer versions, but the tests fail with them: keeping the current versions"
    comps = facts.get("comparisons") or []
    if not comps or len(comps) < len(facts.get("references") or []):
        return "failed", f"{n} newer versions; the reference searches did not all run: keeping the current versions"
    bad = [c for c in comps if c.get("verdict") not in ("identical", "same")]
    if bad:
        return "failed", (f"{n} newer versions, but {len(bad)} of {len(comps)} reference searches give different "
                          "results: keeping the current versions")
    return "ready", (f"{n} newer versions pass the tests and give the same results on {len(comps)} reference "
                     "searches: ready to adopt (your yes needed)")


def _change_lines(ch):
    lines = []
    w, b = ch.get("worker") or {}, ch.get("build") or {}
    for title, d in (("Python packages in the image", w), ("tools used only while building KBMOD", b)):
        if not n_changes(d):
            continue
        lines.append(f"**{title}** ({n_changes(d)}):")
        lines += [f"- {n}: {o} -> {v}" for n, o, v in d["changed"]]
        lines += [f"- {n}: new, {v}" for n, v in d["added"]]
        lines += [f"- {n}: no longer needed (was {o})" for n, o in d["removed"]]
        lines.append("")
    if ch.get("pins"):
        lines.append("**Pinned in the Dockerfile:**")
        lines += [f"- {p['what']}: {p['old']} -> {p['new']}" + (f" ({p['note']})" if p.get("note") else "")
                  for p in ch["pins"]]
        lines.append("")
    return lines


def write_report(d, facts):
    state, line = verdict(facts)
    date = facts.get("date", d.name)
    L = [f"# Library update check {date}", "", f"**Result: {line}.**", ""]
    if state == "ready":
        L += ["Nothing has been changed yet. To adopt these versions, tell Claude \"adopt the update of "
              f"{date}\" (or run `scripts/update_check.sh --adopt {d}`, commit, then `scripts/update.sh`, "
              "which waits until no job is running before it restarts anything).", ""]
    elif state == "failed":
        L += ["The current versions stay in use; nothing was changed.", ""]
    ch = facts.get("changes") or {}
    if state != "nothing_new" or ch:
        L += ["## What is newer", ""] + (_change_lines(ch) or ["(nothing)", ""])
    tests = facts.get("tests") or {}
    if tests:
        L += ["## Tests", ""]
        for k, what in (("current", "current image"), ("candidate", "candidate image")):
            t = tests.get(k)
            if t:
                L.append(f"- {what}: {'passed' if t.get('ok') else 'FAILED'}" + (f" ({t['summary']})" if t.get("summary") else ""))
        L.append("")
    if facts.get("comparisons"):
        L += ["## Reference searches (same images, same settings, both images)", ""]
        for c in facts["comparisons"]:
            L.append(f"- {c.get('label', c.get('a'))}: {c.get('summary', c.get('verdict'))}")
            L += [f"    - {n}" for n in c.get("notes", [])]
        L.append("")
    if facts.get("images"):
        L += ["## Images", "", f"- candidate: {', '.join(facts['images'])} (kept; remove by hand when no longer "
              "needed: nothing is deleted automatically)", ""]
    if facts.get("other"):
        L += ["## Also noticed (not part of the candidate)", ""] + [f"- {o}" for o in facts["other"]] + [""]
    (d / "report.md").write_text("\n".join(L))
    return state, line


def report(d, notify=True, log=print):
    d = Path(d)
    facts = json.loads((d / "facts.json").read_text())
    comps = []
    for ref in facts.get("references") or []:
        try:
            c = compare_runs(ref["current"], ref["candidate"])
        except Exception as e:        # a run that didn't finish: no candidates.ecsv
            c = dict(verdict="missing", summary=f"could not compare: {e!r}"[:200], notes=[])
        c["label"] = ref.get("label")
        comps.append(c)
    if comps:
        facts["comparisons"] = comps
    state, line = write_report(d, facts)
    facts.update(state=state, result=line)        # --adopt only accepts state 'ready'
    (d / "facts.json").write_text(json.dumps(facts, indent=1))
    log(f"update check {facts.get('date')}: {state}: {line}")
    if notify:
        from . import autopilot as A
        if state == "ready":           # needs the user's yes: the only case that pushes
            A.notify(A.config(), "asteroid-hunt: library updates ready",
                     f"Monthly update check: {line}. Report: updates/{d.name}/report.md", log, A.NORMAL)
        else:
            A.digest(f"Monthly library update check: {line}", kind="other", log=log)
    return state


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m hunt.updatecheck")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    sub.add_parser("changes").add_argument("dir")
    r = sub.add_parser("report")
    r.add_argument("dir")
    r.add_argument("--no-notify", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "compare":
        print(json.dumps(compare_runs(a.a, a.b), indent=1))
    elif a.cmd == "changes":
        print(changes(a.dir))
    else:
        state = report(a.dir, notify=not a.no_notify)
        print(state)


if __name__ == "__main__":
    sys.exit(main())
