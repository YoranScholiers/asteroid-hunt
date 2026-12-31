"""Puts likely junk at the back of the Review list (user, 2026-12-29). It only ORDERS the list: nothing is hidden, marked
or left out, and neither the site, the follow-up nor the links look at it.

The checker is the one of the exam of 2026-12-28 on ten nights it had never seen: the average of gradient-boosted trees
on the measurements in candidates.ecsv and three small image networks on the stacks rebuilt from cands/<id>.png. It called
17 of 21 certain false leads junk, but also 5 of 307 known asteroids (some of them very bright), which is why it may sort
and not hide.

Its files are private data of this installation, in /data/leadcheck/sorter/: models.pkl (trees), image_nets.pt and
cuts.json, copied unchanged from the exam. Without them, or when a library update can't read them, the list keeps its
old order and the page says so. DECam searches of one night only: it learned from nothing else.
"""
import json
import logging
import math
import pickle
import threading
import time
from pathlib import Path

import numpy as np

from .reviewpic import N, _noise, combine, read_sheet

FOLDER = Path("/data/leadcheck/sorter")
FILES = ("models.pkl", "image_nets.pt", "cuts.json")
CHECKER = "both"             # its name in cuts.json
# measurements in the order the trees learned them; the last three are worked out in `numbers`
COLUMNS = ("lh", "nobs", "rate_arcsec_h", "psf_corr", "trail_px", "frac_pos", "near_mask", "far_epochs", "far_snr",
           "far_ratio", "mean_med")
STEPS = (12, 14, 18)         # lh steps with a cut of their own; scores of different steps can't be compared

log = logging.getLogger(__name__)
SURE = 0.5                   # second look: a junk mark is doubted from this score on
_lock = threading.Lock()
_model = dict(stamp=None, v=None)
_seen = {}                   # (run, id) -> (state of the files, score, likely junk?); score None = no opinion


def applies(info, names):
    """Single-night DECam searches whose table has the measurements (older ones lack some)."""
    return info.get("survey") == "decam" and not info.get("multinight") and "psf_corr" in names


def numbers(row, names, info):
    f = lambda k: float(row[k]) if k in names else math.nan
    return ([f(k) for k in COLUMNS] + [f("lh_half1") / max(f("exp_half1"), 1e-3), f("lh_half2") / max(f("exp_half2"), 1e-3),
                                       f("mag") - float(info.get("maglim_median") or math.nan)])


def stacks(png):
    """(7, N, N): average, median, the four quarters of the night (noise units) and the share of usable exposures."""
    p = read_sheet(png)
    ep = p[2:]
    ep = ep[[bool(np.isfinite(q).any()) for q in ep]]
    out = [p[k] / (_noise(p[k]) or np.nan) for k in (0, 1)]
    out += [combine(q) if len(q) else np.zeros((N, N)) for q in np.array_split(ep, 4)]
    out.append(np.isfinite(ep).mean(0) * 10 if len(ep) else np.zeros((N, N)))
    return np.clip(np.nan_to_num(np.stack(out), nan=0.0), -5, 20).astype(np.float32)


def _load():
    stamp = tuple((FOLDER / f).stat().st_mtime_ns for f in FILES)
    if _model["stamp"] != stamp:
        import torch
        with open(FOLDER / "models.pkl", "rb") as fh:              # our own files, never something from outside
            trees = pickle.load(fh)["numbers"]
        nets = torch.load(FOLDER / "image_nets.pt", weights_only=False, map_location="cpu")
        cuts = json.loads((FOLDER / "cuts.json").read_text())["cuts"][CHECKER]
        if len(cuts) != len(STEPS) + 1:
            raise ValueError("cuts.json: wrong number of cuts")
        _model.update(stamp=stamp, v=(trees, [n.eval() for n in nets], cuts))
        _seen.clear()
    return _model["v"]


def scores(F, X):
    """0 (junk) to 1 (real) per lead, from its numbers and its stacks."""
    import torch
    trees, nets, _ = _load()
    im = []
    with torch.no_grad():
        for net in nets:
            im.append(np.concatenate([
                torch.sigmoid(sum(net(torch.rot90(b, k, (2, 3))) for k in range(4)) / 4)[:, 0].numpy()
                for b in torch.tensor(np.arcsinh(X)).split(256)]))
    return (trees.predict_proba(np.asarray(F, float))[:, 1] + np.mean(im, axis=0)) / 2


def _opinion(score, lh):
    """(score, junk?): junk = below the cut of its lh step. No cut or no score = no opinion = (None, False)."""
    cut = _load()[2][int(np.digitize(lh, STEPS))]
    return (score, bool(score < cut)) if cut is not None and math.isfinite(score) else (None, False)


def opinions(items):
    """items: [(run, id, png, state, numbers)], state = anything that changes when the lead does. Returns ({(run, id):
    (score or None, junk?)}, error or None). Answers are kept in memory, so only new leads cost time (~8 ms each)."""
    if not items:
        return {}, None
    with _lock:
        try:
            _load()
            todo, F, X = [], [], []
            for run, cid, png, state, num in items:
                state = (state, Path(png).stat().st_mtime_ns)
                if _seen.get((run, cid), (None,))[0] == state:
                    continue
                try:
                    x = stacks(png)
                except Exception as e:                             # an unreadable picture: no opinion on this one
                    log.warning("review order: %s #%s: %r", run, cid, e)
                    _seen[run, cid] = (state, None, False)
                    continue
                todo.append((run, cid, state))
                F.append(num)
                X.append(x)
            if todo:
                for (run, cid, state), num, s in zip(todo, F, scores(F, np.stack(X))):
                    _seen[run, cid] = (state, *_opinion(float(s), num[0]))
            return {(i[0], i[1]): _seen[i[0], i[1]][1:] for i in items}, None
        except Exception as e:
            log.warning("review order: checker not usable: %r", e)
            return {}, ("not installed" if isinstance(e, FileNotFoundError) else type(e).__name__)


def likely_junk(items):
    """(set of (run, id) called junk, error or None)."""
    said, error = opinions(items)
    return {k for k, (_, junk) in said.items() if junk}, error


def second_look(leads, items, weak=False):
    """The marked `leads` (dicts with run, id, mark, named) whose mark something contradicts (user, 2026-12-31), the
    strongest contradiction first: a junk mark on what turned out to be a known asteroid, a junk mark on what the checker
    calls real, a keep mark on what it calls junk. Each gets `score`. The checker learned from earlier marks, so it may
    agree with a wrong mark: a mark that is not in this list is not proven right.
    "Not junk" is a weak hint (the cuts are far below 0.5: on the real marks half of the doubted junk marks scored under 0.15),
    so junk marks below SURE are only counted, unless weak=True. Returns (leads, how many were only counted, error or None)."""
    said, error = opinions(items)
    out, hints = [], 0
    for x in leads:
        x["score"], junk = said.get((x["run"], x["id"]), (None, False))
        against = x["score"] is not None and junk == (x["mark"] == "keep")
        if against and not (x["named"] or weak or x["mark"] == "keep" or x["score"] >= SURE):
            hints += 1
        elif x["named"] or against:
            out.append(x)
    out.sort(key=lambda x: (not x["named"], -(x["score"] or 0) if x["mark"] == "artefact" else (x["score"] or 0) - 1))
    return out, hints, error


def sort(leads, items):
    """`leads` (dicts with run, id) with the likely junk moved to the back, the order otherwise kept, and what the page
    says about it. Each lead gets `junk`."""
    t0 = time.time()
    bad, error = likely_junk(items)
    for x in leads:
        x["junk"] = (x["run"], x["id"]) in bad
    leads.sort(key=lambda x: x["junk"])                            # a stable sort
    return dict(junk=len(bad), error=error, sec=round(time.time() - t0, 1))
