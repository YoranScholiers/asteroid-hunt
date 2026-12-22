"""Automatic check of the leads waiting on the Review page: answer key and comparison of checkers (user, 2026-12-22).

EXPERIMENT, nothing in the pipeline uses it. Compares, on nights a checker has never seen:
  numbers  gradient-boosted trees on the measurements already in candidates.ecsv
  images   a small network on the pictures (stacks rebuilt from cands/<id>.png)
  llm      a local vision LLM on the same rebuilt stacks (a llama.cpp / ollama server on this machine)
A checker only gives an opinion: it never writes notes.json, never hides, deletes or labels a lead. All output goes to
/data/leadcheck/ (private: it names runs and leads).

Answer key (`dataset`):
  known    real   the strongest track of each known asteroid in a search
  fake     real   an injected object that was found and passed the cuts (matched to its candidate on lh + mag)
  scramble false  a candidate that passed in a search with shuffled image times
  junk     false? the user's J marks (rough: made quickly)
  keep     -      the user's K marks: "nothing wrong seen", NOT proof of real; scored but never trained on
  lead     -      not looked at yet
Marks older than the run's last search are left out: a repeated search renumbers its leads.

  python -m hunt.leadcheck dataset | train | sample | llm | report      (each reads what the one before wrote)
"""
import argparse
import base64
import io
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

DATA = Path("/data")
OUT = Path(os.environ.get("LEADCHECK_OUT", DATA / "leadcheck"))
EXTRA = "_lcf"               # run-name mark of the searches made for this training (scripts/leadcheck_faint.py)
R = 12                       # vet.STAMP_R: half-size of a stamp
N = 2 * R + 1
CELL = N + 2                 # stamp + padding in vet.plot_candidate's mosaic
NCOL, PANEL_PX, HEAD_PX = 12, 90, 50
NUMBERS = ["lh", "nobs", "rate_arcsec_h", "psf_corr", "trail_px", "frac_pos", "near_mask", "far_epochs", "far_snr",
           "far_ratio", "mean_med", "half_ratio1", "half_ratio2", "mag_above_limit"]
FAINT = (12, 14, 18)         # lh steps that get their own cut: real and false look more alike the fainter they are
MIN_REAL = 50                # fewer real examples than this in a step: no "junk" opinion there at all
REAL, FALSE = ("known", "fake"), ("scramble", "junk")


# ---------------------------------------------------------------- pictures -> stacks
def read_sheet(png):
    """The stamps in a cands/<id>.png sheet (vet.plot_candidate): array (panels, N, N), NaN = masked or no data.
    Panel 0 = mean, 1 = median, then the exposures; every panel is in its own brightness scale, 8-bit. The text line
    at the top (it says PASS or the asteroid's name) is never read."""
    from PIL import Image
    g = np.asarray(Image.open(png).convert("L"), dtype=float)
    nrow = int(round((g.shape[0] - HEAD_PX) / PANEL_PX))
    if nrow < 1 or abs(g.shape[1] - NCOL * PANEL_PX) > 2:
        raise ValueError(f"not a stamp sheet: {g.shape}")
    s = PANEL_PX / CELL
    yy = g.shape[0] - 1 - np.floor((np.arange(nrow * CELL) + 0.5) * s).astype(int)      # row 0 is at the bottom
    xx = np.floor((np.arange(NCOL * CELL) + 0.5) * s).astype(int)
    m = g[np.ix_(yy, xx)]
    p = np.stack([m[r * CELL:r * CELL + N, c * CELL:c * CELL + N] for r in range(nrow) for c in range(NCOL)])
    return np.stack([_unmask(q) for q in p])


def _unmask(q):
    """Grey 0-255 -> value; white is either 'no data' or a clipped bright pixel: small white spots inside bright
    surroundings are bright pixels, everything else white is no data."""
    from scipy.ndimage import binary_dilation, label
    v = q / 255 * 2.5 - 1
    white = q >= 255
    if not white.any():
        return v
    lab, n = label(white)
    out = np.where(white, np.nan, v)
    for k in range(1, n + 1):
        spot = lab == k
        ring = binary_dilation(spot) & ~white
        if spot.sum() <= 12 and ring.any() and v[ring].mean() > 0.35:
            out[spot] = 1.5
    return out


def _noise(im):
    ok = np.isfinite(im)
    if ok.sum() < 50:
        return np.nan
    x = im[ok]
    # a bright object fills the 8-bit scale and the noise can fall within one grey step: half a step at least,
    # else the panel would have no noise and be left empty (seen on 21 bright known asteroids)
    return max(1.4826 * np.median(np.abs(x - np.median(x))), 0.5 * 2.5 / 255)


def _combine(p):
    """Average of exposures in units of its own noise (0 where nothing was usable)."""
    if not len(p):
        return np.zeros((N, N))
    sig = np.array([_noise(q) for q in p])
    good = np.isfinite(sig) & (sig > 0)
    if not good.any():
        return np.zeros((N, N))
    z = p[good] / sig[good][:, None, None]
    n = np.isfinite(z).sum(0)
    s = np.where(n > 0, np.nansum(z, 0) / np.sqrt(np.maximum(n, 1)), 0.0)
    return s


CHANNELS = ["mean", "median", "quarter 1", "quarter 2", "quarter 3", "quarter 4", "usable"]


def stacks(panels):
    """What the checkers look at, (7, N, N): mean and median stack, the night in four quarters (noise units, clipped)
    and the share of exposures usable at each pixel."""
    ep = panels[2:]
    ep = ep[[np.isfinite(q).any() for q in ep]] if len(ep) else ep
    out = [np.nan_to_num(panels[k] / (_noise(panels[k]) or np.nan), nan=0.0) for k in (0, 1)]
    out += [_combine(q) for q in np.array_split(ep, 4)]
    out.append(np.isfinite(ep).mean(0) * 10 if len(ep) else np.zeros((N, N)))
    return np.clip(np.stack(out), -5, 20).astype(np.float32)


# ---------------------------------------------------------------- answer key
def _is_known(x):
    return str(x).strip() not in ("", "--", "None", "0", "0.0", "nan")


def strong_enough(r, lh_min):
    """Would this track be a lead if it were unknown? status KNOWN hides the answer: a catalogue position next to a
    noise track of lh 6-9 is also KNOWN, with nothing to see in the picture. The cuts of vet.classify that can be
    redone from the table (not nobs and masks)."""
    from .vet import SPLIT_FRAC, SPLIT_NSIG
    half = all(float(r[f"lh_half{k}"]) >= min(float(r[f"exp_half{k}"]) - SPLIT_NSIG, SPLIT_FRAC * float(r[f"exp_half{k}"]))
               for k in (1, 2))
    return (float(r["lh"]) >= lh_min and float(r["psf_corr"]) >= 0.5 and float(r["frac_pos"]) >= 0.6
            and 0.3 < float(r["mean_med"]) < 3.0 and half)


def match_fakes(inj, cands):
    """Ids of the candidates that are an injected fake which passed the cuts: injection.ecsv has no id, so on the lh of
    the found track (saved with 2 decimals) and only when exactly one candidate fits."""
    lh = np.array([float(r["lh"]) for r in cands])
    out = {}
    for r in inj:
        if not bool(r["found"]) or not bool(r["passed"]):
            continue
        k = np.flatnonzero(np.abs(lh - float(r["lh"])) < 0.0051)
        if len(k) == 1:
            out[int(cands[int(k[0])]["id"])] = float(r["mag"])
    return out


def rows_of_run(d):
    """Answer-key rows of one run folder."""
    from .sanity import read_candidates
    from astropy.table import Table
    info = json.loads((d / "run.json").read_text())
    st = info.get("settings") or {}
    t = read_candidates(d / "candidates.ecsv")
    if not len(t) or "psf_corr" not in t.colnames:
        return []
    archived = (d / "ARCHIVED").exists()
    try:
        notes = json.loads((d / "notes.json").read_text())
    except (OSError, ValueError):
        notes = {}
    fakes, best = {}, {}
    if st.get("inject"):
        if not (d / "injection.ecsv").exists() or st.get("scramble"):
            return []
        fakes = match_fakes(Table.read(d / "injection.ecsv"), t)
    elif not st.get("scramble") and not archived:
        for r in t:
            if _is_known(r["known"]) and float(r["lh"]) > best.get(str(r["known"]), (0, 0))[0]:
                best[str(r["known"])] = (float(r["lh"]), int(r["id"]))
    lh_min = float(st.get("lh_min") or 10)
    good = {int(r["id"]) for r in t if strong_enough(r, lh_min)} if best else set()
    known = {i: name for name, (_, i) in best.items() if i in good}
    # the table is written by every search and revet; 'finished' is the last search
    done = float(info.get("finished") or (d / "candidates.ecsv").stat().st_mtime)
    out = []
    for r in t:
        cid, ok = int(r["id"]), str(r["status"]) in ("PASS", "UNCHECKED")
        note = notes.get(str(cid)) or {}
        src, stale = None, False
        if st.get("inject"):
            src = "fake" if cid in fakes else None
        elif st.get("scramble"):
            src = "scramble" if ok else None
        elif archived:
            src = None
        elif cid in known:
            src = "known"
        elif ok and not _is_known(r["known"]):
            lab = note.get("label")
            src = {"artefact": "junk", "keep": "keep"}.get(lab, None if lab else "lead")
            stale = bool(lab) and float(note.get("time") or 0) < done
        png = d / "cands" / f"{cid:04d}.png"
        if src is None or not png.exists():
            continue
        f = lambda k: float(r[k]) if k in t.colnames else np.nan
        num = {k: f(k) for k in NUMBERS if k in t.colnames}
        num["half_ratio1"] = f("lh_half1") / max(f("exp_half1"), 1e-3)
        num["half_ratio2"] = f("lh_half2") / max(f("exp_half2"), 1e-3)
        num["mag_above_limit"] = f("mag") - float(info.get("maglim_median") or np.nan)
        out.append(dict(run=d.name, id=cid, night=str(info.get("night") or ""), ccd=str(info.get("ccdnum") or ""),
                        src=src, stale=stale, extra=EXTRA in d.name, name=known.get(cid, ""), png=str(png),
                        numbers=[num.get(k, np.nan) for k in NUMBERS]))
    return out


def dataset(a):
    OUT.mkdir(exist_ok=True)
    rows, skipped, ab = [], {}, 0
    for d in sorted((DATA / "runs").iterdir()):
        if not (d / "candidates.ecsv").exists() or not (d / "run.json").exists():
            continue
        if "_ab-" in d.name:      # comparisons of settings: the same fakes and noise over and over, some still running
            ab += 1
            continue
        try:
            rows += rows_of_run(d)
        except Exception as e:
            skipped[d.name] = repr(e)[:200]
    stale = sum(r["stale"] for r in rows)
    rows = [r for r in rows if not r["stale"] and r["night"]]
    rng = np.random.default_rng(1)
    easy = lambda r: r["src"] == "fake" and not r["extra"] and r["numbers"][0] >= FAINT[-1]
    n_easy = sum(map(easy, rows))
    if n_easy > a.max_fakes:             # plenty of bright fakes: a random part will do; every faint one is kept
        p = a.max_fakes / n_easy
        rows = [r for r in rows if not easy(r) or rng.random() < p]
    X, keep = [], []
    for r in rows:
        try:
            X.append(stacks(read_sheet(r["png"])))
            keep.append(r)
        except Exception as e:
            skipped[f"{r['run']}#{r['id']}"] = repr(e)[:200]
    np.savez_compressed(OUT / "stacks.npz", x=np.stack(X))
    (OUT / "rows.json").write_text(json.dumps(keep))
    (OUT / "skipped.json").write_text(json.dumps(skipped, indent=1))
    print(f"{len(keep)} pictures; {stale} marks older than their run's last search left out; {len(skipped)} skipped; "
          f"{ab} settings-comparison runs not used")
    for s in ("known", "fake", "scramble", "junk", "keep", "lead"):
        q = [r for r in keep if r["src"] == s]
        print(f"  {s:9s} {len(q):6d} on {len({r['night'] for r in q})} nights"
              + (f", {len({r['name'] for r in q})} different" if s == "known" else "")
              + f", {sum(r['numbers'][0] < 14 for r in q)} below lh 14, {sum(r['extra'] for r in q)} from extra searches")


def load():
    rows = json.loads((OUT / "rows.json").read_text())
    return rows, np.load(OUT / "stacks.npz")["x"]


# ---------------------------------------------------------------- training
def lh_weights(lh, y, ref_lh):
    """Weights that give the real ones the same spread of scores (lh) as the leads under review: fakes and known
    asteroids are often far brighter, and 'bright = real' would be the easy but useless lesson."""
    edges = np.array([0, 10, 11, 12, 13, 14, 16, 18, 21, 25, 32, 50, 1e9])
    b, w = np.digitize(lh, edges), np.ones(len(lh))
    ref = np.bincount(np.digitize(ref_lh, edges), minlength=14) / len(ref_lh)
    for cls in (0, 1):
        m = y == cls
        h = np.bincount(b[m], minlength=14) / max(m.sum(), 1)
        w[m] = np.clip(ref[b[m]] / np.maximum(h[b[m]], 1e-6), 0.05, 10)
        w[m] /= w[m].sum() / 0.5
    return w * len(lh)


def fit_numbers(F, y, w, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
                                       random_state=seed).fit(F, y, sample_weight=w)
    return lambda G: m.predict_proba(G)[:, 1]


def fit_images(X, y, w, seed=0, epochs=14):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    c = X.shape[1]
    net = nn.Sequential(nn.Conv2d(c, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(48, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.Flatten(),
                        nn.Dropout(0.3), nn.Linear(64 * 36, 48), nn.ReLU(), nn.Dropout(0.3), nn.Linear(48, 1))
    A = torch.tensor(np.arcsinh(X))
    Y, W = torch.tensor(y, dtype=torch.float32), torch.tensor(w, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    n, bs = len(A), 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (n // bs + 1))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(n, generator=g).split(bs):
            if len(idx) < 2:
                continue
            q = A[idx]
            k = int(torch.randint(8, (1,), generator=g))          # turned and mirrored copies are equally valid
            q = torch.rot90(q, k % 4, (2, 3))
            q = q.flip(3) if k > 3 else q
            loss = (nn.functional.binary_cross_entropy_with_logits(net(q)[:, 0], Y[idx], reduction="none")
                    * W[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()

    def predict(Z):
        B = torch.tensor(np.arcsinh(Z))
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(sum(net(torch.rot90(b, k, (2, 3))) for k in range(4)) / 4)[:, 0].numpy()
                                   for b in B.split(1024)]) if len(B) else np.zeros(0)
    return predict


def folds(rows, k=5):
    """Fold number per row. Whole nights stay together, and so do the nights within 4 days of each other (the same
    asteroids and the same field come back there)."""
    from datetime import date
    days = sorted({r["night"][:10] for r in rows})
    group, last, g = {}, None, -1
    for d in days:
        o = date.fromisoformat(d).toordinal()
        g += last is None or o - last > 4
        group[d], last = g, o
    size = {}
    for r in rows:
        if r["src"] in REAL + FALSE and not r.get("extra"):       # extra searches never move a night to another fold
            size[group[r["night"][:10]]] = size.get(group[r["night"][:10]], 0) + 1
    load_, where = [0] * k, {}
    for q in sorted(range(g + 1), key=lambda q: -size.get(q, 0)):
        j = int(np.argmin(load_))
        where[q] = j
        load_[j] += size.get(q, 0) or 1
    return np.array([where[group[r["night"][:10]]] for r in rows])


def train(a):
    """Scores for every row from checkers that never saw its nights: once learning from everything, once (names with
    '-old') without the extra searches, to see what those add."""
    import torch
    torch.set_num_threads(a.threads)
    rows, X = load()
    src = np.array([r["src"] for r in rows])
    extra = np.array([bool(r.get("extra")) for r in rows])
    F = np.array([r["numbers"] for r in rows], dtype=float)
    y = np.where(np.isin(src, REAL), 1, 0)
    use, f = np.isin(src, REAL + FALSE), folds(rows)
    ref = F[np.isin(src, ("lead", "junk", "keep")), 0]
    S = {}
    for tag, part in (("", use), ("-old", use & ~extra)) if extra.any() else (("", use),):
        num, img = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        for j in range(5):
            tr, te = part & (f != j), f == j
            if not te.any() or len(set(y[tr])) < 2:
                continue
            w = lh_weights(F[tr, 0], y[tr], ref)
            num[te] = fit_numbers(F[tr], y[tr], w)(F[te])
            img[te] = np.mean([fit_images(X[tr], y[tr], w, seed=k)(X[te]) for k in range(a.seeds)], axis=0)
            print(f"fold {j}{tag}: {tr.sum()} to learn from, {te.sum()} unseen", flush=True)
        S.update({"numbers" + tag: num, "images" + tag: img, "both" + tag: (num + img) / 2})
    (OUT / "scores.json").write_text(json.dumps(dict(fold=f.tolist(), **{k: v.tolist() for k, v in S.items()})))


# ---------------------------------------------------------------- local LLM
def picture(x, scale=9):
    """The six stacks as one labelled PNG (2 x 3), brighter = more light."""
    from PIL import Image, ImageDraw
    s, pad = N * scale, 22
    im = Image.new("L", (3 * (s + 8), 2 * (s + pad)), 0)
    dr = ImageDraw.Draw(im)
    names = ["mean", "median", "1st quarter", "2nd quarter", "3rd quarter", "4th quarter"]
    for k, name in enumerate(names):
        r, c = divmod(k, 3)
        g = np.clip((x[k] + 2) / 10, 0, 1) * 255
        im.paste(Image.fromarray(g.astype(np.uint8)).resize((s, s), Image.NEAREST), (c * (s + 8), r * (s + pad) + pad))
        dr.text((c * (s + 8) + 4, r * (s + pad) + 5), name, fill=255)
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


PROMPT = """You check candidate asteroids. Many telescope images of one night were shifted along the candidate's motion and \
added up. Each picture shows six small stacks centred on the candidate: mean and median of the whole night, and the \
night cut into four quarters.
Real: a compact round dot, or for a fast one a straight even streak, exactly in the centre of mean and median, and some \
light in the centre in most quarters. It may be faint: a quarter with too few images can look empty.
False: light in only one quarter, an uneven smear, a line running out of the picture, a blob off centre, the edge of a \
star or a masked area, or only random noise in the centre.
Answer with JSON only: {"real": <0-100, how likely it is real>, "why": "<at most 12 words>"}"""


def sample(a):
    """The leads all checkers are compared on, and the LLM's example pictures (from other nights than the test)."""
    rows, _ = load()
    f, rng = folds(rows), np.random.default_rng(7)
    lh = np.array([r["numbers"][0] for r in rows])
    src = np.array([r["src"] for r in rows])
    ref = lh[np.isin(src, ("lead", "junk", "keep"))]
    ex_fold = a.example_fold
    pick = {}
    for s, n in (("known", a.n), ("fake", a.n), ("scramble", a.n), ("junk", a.n), ("keep", a.n // 2)):
        k = np.flatnonzero((src == s) & (f != ex_fold))
        w = lh_weights(lh[k], np.zeros(len(k)), ref)
        pick[s] = rng.choice(k, min(n, int((w > 0).sum())), replace=False, p=w / w.sum()).tolist()
    ex = []
    for s, n in (("known", 4), ("fake", 3), ("junk", 5), ("scramble", 3)):
        k = np.flatnonzero((src == s) & (f == ex_fold) & (lh < np.percentile(ref, 90)))
        ex += rng.choice(k, min(n, len(k)), replace=False).tolist()
    rng.shuffle(ex)
    test = [int(i) for v in pick.values() for i in v]
    rng.shuffle(test)
    (OUT / "sample.json").write_text(json.dumps(dict(test=test, examples=[int(i) for i in ex])))
    print({k: len(v) for k, v in pick.items()}, "examples:", [rows[i]["src"] for i in ex])


def ask(url, model, content, timeout=180):
    """One question to an OpenAI-style server on this machine; {} when the answer is unusable."""
    if not url.startswith(("http://127.0.0.1", "http://localhost")):
        raise ValueError("the model must run on this machine")
    body = dict(model=model, temperature=0, seed=1, max_tokens=120, messages=[dict(role="user", content=content)],
                response_format=dict(type="json_object"), chat_template_kwargs=dict(enable_thinking=False))
    rq = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                {"Content-Type": "application/json"})
    txt = json.loads(urllib.request.urlopen(rq, timeout=timeout).read())["choices"][0]["message"]["content"]
    return parse_answer(txt)


def parse_answer(txt):
    try:
        q = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
        v = float(q["real"])
        return dict(real=v / 100, why=str(q.get("why", ""))[:200]) if 0 <= v <= 100 else {}
    except (ValueError, KeyError, TypeError):
        return {}


def llm(a):
    """Asks the model about every lead of the sample; can be stopped and started again. The caller holds the GPU lock."""
    rows, X = load()
    s = json.loads((OUT / "sample.json").read_text())
    f = OUT / f"llm_{a.tag}.jsonl"
    done = {json.loads(q)["i"] for q in f.read_text().splitlines()} if f.exists() else set()
    img = lambda i: dict(type="image_url", image_url=dict(
        url="data:image/png;base64," + base64.b64encode(picture(X[i])).decode()))
    head = [dict(type="text", text=PROMPT)]
    for i in s["examples"][:a.examples]:
        head += [img(i), dict(type="text", text="This one is " + ("real." if rows[i]["src"] in REAL else "false."))]
    todo = [i for i in s["test"] if i not in done][:a.limit]
    t0 = time.time()
    with open(f, "a") as out:
        for i in todo:
            t = time.time()
            if t - t0 > a.minutes * 60:
                break
            try:
                r = ask(a.url, a.model, head + [dict(type="text", text="Now judge this one:"), img(i)])
            except OSError as e:
                raise SystemExit(f"model server: {e!r}")
            out.write(json.dumps(dict(i=i, sec=round(time.time() - t, 2), **r)) + "\n")
            out.flush()
    left = len(s["test"]) - len({json.loads(q)["i"] for q in f.read_text().splitlines()})
    print(f"{left} leads left")


# ---------------------------------------------------------------- comparison
def auc(real, false):
    """Chance that a real one scores higher than a false one (0.5 = guessing, 1 = perfect)."""
    if not len(real) or not len(false):
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([real, false]))
    return float((r[:len(real)].sum() - len(real) * (len(real) + 1) / 2) / (len(real) * len(false)))


def judge(score, src, lh, fold, lose=0.01, count=None):
    """Junk caught when at most `lose` of the real ones may be called junk. The cut for a fold comes from the OTHER
    folds, so it is never tuned on the leads it is applied to. count: the rows to report on (default all); the
    others only help to set the cut."""
    count = np.ones(len(score), bool) if count is None else count
    score = np.where(np.isfinite(score), score, 0.5)           # no usable answer = "don't know"
    real, false = np.isin(src, REAL), np.isin(src, FALSE)
    call, step = np.zeros(len(score), bool), np.digitize(lh, FAINT)
    for j in np.unique(fold):
        for b in range(len(FAINT) + 1):
            ref = score[real & (fold != j) & (step == b)]
            if len(ref) >= MIN_REAL:
                m = (fold == j) & (step == b)
                call[m] = score[m] < np.quantile(ref, lose, method="lower")
    real, false, call, src, step, lh, score = (v[count] for v in (real, false, call, src, step, lh, score))
    pct = lambda m: (int(call[m].sum()), int(m.sum()))
    faint = lh < 14
    return dict(auc=auc(score[real], score[false]), auc_faint=auc(score[real & faint], score[false & faint]),
                **{s: pct(src == s) for s in REAL + FALSE + ("keep", "lead")},
                steps=[dict(lh=f"{lo}-{hi}", real=pct(real & (step == b)), false=pct(false & (step == b)),
                            lead=pct((src == "lead") & (step == b)))
                       for b, (lo, hi) in enumerate(zip((10,) + FAINT, FAINT + ("",)))])


def report(a):
    rows, _ = load()
    sc = json.loads((OUT / "scores.json").read_text())
    src = np.array([r["src"] for r in rows])
    lh = np.array([r["numbers"][0] for r in rows])
    fold = np.array(sc["fold"])
    extra = np.array([bool(r.get("extra")) for r in rows])
    models = {k: np.array(v, dtype=float) for k, v in sc.items() if k != "fold"}
    sub = None
    if (OUT / "sample.json").exists():
        sub = np.array(json.loads((OUT / "sample.json").read_text())["test"])
    # '-old' checkers get their cut without the extra searches too: exactly what round 2 could do
    use = lambda k: ~extra if k.endswith("-old") else np.ones(len(rows), bool)
    res = {}
    for name, count in [("all", ~extra)] + ([("extra searches", extra)] if extra.any() else []):
        res[name] = {k: judge(v[use(k) | count], src[use(k) | count], lh[use(k) | count], fold[use(k) | count], a.lose,
                              count[use(k) | count]) for k, v in models.items()}
    if a.sample_from:                    # the leads of an earlier comparison, found back by run and id
        d = Path(a.sample_from)
        old = json.loads((d / "rows.json").read_text())
        want = {(old[i]["run"], old[i]["id"]) for i in json.loads((d / "sample.json").read_text())["test"]}
        c = np.array([(r["run"], r["id"]) in want for r in rows])
        print(f"{c.sum()} of the {len(want)} leads of the earlier comparison found back")
        res["earlier sample"] = {k: judge(v[use(k)], src[use(k)], lh[use(k)], fold[use(k)], a.lose, c[use(k)])
                                 for k, v in models.items()}
    if sub is not None:
        for f in sorted(OUT.glob("llm_*.jsonl")):
            v = np.full(len(rows), np.nan)
            ans = [json.loads(q) for q in f.read_text().splitlines()]
            for q in ans:
                v[q["i"]] = q.get("real", np.nan)
            models[f.stem] = v
            print(f"{f.stem}: {len(ans)} answers, {sum('real' not in q for q in ans)} unusable, "
                  f"median {np.median([q['sec'] for q in ans]):.1f} s")
        res["sample"] = {k: judge(v[sub], src[sub], lh[sub], fold[sub], a.lose) for k, v in models.items()}
    for name, q in res.items():
        print(f"\n{name}: called junk / total, cut set to lose {a.lose:.0%} of the real ones on other nights")
        for k, v in q.items():
            print(f"  {k:12s} AUC {v['auc']:.3f} (faint {v['auc_faint']:.3f})  "
                  + "  ".join(f"{s} {c}/{n}" for s, x in v.items() if isinstance(x, tuple) for c, n in [x] if n))
            for q in v["steps"]:
                print(f"      lh {q['lh']:6s} " + "  ".join(f"{s} {q[s][0]}/{q[s][1]}" for s in ("real", "false", "lead")))
    (OUT / "report.json").write_text(json.dumps(res, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(prog="hunt.leadcheck", description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("dataset")
    q.add_argument("--max-fakes", type=int, default=3000)
    q = sp.add_parser("train")
    q.add_argument("--threads", type=int, default=4)
    q.add_argument("--seeds", type=int, default=3)
    q = sp.add_parser("sample")
    q.add_argument("--n", type=int, default=200)
    q.add_argument("--example-fold", type=int, default=0)
    q = sp.add_parser("llm")
    q.add_argument("--url", default="http://127.0.0.1:8080")
    q.add_argument("--model", default="local")
    q.add_argument("--tag", required=True)
    q.add_argument("--examples", type=int, default=15)
    q.add_argument("--limit", type=int, default=10 ** 6)
    q.add_argument("--minutes", type=float, default=1e6, help="stop after this long; the next call goes on")
    q = sp.add_parser("report")
    q.add_argument("--lose", type=float, default=0.01)
    q.add_argument("--sample-from", help="folder of an earlier round: also report on its test leads")
    a = p.parse_args(argv)
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
