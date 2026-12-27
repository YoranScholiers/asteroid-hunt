"""Read-only public copy of the results as a website: JSON data + a few pages that draw it in the browser.

    python -m hunt export-site [--out /data/site]

Data (data/): site.json (finds, totals, one row per night, objects seen on several nights), leads.json (every lead
for search and filter), nights/<night>.json (every search of that night), objects/<key>-<id>.json (every sighting of
one lead). Pages: index.html (Results, with lead search/filter), night.html?d=<night>, object.html?k=<key>&id=<id>,
drawn by app.js (hunt/site_app.js); Method and Testing stay plain HTML. Old addresses (nights/<night>.html,
objects/<run>-<id>.html) redirect. Runs appear under a salted key, never by name (names hold the field centre).
Still plain files: no server code, nothing to attack. Only files whose content changed are rewritten.

Meant to be served by a plain web server (e.g. nginx, see deploy/) and exposed to the internet. Deliberately leaves out
everything that is private or could be misused:
  * sky positions, times and motion directions of UNCONFIRMED candidates (status PASS/UNCHECKED/low/DUP): someone
    could otherwise report possible discoveries to the MPC first. Shown: images, brightness, speed, score.
    Known (catalogued) and already-reported objects are shown in full.
  * review notes, logs, settings, file paths, job queue, archived runs.

The "Finds" section comes from $DATA_DIR/finds.json, edited by hand (not by the pipeline): a list of {title, text, status
(reported|confirmed|candidate|dropped), status_text, image: {run, id}, optional checks_text and
checks: [{run, file (a runs/<run>/recovery/*.png), caption}]}. Never put positions in it.
Without the file the section is left out.

Only writes inside --out, and only deletes files inside it if it carries this exporter's marker file.
"""
import datetime as dt
import hashlib
import html
import json
import shutil
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

from .sanity import read_candidates

RUNS = Path("/data/runs")
LINKS = Path("/data/links/links.ecsv")
FINDS = Path("/data/finds.json")
VALID = Path("/data/validation")
MARKER = ".asteroid-hunt-site"
CONFIRMED = ("KNOWN", "REPORTED")
LEADS = ("PASS", "UNCHECKED")

NOTES = {   # sanity-check code -> (short note, explanation)
    "many_candidates": ("many false alarms", "Far more unconfirmed detections than usual: mostly noise or artefacts."),
    "search_limit": ("search capped", "The search kept only its best results, so some faint objects may be missing."),
    "odd_directions": ("image artefacts", "Many detections move unlike the known asteroids in the same field: a sign "
                                          "of streaks or bad pixels."),
    "impossible_motion": ("impossible directions", "Some slow detections move in a way no distant object can at that "
                                                  "place and date: almost certainly artefacts."),
    "background": ("bright sky", "Moonlight or twilight brightened the sky, so the search could not go as faint."),
    "known_check_failed": ("catalogue offline", "The known-object lookup failed at the time of the search."),
}

CSS = """
*{box-sizing:border-box}html{background:#fff;color:#111}
body{margin:0;font:16px/1.6 "Inter","Helvetica Neue",Helvetica,Arial,sans-serif;-webkit-font-smoothing:antialiased}
.w{max-width:880px;margin:0 auto;padding:56px 28px 80px}a{color:#111}
header{display:flex;justify-content:space-between;align-items:baseline;gap:20px;flex-wrap:wrap;margin-bottom:64px}
header b a{text-decoration:none;font-weight:600}header nav a{text-decoration:none;margin-left:22px;font-size:15px}
header nav a.on{text-decoration:underline;text-underline-offset:4px}
.intro{font-size:26px;line-height:1.35;letter-spacing:-.01em;max-width:720px;margin:0 0 64px}
.intro em{font-style:normal;color:#c8102e}
h1{font-size:30px;font-weight:600;letter-spacing:-.01em;margin:0 0 8px}
h2{font-size:13px;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:#777;margin:64px 0 20px}
h3{font-size:18px;font-weight:600;margin:0 0 10px}
p{margin:0 0 14px}.mute{color:#777}.small{font-size:14px}.red{color:#c8102e}
.find{display:grid;grid-template-columns:120px 1fr;gap:24px;padding:22px 0;border-top:1px solid #e5e5e5}
.finds .find:last-child{border-bottom:1px solid #e5e5e5}.find h3{margin-bottom:4px}.find p{margin:0 0 8px;color:#333}
.st{font-size:14px;color:#777}.dim{opacity:.45}a.plain{text-decoration:none}a.plain:hover{text-decoration:underline}
.thumbs a:target{outline:2px solid #c8102e;outline-offset:4px;color:#111}
img.px{image-rendering:pixelated;display:block;background:#111}
.find img.px{width:120px;height:120px}
.checks{display:flex;gap:14px;flex-wrap:wrap;margin:4px 0 10px}.checks figure{margin:0;width:84px}
.checks img.px{width:84px;height:84px}.ok{color:#1a7f37}
.pairs{display:flex;flex-wrap:wrap;gap:18px 34px}.pair{display:flex;gap:10px;align-items:flex-start}
.pair>a{font-size:14px;width:44px;padding-top:4px;text-decoration:none}.pair figure{margin:0;width:96px}
.pair img.px{width:96px;height:96px}.nothing{width:96px;height:96px;background:#d6d6d6;color:#555;font-size:11px;line-height:1.3;display:flex;align-items:center;justify-content:center;text-align:center;padding:6px;box-sizing:border-box}.pair figcaption{font-size:12px;color:#777;line-height:1.3;margin-top:4px}.checks figcaption{font-size:12px;color:#777;line-height:1.3;margin-top:4px}
.nums{display:grid;grid-template-columns:repeat(4,1fr);gap:24px}
.nums div{font-size:14px;color:#777}.nums b{display:block;font-size:34px;font-weight:500;color:#111;letter-spacing:-.02em;
 font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;margin:0 0 12px}
th{text-align:left;font-weight:500;color:#777;padding:0 10px 8px 0;border-bottom:1px solid #111}
td{padding:9px 10px 9px 0;border-bottom:1px solid #eee}.r{text-align:right}td.m{color:#999}
.search{padding:28px 0;border-top:1px solid #e5e5e5}
.thumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(92px,1fr));gap:16px 14px;margin:14px 0}
.thumbs a{text-decoration:none;font-size:12px;color:#777;line-height:1.35}.thumbs img.px{width:100%;aspect-ratio:1;margin-bottom:4px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:6px 20px;margin:0 0 14px;font-size:15px}dt{color:#777}dd{margin:0}
footer{margin-top:80px;font-size:13px;color:#999}
.thumbs a.hl{outline:2px solid #c8102e;outline-offset:4px;color:#111}
.filters{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 14px}
.filters input,.filters select,button.more{font:inherit;font-size:14px;padding:6px 10px;border:1px solid #ccc;
 border-radius:6px;background:#fff;color:#111}.filters input{flex:1 1 180px}

.col{flex-direction:column}.col .pair>b{width:60px;flex:none}.col figure{width:auto;display:flex;gap:14px}
.col figcaption{margin-top:0;font-size:13px;max-width:420px}button.more{cursor:pointer;margin-top:6px}th.s{cursor:pointer;user-select:none}th.s:hover{color:#111}
@media(max-width:640px){.w{padding:28px 20px 60px}header{margin-bottom:40px}header nav a{margin:0 16px 0 0}
 .intro{font-size:21px;margin-bottom:44px}.find{grid-template-columns:72px 1fr;gap:16px}.find img.px{width:72px;height:72px}
 .nums{grid-template-columns:1fr 1fr}.m{display:none}}
"""


def _e(x):
    return html.escape("" if x is None else str(x))


def _f(x, d=1):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(x) else f"{x:.{d}f}"


def _date(s):
    try:
        return dt.date.fromisoformat(str(s)[:10]).strftime("%-d %b %Y")
    except ValueError:
        return str(s)


def _ver(text):
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def _page(title, body, depth=0, on="", app=False):
    up = "../" * depth
    # versioned addresses: the CDN in front of the site lets browsers keep .js/.css for hours, so a changed file
    # must get a new address (the pages themselves are never cached)
    if app:
        body += f'<script src="{up}app.js?v={_ver(APP.read_text())}" defer></script>'
    nav = "".join(f'<a class="{"on" if k == on else ""}" href="{up}{k}.html">{v}</a>'
                  for k, v in (("index", "Results"), ("method", "Method"), ("testing", "Testing"), ("status", "Status")))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>{_e(title)}</title><link rel="stylesheet" href="{up}style.css?v={_ver(CSS)}"></head>
<body><div class=w><header><b><a href="{up}index.html">Asteroid Hunt</a></b><nav>{nav}</nav></header>
{body}
<footer>Images: Dark Energy Camera (NOIRLab Astro Data Archive) and Zwicky Transient Facility (IRSA).
Positions of unconfirmed detections are withheld. Updated {time.strftime('%-d %B %Y', time.gmtime())}.</footer>
</div></body></html>"""


def _table(headers, rows, right=(), muted=()):
    cls = lambda i: " ".join(c for c, s in (("r", right), ("m", muted)) if i in s)
    h = "".join(f'<th class="{cls(i)}">{_e(x)}</th>' for i, x in enumerate(headers))
    b = "".join("<tr>" + "".join(f'<td class="{cls(i)}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def _is_calib(i):
    s = i.get("settings", {})
    return bool(s.get("inject") or s.get("scramble"))


def _night(i):
    return str(i.get("night") or i.get("settings", {}).get("start") or "")[:10]


def _kind(i):
    v = i.get("settings", {}).get("vmin_arcsec_h")
    if v is not None:
        return "asteroids" if float(v) >= 6 else "distant objects"
    return {"tno": "distant objects", "mba": "asteroids"}.get(i.get("mode"), i.get("mode") or "")


_const_cache = {}


def _where(i):
    if i.get("ra") is not None and i.get("dec") is not None:
        k = (round(float(i["ra"]), 2), round(float(i["dec"]), 2))
        if k not in _const_cache:
            from astropy.coordinates import SkyCoord, get_constellation
            _const_cache[k] = str(get_constellation(SkyCoord(k[0], k[1], unit="deg")))
        return _const_cache[k]
    if i.get("field") is not None:
        return f"ZTF field {i['field']}"
    return ""


def _detector(i):
    if i.get("survey") == "cfht":
        return f"CFHT MegaCam detector {i.get('ccdnum')}"
    if i.get("survey") == "decam" or i.get("ccdnum") is not None:
        return f"DECam detector {i.get('ccdnum')}"
    if i.get("field") is not None:
        return f"ZTF field {i.get('field')}, CCD {i.get('ccd')}, quadrant {i.get('qid')}"
    return ""


def _stamp(src, dst):
    """Crop the stacked ('mean') panel out of a candidate mosaic PNG (bottom-left square, see vet.plot_candidate)
    and save it as a small image (white object on dark sky, contrast stretched)."""
    from PIL import Image, ImageOps
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return True
    try:
        im = Image.open(src).convert("L")
        w, h = im.size
        n = int(round(25 * w / (12 * 27)))       # 25-px stamps on a 27-px grid, 12 columns
        ImageOps.autocontrast(im.crop((0, h - n, n, h)), cutoff=1).save(dst)
        return True
    except Exception:
        return False


def _site_sheet(png, dst):
    """The lead's picture sheet for the site: cands/<id>_site.png (vet.plot_site_sheet: stacks, partial stacks and
    only the single images that are clear and deep enough) when the run has one; for runs made before it, only the
    two stacks cropped from the full sheet (single images there are unscored: blanked or too shallow ones mislead).
    The full sheet stays in the run (dashboard)."""
    site = png.with_name(png.stem + "_site.png")
    if site.exists():
        _copy(site, dst)
        return True
    from PIL import Image
    if dst.exists() and dst.stat().st_mtime >= png.stat().st_mtime:
        return True
    try:
        im = Image.open(png).convert("L")
        w, h = im.size
        n = int(round(25 * w / (12 * 27)))       # same grid as _stamp: mean and median are the first two tiles
        g = int(round(27 * w / (12 * 27)))
        im.crop((0, h - n, g + n, h)).resize((4 * (g + n), 4 * n), Image.NEAREST).save(dst)
        return True
    except Exception:
        return False


def _load_runs():
    real, calib = [], []
    for d in sorted(RUNS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        rj = d / "run.json"
        if not d.is_dir() or not rj.exists() or (d / "ARCHIVED").exists():
            continue
        try:
            i = json.loads(rj.read_text())
        except ValueError:
            continue
        if i.get("status") == "incomplete":
            continue
        if "flags" not in i:          # runs made before the sanity checks existed
            from . import sanity
            sanity.update(d, log=lambda *a: None)
            i = json.loads(rj.read_text())
        i["_dir"] = d
        if _is_calib(i):
            calib.append(i)
            continue
        c = read_candidates(d / "candidates.ecsv") if (d / "candidates.ecsv").exists() else None
        i["_cands"] = c
        if c is not None:             # count from the list itself (older run.json could be stale)
            st = np.asarray(c["status"]).astype(str)
            i["n_pass"] = int(np.isin(st, LEADS).sum())
            if "known" in c.colnames:
                i["known_recovered"] = sorted({str(k) for k, s_ in zip(c["known"], st)
                                               if s_ == "KNOWN" and str(k) not in ("", "--", "None")})
        real.append(i)
    # the same night + detector + kind searched more than once (reruns with other settings): keep the newest
    seen, keep, alias = {}, [], {}
    for i in real:                    # newest first
        k = (i.get("survey"), _night(i), i.get("ccdnum") or (i.get("field"), i.get("ccd"), i.get("qid")), _kind(i))
        if k not in seen:
            seen[k] = i
            keep.append(i)
        else:
            alias[i["_dir"].name] = seen[k]     # an older run of the same search -> the one that is shown
    return keep, calib, alias


def _shown(run, cid, alias):
    """(run, id) of a candidate as shown on the night pages: older reruns map to the shown run's candidate at the
    same position (within 2"), since the night page only shows the newest run of each search."""
    if run not in alias:
        return run, cid
    k = alias[run]
    try:
        a = read_candidates(RUNS / run / "candidates.ecsv")
        b = k["_cands"]
        r = a[a["id"] == cid][0]
        d = np.hypot(((np.asarray(b["ra_mid"], float) - float(r["ra_mid"]) + 180) % 360 - 180) * np.cos(np.radians(float(r["dec_mid"]))),
                     np.asarray(b["dec_mid"], float) - float(r["dec_mid"])) * 3600
        j = int(np.argmin(d))
        return (k["_dir"].name, int(b["id"][j])) if d[j] < 2.0 else (None, None)
    except Exception:
        return None, None


GROUP = {0: "new", 1: "two", 2: "known", 3: "single", 4: "weak", 5: "artefact"}   # status rank -> filter group


def _num(x, d=1):
    """Rounded float for the JSON data, or None."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, d) if np.isfinite(x) else None


def _copy(src, dst):
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        shutil.copy2(src, dst)


def _lead_status(night, cid, lh, fol, ident, bad, codes):
    """(rank, text, css class): the one thing that matters most about a lead."""
    from .sanity import WEAK_LH
    fl = fol.get(cid, [])
    rec = [fu for fu in fl if fu["verdict"] == "recovered" and fu["night"] != night]   # other nights
    idt = ident.get(cid, "")
    seen = f"{len({night} | {fu['night'] for fu in rec})} nights"
    if cid in bad:
        return 5, "artefact (impossible motion)", "mute"
    if rec:
        if any(fu.get("duplicate") for fu in fl):
            return 1, f"{seen} · possible prior report", "mute"
        sa = next((fu["same_as"] for fu in rec if fu["same_as"] and "unknown there too" not in fu["same_as"]),
                  rec[0]["same_as"])
        who = sa.split(", ", 1)[1] if sa.startswith("= #") and ", " in sa else (sa.split(" (")[0] if sa else "")
        if who and who != "unknown there too":
            return 1, f"{seen} · {_short_id(who)}", "mute"
        if idt and idt != ID_NEW:
            return 1, f"{seen} · {_short_id(idt)}", "mute"
        if not idt or any(fu.get("checked") is False for fu in rec):
            return 1, f"{seen} · checks incomplete", "mute"
        return 0, f"{seen} · new?", "red"
    if idt and idt not in (ID_NEW, "identity check incomplete"):
        return 2, _short_id(idt), "mute"
    if "weak_candidates" in codes and lh < WEAK_LH:
        return 4, "weak: likely noise", "mute"
    for v in ("inconclusive", "unclear", "taken", "not seen", "too far apart"):
        fu = next((fu for fu in fl if fu["verdict"] == v), None)
        if fu and v == "too far apart":     # no real look (more than ~1 day for an asteroid): said plainly
            return 3, f"{_day(fu['night'])} too far apart to check", "mute"
        if fu:
            return 3, f"{FOLLOW_WORDS[v]} {_day(fu['night'])}", "mute"
    return 3, "not in JPL/MPC" if idt == ID_NEW else (idt or "not checked"), "mute"


def _search_data(i, out, imgs):
    """One search (detector + speed range) of a night -> (block for the night page, [leads], {object key: data}).
    Images go to out/img/ under the run's site key: no run names (they hold the field centre) in public names.
    Leads carry brightness, speed, score and status only: never a position or time."""
    d, c = i["_dir"], i.get("_cands")
    k, night = _key(d.name), _night(i)
    s = i.get("settings", {})
    speeds = (f"{_f(s.get('vmin_arcsec_h'), 0)}–{_f(s.get('vmax_arcsec_h'), 0)}″ per hour"
              if s.get("vmin_arcsec_h") is not None else "")
    known = i.get("known_recovered") or []
    missed = i.get("known_missed") or []
    dm = float((i.get("photcal") or {}).get("dm") or 0.0)      # PS1 correction of the pipeline zero point

    def mag(v):
        try:
            return float(v) + dm
        except (TypeError, ValueError):
            return v
    dl = [("Looking for", _kind(i) + (f", {speeds}" if speeds else "")),
          ("Images", f"{i.get('epochs')} in filter {i.get('filter')}" if i.get("filter") else i.get("epochs")),
          ("Depth", f"magnitude {_f(mag(i.get('maglim_median')), 1)} in a single image"
                    + (" (corrected against catalogue stars)" if abs(dm) > 0.3 else "")),
          ("Known objects", f"{len(known)} found again" + (f", {len(missed)} expected but missed" if missed else "")),
          ("Leads", i.get("n_pass", 0))]
    # flag messages can hold numbers and lead ids: only the fixed texts in NOTES are published
    notes = [list(NOTES[f["code"]]) for f in i.get("flags") or [] if f["level"] == "warn" and f["code"] in NOTES]
    blk = dict(k=k, title=f"{_detector(i)} · {_kind(i)}", dl=[[a, str(b)] for a, b in dl], notes=notes,
               known=[], leads=[], pairs=[])
    if c is None:
        return blk, [], {}
    st = np.asarray(c["status"]).astype(str)
    g = lambda r, col: r[col] if col in c.colnames else None
    leads = [r for r, s_ in zip(c, st) if s_ in LEADS]
    conf = [r for r, s_ in zip(c, st) if s_ in CONFIRMED]
    seen = set()
    for r in sorted(conf, key=lambda r: -float(g(r, "lh") or 0)):   # one row per object: its strongest track
        name = str(r["known"]) if "known" in c.colnames and str(r["known"]) not in ("", "--") else ""
        if not name and "mpc_dup_desig" in c.colnames and str(r["mpc_dup_desig"]) not in ("", "--"):
            name = str(r["mpc_dup_desig"])
        if name and name in seen:
            continue
        seen.add(name)        # known (catalogued) or already reported: positions may be shown
        blk["known"].append([name or "reported earlier", _num(mag(g(r, "mag")), 1), _num(g(r, "rate_arcsec_h"), 1),
                             _num(g(r, "ra_mid"), 4), _num(g(r, "dec_mid"), 4), _num(g(r, "mjd_mid"), 4)])
    if not leads:
        return blk, [], {}
    (out / "img").mkdir(parents=True, exist_ok=True)
    ident = _identity(d)
    codes = {f.get("code"): f.get("msg", "") for f in i.get("flags") or []}
    import re as _re
    bad = {int(x) for x in _re.findall(r"#(\d+)", codes.get("impossible_motion", "").split(")")[0])}
    fol = _followups(d)
    lh_of = lambda r: float(g(r, "lh") or 0)
    out_leads, objs, pairs = [], {}, []
    for r in sorted(leads, key=lambda r: (_lead_status(night, int(r["id"]), lh_of(r), fol, ident, bad, codes)[0],
                                          -lh_of(r))):
        cid = int(r["id"])
        rank, txt, cls = _lead_status(night, cid, lh_of(r), fol, ident, bad, codes)
        png = d / "cands" / f"{cid:04d}.png"
        small = full = None
        if png.exists():
            full, sn = f"{k}_{cid:04d}_sheet.png", f"{k}_{cid:04d}_s.png"   # new name: old copies were unscored
            if _site_sheet(png, out / "img" / full):
                imgs.add(full)
            else:
                full = None
            if _stamp(png, out / "img" / sn):
                small = sn
                imgs.add(sn)
        lead = dict(k=k, id=cid, night=night, day=_day(night), kind=_kind(i), det=_detector(i), where=_where(i),
                    mag=_num(mag(g(r, "mag")), 1), rate=_num(g(r, "rate_arcsec_h"), 1), score=_num(g(r, "lh"), 0),
                    st=txt, cls=cls, grp=GROUP[rank], rank=rank, img=small, full=full,
                    **_evidence(i, fol.get(cid, [])))
        out_leads.append(lead)
        objs[f"{k}-{cid}"] = _object_data(i, r, cid, fol.get(cid, []), out, mag, imgs, lead)
        for fu in fol.get(cid, []):
            if fu["verdict"] in ("recovered", "inconclusive") and fu["png"] is not None and small \
                    and fu.get("usable", True):
                pairs.append((cid, small, fu))
    blk["leads"] = out_leads
    # grouped: each lead's discovery image next to its image on the other night
    for cid, a, fu in sorted(pairs, key=lambda p: (p[2]["verdict"] != "recovered", p[0])):
        b = f"fu_{k}_{fu['png'].stem}.png"
        if not _recovery_stamp(fu["png"], out / "img" / b):
            continue
        imgs.add(b)
        where = f" · CCD {fu['ccd']}" if fu["ccd"] else ""
        blk["pairs"].append(dict(id=cid, a=a, b=b, cap0=f"{_day(night)} · found",
                                 cap1=f"{_day(fu['night'])}{where} · "
                                      + (BRIGHT_SHORT if _is_bright(fu) else FOLLOW_WORDS[fu['verdict']]),
                                 same=fu["same_as"] or ""))
    return blk, out_leads, objs


# ---- evidence: how sure we are that a lead is a real object ------------------------------------------------------
CLEAR_SNR = 7          # a sighting counts from this S/N (the follow-up's own 'recovered' needs ~5)
STRONG_SNR = 10
NOISY_SNR = 20         # on a noisy detector a sighting only counts from this S/N (fakes there reach ~14)
VERY_CLEAR = 25        # one sighting this clear on another night is enough on its own
NOISY_FA = 10          # a detector/night whose scrambled-time test let through this many false alarms is 'noisy'
LEVELS = ("strong", "good", "weak", "one night")
TRUST = {}             # (night, ccd, kind) -> false alarms in the scrambled-time test there (set by export())


def _trust(calib):
    """(night, ccd, kind) -> false alarms of the scrambled-time tests on that detector and night (the most of
    several seeds). Detectors never tested are simply missing."""
    out = {}
    for i in calib:
        if not i.get("settings", {}).get("scramble") or i.get("ccdnum") is None:
            continue
        f = i["_dir"] / "candidates.ecsv"
        try:
            n = int(np.isin(np.asarray(read_candidates(f)["status"]).astype(str), LEADS).sum()) if f.exists() else 0
        except Exception:
            continue
        k = (_night(i), int(i["ccdnum"]), _kind(i))
        out[k] = max(out.get(k, 0), n)
    return out


def _evidence(i, fol):
    """Evidence for one lead from all its sightings (discovery + follow-up looks), as plain fields:
    ev = strong | good | weak | one night, sightings (separate night+filter detections), nights, filters,
    best S/N on another night, independent (the other night's own blind search found it too), noisy (its
    other-night sightings are only on detectors whose scrambled test let many false alarms through), why (words).
    On a noisy detector a sighting only counts from S/N 20 (the 1 Sep CCD 35 test let fakes through and its
    leads were found again at S/N 6-14).
      strong: seen on another night clearly (S/N >= 10) in >= 2 filters, or once clearly AND found there
              independently by that night's own search, or once very clearly (S/N >= 25)
      good:   seen on another night (S/N >= 7, or found there independently)
      weak:   other-night sightings only on noisy detectors below S/N 20, or found again but only faintly (S/N < 7)
    dates = every night it was seen on: the one count of nights used all over the site (_count_nights adds the nights
    on which the searches found the same object by themselves).
    Checked 2026-12-14 on known asteroids found again by the follow-ups (all strong or good) and the CCD 35 leads
    (all weak)."""
    night0, ccd0, kind = _night(i), i.get("ccdnum"), _kind(i)
    seen = {(night0, str(i.get("filter") or ""))}           # the discovery itself
    faint = set()                                            # found again, too faint to say much: still a night
    other = []                                               # other-night sightings: (filter, snr, trusted, indep)
    for fu in fol:
        clear = fu["verdict"] == "recovered" and (fu.get("snr", 0) >= CLEAR_SNR or fu.get("other"))
        if not clear:
            if fu["verdict"] == "recovered" and fu["night"] != night0:
                faint.add((fu["night"], fu["filter"]))
            continue
        seen.add((fu["night"], fu["filter"]))
        if fu["night"] != night0:
            ccd = fu.get("ccd") or ccd0
            fa = TRUST.get((fu["night"], int(ccd) if ccd is not None else None, kind))
            snr = float(fu.get("snr") or 0)
            other.append((fu["filter"], snr, fa is None or fa < NOISY_FA or snr >= NOISY_SNR, bool(fu.get("other")),
                          fa))
    trusted = [o for o in other if o[2]]
    sure = {f for f, snr, ok, ind, fa in trusted if snr >= STRONG_SNR}
    indep = any(o[3] for o in trusted)
    if len(sure) >= 2 or (sure and indep) or any(o[1] >= VERY_CLEAR for o in trusted):
        ev = "strong"
    elif trusted:
        ev = "good"
    elif other or faint:
        ev = "weak"
    else:
        ev = "one night"
    seen |= faint
    nights = sorted({n for n, f in seen})
    filters = sorted({f for n, f in seen if f}, key=lambda f: "griz".find(f) if f in "griz" else 9)
    why = [f"seen {len(seen)} time{'s' if len(seen) > 1 else ''}: {len(nights)} night{'s' if len(nights) > 1 else ''}"
           + (f", filter{'s' if len(filters) > 1 else ''} {', '.join(filters)}" if filters else "")]
    if other:
        why.append(f"clearest on another night: signal {max(o[1] for o in other):.0f} times the noise")
    if indep:
        why.append("the other night's own search found it too")
    if other and not trusted:
        why.append(f"only faintly, on a detector where a false-alarm test let {max(o[4] for o in other)} fakes through")
    if faint and not other:
        why.append("found again only faintly")
    return dict(ev=ev, sightings=len(seen), nights=len(nights), filters=filters, why=why, on=[_day(n) for n in nights],
                dates=nights)


ID_NEW = "unknown to JPL and MPC"
FOLLOW_WORDS = {"recovered": "found again", "inconclusive": "maybe seen", "unclear": "not clear",
                "not seen": "not found", "taken": "another object there",
                "too far apart": "not checked (nights too far apart)"}
PAGE_WORDS = dict(FOLLOW_WORDS, recovered="found", inconclusive="maybe seen, but not clearly enough to be sure",
                  taken="another object was at that spot, so this look does not count",       # object page: full sentences
                  **{"too far apart": "not checked: this night is too far from the discovery night to predict where "
                                      "it went, so only that night's own search counts"},
                  **{"too shallow": "the images are not deep enough to tell", "off CCD": "it fell outside the images"})
SNR_SHOWN = ("recovered", "inconclusive")      # a signal-to-noise for 'not found' reads like a detection
FILTER_ORDER = "grizY"
BRIGHT = "something too bright to be this object was there (a star, another object or an image flaw), so we can't tell"
BRIGHT_SHORT = "something brighter there"
CROWDED = ("maybe seen, but signals this strong also turn up at random places in those images, so we can't be sure")


def _look_doubt(r, cols, filt0):
    """Why an 'inconclusive' look can't tell, for the page text: 'bright' (much brighter than the lead, by the limits
    recover uses; 2019-09-01 c28_mba #19 in i: a hook 12x too bright, S/N 71, was captioned 'too faint'), 'crowded'
    (its signal is no higher than at random spots, the noise control) or ''. Display only."""
    from .recover import BRIGHT_MAX, BRIGHT_MAX_OTHER
    num = lambda c: float(r[c]) if c in cols and np.isfinite(float(r[c])) else None
    ratio, snr, p99 = num("flux_ratio"), num("snr"), num("control_p99")
    same = "filter" not in cols or not filt0 or str(r["filter"]) == str(filt0)
    if ratio is not None and ratio > (BRIGHT_MAX if same else BRIGHT_MAX_OTHER):
        return "bright"
    return "crowded" if snr is not None and p99 is not None and snr <= p99 else ""


def _is_bright(fu):
    return fu["verdict"] == "inconclusive" and fu.get("doubt") == "bright"


def _look_words(fu):
    """(short words, full caption) for a look on the object page."""
    v = fu["verdict"]
    if _is_bright(fu):
        return BRIGHT_SHORT, BRIGHT
    if v == "inconclusive":
        return FOLLOW_WORDS[v], CROWDED if fu.get("doubt") == "crowded" else PAGE_WORDS[v]
    word = PAGE_WORDS.get(v, v)
    return word, word


def _own_search_words(same_as):
    """'= #20 of 31 Aug, unknown there too' -> 'that night's own search found it too: lead #20' (+ its identity)."""
    head, _, who = str(same_as).partition(", ")
    num = head.split(" of ")[0].replace("=", "").strip()
    return f"that night's own search found it too: lead {num}" + (
        f" ({who})" if who and who != "unknown there too" else "")


def _date_order(o):
    """Object page sightings in date order (within a night: the search's own detections, then the follow-up looks
    from blue to red filters, then colour pictures). The sort keys are dropped: they are not published."""
    rows = o.get("rows") or []
    keyed = [(str(r.pop("_n", "")), tuple(r.pop("_o", (5,))), k, r) for k, r in enumerate(rows)]
    o["rows"] = [r for *_, r in sorted(keyed, key=lambda x: x[:3])]


LOOK_MASK_MAX = 0.5        # a look is shown as "nothing usable" when > half of its search box is blanked ...
LOOK_CENTRE_MAX = 0.5      # ... or most of the predicted spot is (stars, bad columns, detector edge)


def _usable_look(r, cols, verdict):
    """Can the picture of an other-night look tell anything? Not when the night was too shallow for the object or
    the box / predicted spot is mostly blanked (display only: the verdict and the evidence are unchanged).
    A look that found it again is always shown."""
    if verdict == "recovered":
        return True
    if verdict in ("too shallow", "too far apart"):    # too far apart: the picture shows a wrong spot
        return False
    for col, lim in (("masked_frac", LOOK_MASK_MAX), ("masked_centre", LOOK_CENTRE_MAX)):
        if col in cols:
            try:
                if float(r[col]) > lim:
                    return False
            except (TypeError, ValueError):
                pass
    return True


def _followups(d, leads_only=True, dashboard=False):
    """Lead id -> [dict(night, ccd, verdict, png)] from the run's other-night looks: recovery.ecsv (same CCD) and
    recovery_followup.ecsv (decam-followup: whichever CCD the lead moved to). Images: recovery/<id>_<night>[_f].png."""
    out = {}
    try:
        from .followup import lead_rates
        rates = lead_rates(d.name) if (d / "candidates.ecsv").exists() else {}
    except Exception:
        rates = {}
    try:
        _i0 = json.loads((d / "run.json").read_text())
        night0, filt0, ccd0 = _i0.get("night"), _i0.get("filter"), _i0.get("ccdnum")
    except (OSError, ValueError):
        night0 = filt0 = ccd0 = None
    seen = {}                    # (id, night, filter) -> index: later tables (follow-up) replace earlier ones
    for name in ("recovery_filters.ecsv", "recovery_colours.ecsv", "recovery.ecsv", "recovery_followup.ecsv"):
        f = d / name
        if not f.exists():
            continue
        try:
            from .provenance import current_rows
            t = current_rows(d, Table.read(f))
        except Exception:
            continue
        for r in t:
            if leads_only and "kind" in t.colnames and str(r["kind"]) != "lead":
                continue
            cid, night = int(r["id"]), str(r["night"])
            filt = str(r["filter"]) if "filter" in t.colnames else ""
            if night == night0 and filt == filt0:       # the discovery itself, re-measured: nothing new
                continue
            pngs = ([d / "recovery" / f"{cid:04d}_{night}_{filt}.png"] if filt else []) + \
                [d / "recovery" / f"{cid:04d}_{night}.png"]
            from .followup import effective_verdict
            # a spot that belongs to another object is 'taken'; a 'recovered' without a noise control is only
            # 'inconclusive' (2026-12-19, lead 2022-08-24 c28_mba #20)
            v, why, taken = effective_verdict(r, t.colnames, rates.get(cid), night0, ccd0, filt0)
            snr = float(r["snr"]) if "snr" in t.colnames and np.isfinite(r["snr"]) else 0.0
            # without control boxes the noise was never measured (scale 1): that 'S/N' is no signal-to-noise
            # (2022-08-24 c28_mba #20: 11.2 stored, 4.4 when measured with controls), so it is not shown
            nocontrol = why == "no noise control"
            if v == "recovered" and _at_edge(r, t.colnames):   # the box caught something outside it
                v = "inconclusive"
            if v == "inconclusive" and snr < 5 and not nocontrol:   # a 3-4 sigma bump in a big box is usually nothing
                v = "unclear"
            fu = dict(night=night, filter=filt, verdict=v, snr=0.0 if nocontrol else snr,
                      usable=_usable_look(r, t.colnames, v), doubt=_look_doubt(r, t.colnames, filt0),
                      ccd=int(r["ccd"]) if "ccd" in t.colnames else ccd0,
                      png=next((p for p in pngs if p.exists()), None), same_as="", other=None)
            from .followup import dup_of, NO_DUP, NOT_CHECKED, midpoint_checked
            dup = dup_of(r)
            fu["duplicate"] = dup not in (NO_DUP, NOT_CHECKED)
            fu["checked"] = dup == NO_DUP and midpoint_checked(r)
            if taken:      # no run name, no position: the other detection's number and night only
                fu["same_as"] = f"another object (#{taken['id']} of {_day(night)}) was at that spot"
            if v in ("recovered", "inconclusive") and night != night0 and "ra_rec" in t.colnames \
                    and np.isfinite(r["ra_rec"]):
                hit = _same_as(night, fu["ccd"], float(r["ra_rec"]), float(r["dec_rec"]), float(r["mjd_rec"]),
                               rate=rates.get(cid))
                if fu["duplicate"]:    # MPC duplicate check at the other-night position
                    hit = (f"already reported by others ({dup.split(',')[0]})", None, None)
                if hit:
                    fu["same_as"], fu["other"] = hit[0], ((hit[1], hit[2]) if hit[1] else None)
                    # the other night's own blind search detected something at the very spot the follow-up
                    # points to. These methods can share exposures.
                    fu["verdict"] = "recovered"
            if dashboard:
                # Kept private and never included in the exported object data.
                fu["measurement"] = {col: r[col] for col in ("id", "status", "known", "n_exp", "dt_days",
                                     "snr_exp", "control_p99", "flux_ratio", "offset_arcsec") if col in t.colnames}
            k = (cid, night, filt)
            lst = out.setdefault(cid, [])
            if k in seen:
                lst[seen[k]] = fu
            else:
                seen[k] = len(lst)
                lst.append(fu)
    return out


EDGE_FRAC = 0.95     # older follow-up tables have no at_edge column: an offset this close to the box size


def _at_edge(r, cols):
    """True if a follow-up's best spot lies on the rim of its search box (recover.EDGE_PX). Tables written before
    2026-12-15 lack the column; then an offset >= 95% of the box half-width counts (known asteroids found again
    sit at <= 83%; lead 2019-07-06 c28_mba #387 sat at 99% and was not seen on the night in between)."""
    if "at_edge" in cols:
        return bool(r["at_edge"])
    if "offset_arcsec" in cols and "box_arcsec" in cols:
        off, box = float(r["offset_arcsec"]), float(r["box_arcsec"])
        return bool(np.isfinite(off) and np.isfinite(box) and box > 0 and off >= EDGE_FRAC * box)
    return False


def _same_as(night, ccd, ra, dec, mjd, rate=None):
    """The other night's own search may have found the object too: ('= #N of <day>, <identity>', run, N) or None."""
    from .followup import other_night_match
    m = other_night_match(night, ccd, ra, dec, mjd, rate=rate)
    if not m:
        return None
    run, oid, st = m
    ident = _identity(RUNS / run).get(oid, "")
    who = ("already reported by others" if st == "REPORTED" else ident if ident and ident != ID_NEW
           else "unknown there too" if st in ("PASS", "UNCHECKED") else "catalogue match")
    return f"= #{oid} of {_day(night)}" + (f", {who}" if who else ""), run, oid


OBJ_BACK = {}      # (run, id) found on another night -> [(run, id, night)] of the leads that led there


SHOWN = ("new", "two", "known")      # lead groups on the site (user, 2026-12-16): seen on two nights, or identified


def _junk_keys(real):
    """Site keys '<run key>-<id>' of the leads the user marked junk on the dashboard (hunt/marks.py)."""
    from .marks import junk_ids
    return {f"{_key(i['_dir'].name)}-{cid}" for i in real for cid in junk_ids(i["_dir"].name, i["_dir"].parent)}


def _finds_keys(alias):
    """Site keys of the leads named in finds.json (hand-written finds): always shown."""
    try:
        finds = json.loads(FINDS.read_text()) if FINDS.exists() else []
    except ValueError:
        return set()
    out = set()
    for f in finds:
        if f.get("image") and f.get("status") != "dropped":
            srun, scid = _shown(str(f["image"]["run"]), int(f["image"]["id"]), alias)
            if srun:
                out.add(f"{_key(srun)}-{scid}")
    return out


def _hide_noise(leads, objs, night_data, junk, keep):
    """The site shows only leads seen on two or more nights or identified (SHOWN), plus hand-written finds (keep);
    leads marked junk by the user are left out whatever their group. Hidden leads lose their object page, their
    pictures (see _used_images) and their place on the night pages; nothing is deleted from the runs. Returns
    (shown leads, counts of the hidden ones by reason) and edits objs / night_data in place."""
    hide = {}
    for l in leads:
        key = f"{l['k']}-{l['id']}"
        if key in junk:
            hide[key] = "junk"
        elif l["grp"] not in SHOWN and key not in keep:
            hide[key] = l["grp"]
    for key in hide:
        objs.pop(key, None)
    for o in objs.values():                      # links from a shown page to a hidden one: dropped
        for r in o.get("rows", []):
            if r.get("href", "") and r["href"].startswith("object.html?") and _href_key(r["href"]) in hide:
                r["href"] = None
                r["cap"] = [c.replace("; click for its page", "") for c in r.get("cap", [])]
            ln = r.get("link")
            if ln and _href_key(ln["href"]) in hide:
                r["link"], r["cap"] = None, r.get("cap", []) + [ln["text"]]      # still said, no dead link
        if o.get("same") and _href_key(o["same"]["href"]) in hide:
            o.pop("same")
        if o.get("also"):
            o["also"] = [x for x in o["also"] if _href_key(x["href"]) not in hide]
    for nd in night_data.values():
        for b in nd["searches"]:
            n0 = len(b["leads"])
            b["leads"] = [l for l in b["leads"] if f"{l['k']}-{l['id']}" not in hide]
            b["pairs"] = [p for p in b["pairs"] if f"{b['k']}-{p['id']}" not in hide]
            b["hidden"] = n0 - len(b["leads"])
    counts = {}
    for why in hide.values():
        counts[why] = counts.get(why, 0) + 1
    return [l for l in leads if f"{l['k']}-{l['id']}" not in hide], counts


def _href_key(href):
    """'object.html?k=abc&id=12' or 'night.html?d=2019-08-31#abc-12' -> 'abc-12'."""
    from urllib.parse import parse_qs, urlparse
    u = urlparse(str(href))
    if u.fragment:
        return u.fragment
    q = parse_qs(u.query)
    return f"{q.get('k', [''])[0]}-{q.get('id', [''])[0]}"


def _used_images(files, imgs):
    """Only the pictures that a published file names (pictures of hidden leads stay out)."""
    import re as _re
    named = set()
    for t in files.values():
        named.update(_re.findall(r"[A-Za-z0-9_.+-]+\.png", t))
    return {x for x in imgs if x in named}


def _object_data(i, r, cid, fol, out, mag, imgs, lead):
    """Data for object.html: every sighting of one lead (no positions): discovery, other-night looks, the same
    object found by the other night's own search, colour pictures, and leads from other nights that led here."""
    d, k, night = i["_dir"], lead["k"], lead["night"]
    g = lambda col: r[col] if col in r.colnames else None
    filt = f", filter {i.get('filter')}" if i.get("filter") else ""
    nimg = len(i.get('_exp') or []) or i.get('epochs')
    rows = [dict(day=_day(night), img=lead["img"], full=lead["full"], href=None, link=None, _n=night, _o=(0,),
                 short=f"{_day(night)} · {i.get('filter') or ''} · found".replace(" ·  ·", " ·"),
                 cap=[f"Discovered here by the search{filt}",
                      f"{nimg} exposures added up along its motion · {_detector(i)}"])]
    for fu in fol:
        img = full = grey = None
        if fu["png"] is not None and not fu.get("usable", True):
            grey = ("too faint for that night's images" if fu["verdict"] == "too shallow" else
                    "too far from the discovery night to predict where it went" if fu["verdict"] == "too far apart"
                    else "mostly blanked there (bright star or detector edge)")
        elif fu["png"] is not None:
            full, small = f"fu_full_{k}_{fu['png'].name}", f"fu_{k}_{fu['png'].stem}.png"
            _copy(fu["png"], out / "img" / full)
            imgs.add(full)
            if _recovery_stamp(fu["png"], out / "img" / small):
                img = small
                imgs.add(small)
        link = None
        if fu.get("other"):
            orun, oid = fu["other"]
            link = dict(href=f"night.html?d={fu['night']}#{_key(orun)}-{int(oid)}", text=_own_search_words(fu["same_as"]))
        same = fu["night"] == night
        short, word = _look_words(fu)
        if same and word == "found":
            short = word = "seen"
        what = (f"Same night, other filter ({fu['filter']}): {word}" if same else
                f"Filter {fu['filter']}: {word}" if fu["verdict"] == "too far apart" else
                f"Looked for where its motion predicts, filter {fu['filter']}: {word}")
        how = ([f"signal {fu['snr']:.0f} times the noise"] if fu.get("snr") and fu["verdict"] in SNR_SHOWN
                and not _is_bright(fu) else []) + \
            ([f"detector {fu['ccd']}"] if fu.get("ccd") else [])
        rows.append(dict(day=_day(fu["night"]), img=img, full=full, grey=grey, href=None, link=link, _n=fu["night"],
                         _o=(1, FILTER_ORDER.find(str(fu["filter"])[:1]) % 99),
                         short=f"{_day(fu['night'])} · {fu['filter']} · {short}",
                         cap=[what] + ([" · ".join(how)] if how else [])))
    # colour pictures: this lead's, and those made from the same object's detection on another night
    srcs = [(d, cid)] + list(dict.fromkeys((RUNS / fu["other"][0], int(fu["other"][1])) for fu in fol
                                           if fu.get("other")))
    for sd, sid in srcs:
        for cp in sorted((sd / "recovery").glob(f"colour_{sid:04d}_*_rgb.png")):
            cnight = cp.stem.split("_")[2]
            small = f"{_key(sd.name)}_{cp.name}"
            _copy(cp, out / "img" / small)
            imgs.add(small)
            fsrc = cp.with_name(cp.name.replace("_rgb.png", ".png"))
            full = None
            if fsrc.exists():
                full = f"{_key(sd.name)}_{fsrc.name}"
                _copy(fsrc, out / "img" / full)
                imgs.add(full)
            rows.append(dict(day=_day(cnight), img=small, full=full, href=None, link=None, _n=cnight, _o=(9,),
                             short=f"{_day(cnight)} · colour",
                             cap=["Colour picture: filters i, r and g shown as red, green and blue",
                                  "an object with the Sun's colour looks white"]))
    for brun, bid, bnight in OBJ_BACK.get((d.name, cid), []):
        bk = _key(brun)
        has = (RUNS / brun / "cands" / f"{bid:04d}.png").exists()
        rows.insert(0, dict(day=_day(bnight), img=f"{bk}_{bid:04d}_s.png" if has else None, full=None,
                            href=f"object.html?k={bk}&id={bid}", link=None, _n=bnight, _o=(0,),
                            cap=[f"Discovered on its own by the search of {_day(bnight)}, as lead #{bid}",
                                 "that lead's follow-up then found this one; click for its page"]))
    ident = _identity_line(_identity(d).get(cid, ""), night, [fu.get("same_as") for fu in fol],
                           _reported_on(d.name, cid))
    dl = [("Brightness", f"magnitude {_f(mag(g('mag')), 1)}"), ("Speed", f"{_f(g('rate_arcsec_h'), 1)}″ per hour"),
          ("Score", _f(g("lh"), 0)), ("Status", lead["st"]), ("Identity check", ident or "not checked"),
          ("Evidence", f"{lead['ev']}: " + "; ".join(lead["why"]))]
    return dict(k=k, id=cid, night=night, date=_date(night), kind=_kind(i), dl=[list(x) for x in dl], rows=rows)


OWN_REPORT = "reported by us to the MPC"


def _identity_line(ident, night, same_as, reported=None):
    """The 'Identity check' text of an object page: this night's result, then what the other nights' own searches
    say, each once (there is one look per filter). ident: _identity text; same_as: '= #N of <day>, <identity>' texts;
    reported: date of our own report. A day next to an identity is always called the night of the images: 'reported
    on 31 Aug' read as the date of the report."""
    later = []
    for t in dict.fromkeys(x for x in same_as if x and "unknown there too" not in x):
        head, _, who = t.partition(", ")
        later.append(head if head.startswith("= #") and who == ident else t)      # same answer: not said twice
    if not ident:
        return ""
    text = f"{ident} on {_date(reported)}" if ident == OWN_REPORT and reported else ident
    return f"{text} (images of {_date(night)}); " + "; ".join(later) if later else text


def _reported_on(run, cid):
    """'YYYY-MM-DD' (UTC) on which we sent this lead to the MPC, from the MPC's submission ID (it starts with the
    time of receipt), or None. Not 'added': that is when the submission was registered here."""
    from .names import parse_member
    from .submissions import SUBID_RE, load
    for sub in load():
        try:
            if (run, cid) in [parse_member(m) for m in sub.get("members") or []]:
                sid = str(sub.get("submission_id") or "")
                return sid[:10] if SUBID_RE.fullmatch(sid) else None
        except (AttributeError, ValueError):
            continue
    return None


def _obj_name(run, cid):
    return f"{run}-{cid}.html"


def _short_id(t):
    """Identity text for a three-line caption."""
    return {OWN_REPORT: "reported by us", "already reported by others": "reported by others",
            "seen before by others": "reported by others"}.get(t, t)


def _day(night):
    from datetime import date
    try:
        y, m, dd = map(int, str(night)[:10].split("-"))
        return f"{dd} {date(y, m, dd).strftime('%b')}"
    except ValueError:
        return str(night)


def _identity(d):
    """Lead id -> short identity-check result from mpc_check.ecsv (JPL sb_ident + MPC), for the captions."""
    f = d / "mpc_check.ecsv"
    if not f.exists():
        return {}
    try:
        t = Table.read(f)
    except Exception:
        return {}
    out = {}
    s = lambda r, k: str(r[k]).strip() if k in t.colnames and str(r[k]) not in ("--", "None", "nan") else ""
    ok = bool(t.meta.get("jpl_ok", True)) and bool(t.meta.get("cnd_ok", True))   # both lookups answered
    for r in t:
        jpl, poss, dup = s(r, "jpl_match"), s(r, "jpl_possible"), s(r, "mpc_dup")
        n = int(float(dup)) if dup else -1
        if jpl:
            out[int(r["id"])] = f"known: {jpl}"
        elif n > 0:
            out[int(r["id"])] = "seen before by others, unidentified (MPC)"
        elif poss:
            out[int(r["id"])] = f"possibly {poss.split(' (')[0]}"
        elif n == 0 and ok:
            out[int(r["id"])] = ID_NEW
        else:
            out[int(r["id"])] = "identity check incomplete"
    try:                         # our own reports (submissions.json members "run#id")
        from .submissions import SUBS
        from .names import parse_member
        for sub in json.loads(SUBS.read_text()) if SUBS.exists() else []:
            for m in sub.get("members", []):
                run, cid = parse_member(m)
                if run == d.name:
                    out[cid] = OWN_REPORT
    except (OSError, ValueError):
        pass
    return out


def _recovery_stamp(src, dst):
    """Crop the stacked image (left panel, inside its axes frame) out of a recovery PNG (recover._plot)."""
    from PIL import Image, ImageOps
    import numpy as np
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return True
    if src.name.endswith("_rgb.png"):        # colour picture (hunt/colour.py): copied as is, in colour
        Image.open(src).convert("RGB").resize((120, 120), Image.LANCZOS).save(dst)
        return True
    try:
        im = Image.open(src).convert("L")
        a = np.asarray(im)[:, : im.size[0] // 2] < 60
        cols = np.where(a.sum(0) > 0.5 * a.shape[0] * 0.6)[0]
        rows = np.where(a.sum(1) > 0.5 * a.shape[1] * 0.6)[0]
        if len(cols) < 2 or len(rows) < 2:
            return False
        box = (cols.min() + 2, rows.min() + 2, cols.max() - 1, rows.max() - 1)
        ImageOps.autocontrast(im.crop(box), cutoff=1).resize((120, 120)).save(dst)
        return True
    except Exception:
        return False


def _finds_data(out, alias, imgs, objkeys):
    """Finds section (from finds.json, edited by hand) as data for the front page."""
    if not FINDS.exists():
        return []
    try:
        finds = json.loads(FINDS.read_text())
    except ValueError:
        return []
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    for f in finds:
        img = href = srun = scid = None
        if f.get("image"):
            run, cid = str(f["image"]["run"]), int(f["image"]["id"])
            try:
                night = _night(json.loads((RUNS / run / "run.json").read_text()))
                srun, scid = _shown(run, cid, alias)
                if srun and f"{_key(srun)}-{scid}" in objkeys:
                    href = f"object.html?k={_key(srun)}&id={scid}"
                else:
                    href = f"night.html?d={night}" + (f"#{_key(srun)}-{scid}" if srun else "")
            except (OSError, ValueError):
                href = None
            src = RUNS / run / "cands" / f"{cid:04d}.png"
            name = f"find_{_key(run)}_{cid:04d}.png"
            if src.exists() and _stamp(src, out / "img" / name):
                img = name
                imgs.add(name)
        checks = []
        for c in f.get("checks") or []:
            src = RUNS / str(c.get("run", "")) / "recovery" / Path(str(c.get("file", ""))).name
            name = f"check_{_key(str(c.get('run')))}_{Path(str(c.get('file'))).stem}.png"
            if src.exists() and _recovery_stamp(src, out / "img" / name):
                imgs.add(name)
                checks.append(dict(img=name, caption=str(c.get("caption") or "")))
        key = f"{_key(srun)}-{scid}" if f.get("image") and href and srun else None
        rows.append(dict(key=key, st=f.get("status"), title=str(f.get("title") or ""), text=str(f.get("text") or ""),
                         dim=f.get("status") == "dropped", href=href, img=img,
                         status=[x for x in str(f.get("status_text") or "").split(" · ") if x],
                         red=f.get("status") in ("reported", "confirmed"),
                         checks_text=str(f.get("checks_text") or "") if checks else "", checks=checks))
    return rows


def _intro(n):
    """The front page's opening sentence as [style, text] parts ('em' = highlighted). n: counts of reported /
    confirmed finds, two-night objects being checked, single-night candidates."""
    word = lambda k: {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(k, str(k))
    pl = lambda k, s: f"{word(k)} {s}{'s' if k > 1 else ''}"
    bits = []
    if n.get("confirmed"):
        bits.append([["em", pl(n["confirmed"], "new asteroid")], ["", " confirmed"]])
    if n.get("reported"):
        bits.append([["em", pl(n["reported"], "new asteroid")], ["", " reported"]])
    if n.get("checking"):
        bits.append([["", f"{word(n['checking'])} more seen on two or more nights and still being checked"]])
    if n.get("candidate"):
        bits.append([["", f"{pl(n['candidate'], 'candidate')} waiting for a second night"]])
    parts = [["", "We search old public telescope images for asteroids too faint to see in any single picture."]]
    if bits:
        parts.append(["", " So far: "])
        for j, b in enumerate(bits):
            parts += ([["", ", " if j < len(bits) - 1 else (", and " if len(bits) > 2 else " and ")]] if j else []) + b
        parts.append(["", "."])
    return parts


EV_RANK = {e: j for j, e in enumerate(LEVELS)}


def _merge_same(leads, objs):
    """A lead that another night's follow-up found again (OBJ_BACK) is the same object as that earlier lead: it
    takes the earlier lead's evidence and status when those are stronger (its own search saw it once, the
    follow-up of the other lead saw it on both nights), and is marked same = that lead, so Finds shows the object
    once. Its object page says which lead it is and what was seen there."""
    by = {f"{l['k']}-{l['id']}": l for l in leads}
    for (orun, oid), backs in OBJ_BACK.items():
        key = f"{_key(orun)}-{int(oid)}"
        me = by.get(key)
        bl = [by[f"{_key(r)}-{b}"] for r, b, n in backs if f"{_key(r)}-{b}" in by]
        if me is None or not bl:
            continue
        b = min(bl, key=lambda l: (EV_RANK[l["ev"]], l["rank"]))
        o = objs.get(key)
        for row in (o or {}).get("rows", []):
            for x in bl:
                if row.get("href") == f"object.html?k={x['k']}&id={x['id']}":
                    fl = ", ".join(x["filters"])
                    row["cap"] = [f"Discovered on its own by the search of {x['day']}, as lead #{x['id']}",
                                  "that lead's follow-up then found this one; click for its page"]
        if EV_RANK[b["ev"]] < EV_RANK[me["ev"]]:
            me.update(ev=b["ev"], sightings=b["sightings"], nights=b["nights"], filters=b["filters"], on=b["on"], dates=b["dates"],
                      why=[f"same object as lead #{b['id']} of {b['day']}"] + b["why"])
        # A stronger signal cannot clear a prior identity or incomplete check.
        if b["rank"] < me["rank"] and me["rank"] not in (1, 2):
            me.update(st=b["st"], cls=b["cls"], grp=b["grp"], rank=b["rank"])
        if o:
            o["dl"] = [[a, (me["st"] if a == "Status" else f"{me['ev']}: " + "; ".join(me["why"]) if a == "Evidence"
                            else v)] for a, v in o["dl"]]
        if (b["night"], b["k"], b["id"]) > (me["night"], me["k"], me["id"]):
            continue          # both followed each other up: the earlier night's lead is the main one
        me["same"] = f"{b['k']}-{b['id']}"
        me["same_as"] = f"= #{b['id']} of {b['day']}"
        if o:
            o["same"] = dict(id=b["id"], day=b["day"], href=f"object.html?k={b['k']}&id={b['id']}")
        ob = objs.get(f"{b['k']}-{b['id']}")
        if ob is not None:                          # and the other way round: the main lead names its later sightings
            ob.setdefault("also", []).append(dict(id=me["id"], day=me["day"], href=f"object.html?k={me['k']}&id={me['id']}"))
    for o in objs.values():                         # links to another night's lead: its own page, when it has one
        for row in o.get("rows", []):
            ln = row.get("link")
            if ln and ln["href"].startswith("night.html?") and "#" in ln["href"]:
                k = ln["href"].split("#", 1)[1]
                if k in objs:
                    kk, cid = k.split("-")
                    ln["href"] = f"object.html?k={kk}&id={cid}"


def _checks_from(o, limit=6):
    """Sighting pictures of one lead (its object page rows) as find check images."""
    return [dict(img=r["img"], caption=r["short"]) for r in (o or {}).get("rows", [])
            if r.get("img") and r.get("short")][:limit]


def _nights_word(k):
    """'two nights', 'three nights', ...: how many nights a find was seen on (at least two: it is a find)."""
    k = max(int(k or 2), 2)
    return {2: "two", 3: "three", 4: "four", 5: "five"}.get(k, str(k)) + " nights"


def _other_days(l):
    """'16 Sep', '7 Jul and 8 Jul': the nights a lead was seen on besides the one it was found on (which can be the
    later one: a follow-up also looks at earlier nights)."""
    days = [_day(n) for n in l["dates"] if n != l["night"]]
    return " and ".join([", ".join(days[:-1])] * (len(days) > 1) + days[-1:]) or "another night"


def _auto_finds(over, leads, objs):
    """Finds, worked out from the evidence (hand-written entries from finds.json replace the automatic text of
    the same lead, and keep their place for reported/confirmed ones):
      1. reported/confirmed (finds.json), 2. objects in no catalogue with strong or good evidence, most nights first,
      3. objects others reported that we saw on one more night (one entry), 4. single-night candidates from
      finds.json as one line. Returns (rows, also, counts)."""
    by_key = {r["key"]: r for r in over if r.get("key")}
    used = set()
    rows = [r for r in over if r["st"] in ("reported", "confirmed")]
    used |= {r["key"] for r in rows}
    ok = lambda l: l["ev"] in ("strong", "good")
    order = lambda l: (-l["nights"], EV_RANK[l["ev"]], -l["sightings"], -(l["score"] or 0))
    leads = [l for l in leads if not l.get("same")]        # one find per object
    new = sorted([l for l in leads if l["grp"] == "new" and ok(l)], key=order)
    for l in new:
        key = f"{l['k']}-{l['id']}"
        if key in used:
            continue
        used.add(key)
        if key in by_key and by_key[key]["st"] != "dropped":
            rows.append(by_key[key])
            continue
        what = "Asteroid" if l["kind"] == "asteroids" else "Slow-moving object"
        fl = ", ".join(l["filters"])
        rows.append(dict(
            key=key, st="candidate", title=f"{what} seen on {_nights_word(l.get('nights'))}, in no catalogue so far",
            text=(f"Found on {_date(l['night'])} in {l['where']} and also seen on {_other_days(l)}: "
                  f"{l['sightings']} separate sightings" + (f" in filters {fl}" if len(l["filters"]) > 1 else "")
                  + f". Magnitude {_f(l['mag'], 1)}, moving {_f(l['rate'], 1)}″ per hour. Not in the JPL or Minor "
                  "Planet Center lists so far."),
            dim=False, href=f"object.html?k={l['k']}&id={l['id']}", img=l["img"],
            status=[f"{l['ev']} evidence", "not reported yet", "position withheld until confirmed"], red=False,
            checks_text="", checks=_checks_from(objs.get(key))))
    others = sorted([l for l in leads if l["grp"] == "two" and ok(l) and "reported by others" in l["st"]], key=order)
    if others:
        rows.append(dict(
            key=None, st="contribution",
            title=f"{len(others)} asteroid{'s' if len(others) > 1 else ''} seen on one more night than reported",
            text=("Other observers already reported these from one night. We found them on that night too, and also "
                  "on another night: extra observations of objects already in the Minor Planet Center's records."),
            dim=False, href="index.html#g=two&q=reported+by+others", img=others[0]["img"], status=["already reported by others"], red=False,
            checks_text="", checks=[dict(img=l["img"], caption=f"#{l['id']} · {l['day']} · {l['ev']}")
                                    for l in others if l["img"]][:6]))
    cand = [r for r in over if r["st"] == "candidate" and r.get("key") not in used]
    lk = {f"{l['k']}-{l['id']}": l for l in leads}
    also = [dict(text=r["title"] + (f" (#{lk[r['key']]['id']}, {lk[r['key']]['day']} {lk[r['key']]['night'][:4]})"
                                    if r.get("key") in lk else ""), href=r["href"]) for r in cand]
    counts = dict(reported=sum(r["st"] == "reported" for r in rows), confirmed=sum(r["st"] == "confirmed" for r in rows),
                  checking=sum(r["st"] == "candidate" for r in rows), candidate=len(cand))
    for r in rows:
        r.pop("key", None)
        r.pop("st", None)
    return rows, also, counts


METHOD = """<h1>Method</h1>
<p>Big survey telescopes photograph the same patch of sky many times a night. An asteroid moves a little between
pictures. If it is faint, it is lost in the noise of every single picture.</p>
<p>We shift each picture along a guessed path and add them all up. When the guess matches the real motion, the
object's light piles up in one spot and a dot appears out of the noise; wrong guesses only add noise. A graphics card
tries many thousands of guesses (directions and speeds) for every patch of sky. This is called shift-and-stack; we
use the KBMOD software.</p>
<p>Two speed ranges are searched separately: slow, for objects far beyond Neptune that barely move in a night, and
fast, for main-belt asteroids between Mars and Jupiter.</p>
<h2>Checks</h2>
<p>Every detection then has to pass: a star-like shape, steady brightness, a signal in both halves of the night, and
no bad pixels or star trails along its path. What survives is compared with the catalogues of known objects (SkyBoT,
JPL) and with everything already sent to the Minor Planet Center.</p>
<p>What is left is a <b>lead</b>: an unconfirmed detection. Most leads are still noise. Only seeing the same object
again on another night, where its motion predicts, confirms it. New objects are reported to the Minor Planet Center
by hand, after a visual check.</p>
<h2>Notes in the tables</h2>
<dl>{notes}</dl>
<h2 id="evidence">How sure we are</h2>
<p>A lead becomes believable when it is seen again where its motion says it should be. For every lead that was looked
for again we count its separate sightings (each night and each colour filter counts once) and how clear each one is
(signal-to-noise, S/N: about 5 is the edge of noise). We also check whether the other night's own search found it
without being told where to look, and how many false alarms a scrambled-time test let through on that detector.</p>
<dl><dt>strong</dt><dd>seen clearly (S/N 10 or more) on another night in two or more filters; or once clearly and also
found there by that night's own search; or once very clearly (S/N 25 or more)</dd>
<dt>good</dt><dd>seen on another night (S/N 7 or more, or found there by that night's own search)</dd>
<dt>weak</dt><dd>only seen faintly, or on a detector where the false-alarm test let many fake objects through; or two
nights' searches each found something that fits, and nobody has looked closer yet</dd></dl>
<p><b>How we count nights.</b> A night counts when a follow-up found the object there, or when that night's own search
found it without being told where to look. When three or more nights' searches find the same object by themselves, that
is strong evidence too: with the nights shifted on purpose, so that nothing real can match, it almost never happens
(0.3 times, against 10 in the real data). Between only two nights chance matches do happen, so those stay leads until
a follow-up has looked.</p>
<p>Known asteroids found again this way all come out strong or good. Finds on the Results page are picked from these
levels automatically: only strong and good objects that are in no catalogue are shown as finds.</p>
<h2>Why positions are withheld</h2>
<p>Positions of unconfirmed detections are not published here, so nobody can report them before they are checked.
Known objects are shown in full.</p>
<h2>Data</h2>
<p>Dark Energy Camera images from the NOIRLab Astro Data Archive and Zwicky Transient Facility images from IRSA, both
public. The code is open source.</p>
{credits}"""

# Standard acknowledgement requested by NOIRLab for DECam data from the Astro Data Archive (short form, from
# noirlab.edu/science/about/scientific-acknowledgments#decam, checked 2026-12-14). {programs} = the proposals used.
DECAM_ACK = """This research draws upon DECam data as distributed by the Astro Data Archive at NSF NOIRLab. NOIRLab is
managed by the Association of Universities for Research in Astronomy (AURA) under a cooperative agreement with the U.S.
National Science Foundation.</p><p>This project used data obtained with the Dark Energy Camera (DECam), which was
constructed by the Dark Energy Survey (DES) collaboration. Funding for the DES Projects has been provided by the DOE and
NSF (USA), MISE (Spain), STFC (UK), HEFCE (UK), NCSA (UIUC), KICP (U. Chicago), CCAPP (Ohio State), MIFPA (Texas A&M),
CNPQ, FAPERJ, FINEP (Brazil), MINECO (Spain), DFG (Germany) and the Collaborating Institutions in the Dark Energy Survey,
which are Argonne Lab, UC Santa Cruz, University of Cambridge, CIEMAT-Madrid, University of Chicago, University College
London, DES-Brazil Consortium, University of Edinburgh, ETH Zürich, Fermilab, University of Illinois, ICE (IEEC-CSIC),
IFAE Barcelona, Lawrence Berkeley Lab, LMU München and the associated Excellence Cluster Universe, University of
Michigan, NSF NOIRLab, University of Nottingham, Ohio State University, OzDES Membership Consortium, University of
Pennsylvania, University of Portsmouth, SLAC National Lab, Stanford University, University of Sussex, and Texas A&M
University.</p><p>Based on observations at NSF Cerro Tololo Inter-American Observatory, a program of NOIRLab
({programs}), which is managed by the Association of Universities for Research in Astronomy (AURA) under a cooperative
agreement with the U.S. National Science Foundation."""


def _decam_programs(runs):
    """{proposal id: PI surname} for the DECam images behind the shown runs (PI from a cached image header)."""
    from astropy.io import fits
    cache = RUNS.parent / "decam" / "cache"
    props = {}
    for i in runs:
        p = i["_dir"] / "exposures.json"
        if i.get("survey") != "decam" or not p.exists():
            continue
        d = json.loads(p.read_text())
        for e in (d if isinstance(d, list) else d.get("exposures", [])):
            pid = e.get("proposal")
            if not pid or props.get(pid):
                continue
            props.setdefault(pid, "")
            stem = str(e.get("name", "")).removesuffix(".fits.fz")
            for f in cache.glob(f"*/{stem}.ccd*.fits") if stem else []:
                try:
                    props[pid] = str(fits.getheader(f, 0).get("PROPOSER") or "").strip()
                    break
                except OSError:
                    continue
    return props


# Photometric calibration (hunt/photcal.py) uses Pan-STARRS1 DR1 stars via VizieR. PS1 text verbatim from
# outerspace.stsci.edu/display/PANSTARRS/ ("Credit where it is due", read 2026-12-14); VizieR sentence as quoted in
# the astroquery VizieR documentation (the CDS acknowledgement pages answered 404 that day).
PS1_ACK = """The Pan-STARRS1 Surveys (PS1) and the PS1 public science archive have been made possible through
contributions by the Institute for Astronomy, the University of Hawaii, the Pan-STARRS Project Office, the Max-Planck
Society and its participating institutes, the Max Planck Institute for Astronomy, Heidelberg and the Max Planck Institute
for Extraterrestrial Physics, Garching, The Johns Hopkins University, Durham University, the University of Edinburgh,
the Queen's University Belfast, the Harvard-Smithsonian Center for Astrophysics, the Las Cumbres Observatory Global
Telescope Network Incorporated, the National Central University of Taiwan, the Space Telescope Science Institute, the
National Aeronautics and Space Administration under Grant No. NNX08AR22G issued through the Planetary Science Division
of the NASA Science Mission Directorate, the National Science Foundation Grant No. AST-1238877, the University of
Maryland, Eotvos Lorand University (ELTE), the Los Alamos National Laboratory, and the Gordon and Betty Moore
Foundation. Chambers et al. 2016, arXiv:1612.05560.</p><p>This research has made use of the VizieR catalogue access
tool, CDS, Strasbourg, France. The original description of the VizieR service was published in A&AS 143, 23."""


def _credits(runs):
    progs = _decam_programs(runs)
    if not progs:
        return ""
    p = "; ".join(f"NOIRLab Prop. ID {k}" + (f", PI {v}" if v else "") for k, v in sorted(progs.items()))
    ps1 = any(i.get("photcal") for i in runs)
    return ("<h2>Acknowledgements</h2><p class=small>" + DECAM_ACK.replace("\n", " ").replace("{programs}", _e(p))
            + "</p>" + ("<p class=small>Brightness calibration: " + _e(PS1_ACK.replace("\n", " "))
                        .replace("&lt;/p&gt;&lt;p&gt;", "</p><p class=small>") + "</p>" if ps1 else ""))


def _testing(calib, real):
    parts = ["<h1>Testing</h1><p>How we know the search works, and how faint it reaches.</p>"]
    known = sorted({k for i in real for k in (i.get("known_recovered") or [])})
    missed = sorted({k for i in real for k in (i.get("known_missed") or [])})
    parts.append("<h2>Known objects</h2><p>Every search is checked against the catalogues of known asteroids and "
                 f"moons. So far <b>{len(known)}</b> different known objects were found again"
                 + (f"; {len(missed)} that the catalogues said should be visible were missed (often too close to "
                    "the edge or a bright star, or with an uncertain catalogue position)." if missed else ".") + "</p>")
    ast = VALID / "known_astrometry_summary.json"
    if ast.exists():
        a = json.loads(ast.read_text()).get("all", {})
        if a.get("n"):
            parts.append("<h2>Position accuracy</h2><p>For known objects we measure the position the same way as "
                         "for a new find and compare it with where JPL's orbit says the object was. Over "
                         f"{a['n']} measurements of {a['objects']} objects the typical difference is "
                         f"<b>{a['median_total']:.2f}″</b> (90% within {a['p90_total']:.2f}″). That is less than half "
                         "a pixel, well inside what the Minor Planet Center needs.</p>")
    inj = VALID / "injection_depth.ecsv"
    if inj.exists():
        t = Table.read(inj)
        t.sort("night", reverse=True)
        gain = float(np.nanmedian(np.asarray(t["m50"], float) - np.asarray(t["est"], float)))
        rows = [[_date(r["night"]), _e("distant objects" if r["mode"] == "tno" else "asteroids"), int(r["exposures"]),
                 _f(r["est"], 1), f"<b>{_f(r['m50'], 1)}</b>", f"{float(r['plateau']):.0%}"] for r in t]
        parts.append("<h2>Fake objects</h2><p>We add a few hundred artificial moving objects of known brightness to "
                     "the real images and run the search again. The magnitude where half of them are found is the "
                     f"real depth of the search. Stacking reaches about {gain:.1f} magnitudes fainter than a single image. "
                     "On crowded or bright nights some bright fake objects are missed too (last column), for example "
                     "where they cross bright stars or bad columns.</p>"
                     + _table(["Night", "Search", "Images", "Single image", "Search depth (50%)", "Bright ones found"],
                              rows, right=(2, 3, 4, 5)))
    scr = [i for i in calib if i.get("settings", {}).get("scramble")]
    if scr:
        rows = []
        for i in sorted(scr, key=_night, reverse=True):
            c = i["_dir"] / "candidates.ecsv"
            n = int(np.isin(np.asarray(read_candidates(c)["status"]).astype(str), LEADS).sum()) if c.exists() else ""
            rows.append([_date(_night(i)), _e(_detector(i)), _e(_kind(i)), n])
        parts.append("<h2>Scrambled time order</h2><p>We shuffle the times of the images, so nothing real can move "
                     "along a straight path any more, and search again. Every lead that still turns up is a false "
                     "alarm. This shows how much noise gets through the checks.</p>"
                     + _table(["Night", "Detector", "Search", "False alarms"], rows, right=(3,)))
    tno = VALID / "tno_direction.ecsv"
    if tno.exists():
        t = Table.read(tno)
        kind = np.asarray(t["kind"]).astype(str)
        phys = np.asarray(t["physical"]).astype(bool)
        known = np.array([str(x) not in ("", "--", "None") for x in t["known"]]) if "known" in t.colnames \
            else np.zeros(len(t), bool)
        groups = (("Known distant objects (should all pass)", known & (kind == "real")),
                  ("False alarms from scrambled runs", kind == "scramble"),
                  ("Unconfirmed leads", ~known & (kind == "real")))
        rows = [[lab, int(m.sum()), int((phys & m).sum())] for lab, m in groups]
        parts.append("<h2>Direction test for distant objects</h2><p>Seen from Earth, something far beyond Neptune "
                     "can only drift in a narrow range of directions, set mostly by Earth's own motion around the "
                     "Sun. A slow lead moving any other way cannot be real.</p>"
                     + _table(["Group", "Tested", "Possible direction"], [r for r in rows if r[1]], right=(1, 2)))
    return "".join(parts)


def _linked(real, alias):
    """Objects that the searches of several nights found by themselves (links.ecsv, made by `link`):
    [dict(members=[dict(run, id, night, filter, low)], dates, state, name)], most nights first. state: 'new' (in no
    catalogue, every check answered), 'known' (name = what it is) or 'open' (a check is missing).
    Left out, because the count would mean nothing: links with a lead the user marked junk, numbers of an older
    version of a search, and nights that match too easily by chance. Measured 2026-12-27 by shifting every night a few
    arcminutes and linking again (18 busiest nights): unknown objects on 3 or more nights 10 (chance 0.3); on 2 nights
    72 (chance 6), but 42 (chance 21) when one of the two sightings was below the usual limit, and links to a known
    asteroid's name on only one of the nights are mostly chance."""
    if not LINKS.exists():
        return []
    t = Table.read(LINKS)
    if len(t) == 0 or "run" not in t.colnames:
        return []
    import re as _re
    from .marks import junk_members
    from .names import member
    from .provenance import generation, link_identity, IDENTIFIED, OK
    from .submissions import own_members
    own, shown, ids, gens = own_members(), {i["_dir"].name: i for i in real}, {}, {}

    def current(run, gen):
        if run not in gens:
            try:
                gens[run] = generation(RUNS / run)
            except Exception:              # missing or half-written: not counted this time
                gens[run] = None
        return gen is None or gens[run] == gen

    def ident(run, cid):
        if run not in ids:
            ids[run] = _identity(RUNS / run)
        return ids[run].get(cid, "")
    groups = {}
    for r in t:
        groups.setdefault(int(r["link"]), []).append(r)
    out = []
    for rows in groups.values():
        mem, names = {}, {}
        for r in rows:
            run, cid = str(r["run"]), int(r["id"])
            if not current(run, str(r["generation"]) if "generation" in t.colnames else None):
                continue
            state, why = link_identity(RUNS, [(run, cid)], own=own)
            srun, scid = _shown(run, cid, alias)
            if srun not in shown:
                continue
            m = mem.setdefault((srun, scid), dict(run=srun, id=scid, night=str(r["night"]), low=str(r["status"]) == "low",
                                                  filter=str(shown[srun].get("filter") or ""), state=state, src=(run, cid)))
            for w in [x for v in why.values() for x in v if x.startswith(("known=", "jpl_match="))]:
                name = w.split("=", 1)[1]           # '515701 (2014 QD201)' (JPL) is '2014 QD201' (SkyBoT)
                names.setdefault(_re.sub(r"^(?:\d+ )?\((\d{4} \w+)\)$", r"\1", name), set()).add(m["night"])
        ms = sorted(mem.values(), key=lambda m: (m["night"], m["low"], m["run"], m["id"]))
        dates = sorted({m["night"] for m in ms})
        clear = {m["night"] for m in ms if not m["low"]}
        if len(dates) < 2 or junk_members([m["src"] for m in ms], RUNS):
            continue
        if len(dates) == 2 and (len(clear) < 2 or (names and max(map(len, names.values())) < 2)):
            continue
        texts = {ident(*m["src"]) for m in ms}
        other = sorted(_short_id(x) for x in texts if x and x not in (ID_NEW, OWN_REPORT, "identity check incomplete"))
        if any(member(*m["src"]) in own for m in ms):
            state, name = "known", _short_id(OWN_REPORT)
        elif names:       # the name that was seen on the most nights; several = the catalogue can't say which
            top = max(map(len, names.values()))
            state, name = "known", " or ".join(sorted(k for k, v in names.items() if len(v) == top))
        elif any(m["state"] == IDENTIFIED for m in ms):
            state, name = "known", "reported by others"
        elif other:
            state, name = "known", other[0]
        elif all(m["state"] == OK and (m["low"] or ident(*m["src"]) == ID_NEW) for m in ms):
            state, name = "new", ""
        else:
            state, name = "open", ""
        out.append(dict(members=ms, dates=dates, clear=len(clear), state=state, name=name))
    return sorted(out, key=lambda o: (-len(o["dates"]), [m["night"] for m in o["members"]]))


def _count_nights(linked, leads, objs, imgs, out):
    """One count of nights everywhere: a lead that other nights' searches found too (linked) gets all those nights on
    top of the ones its own follow-up saw, and the leads of one object share the count, the evidence and one main
    lead (Finds shows an object once). Evidence from the searches alone: three clear nights = strong, other objects
    on 3+ nights = good, two nights = weak (about 1 in 12 such pairs is chance), so that one is no find until a
    follow-up has looked."""
    by = {f"{l['k']}-{l['id']}": l for l in leads}
    for ob in linked:
        keys = [f"{_key(m['run'])}-{m['id']}" for m in ob["members"]]
        ls = [by[k] for k in keys if k in by]
        if not ls:
            continue
        main = next((l for l in ls if not l.get("same")), None) or by.get(ls[0]["same"], ls[0])
        group = {f"{l['k']}-{l['id']}": l for l in [main] + ls}
        dates = sorted(set(ob["dates"]).union(*(l["dates"] for l in group.values())))
        n = len(dates)
        ev = "weak" if n == 2 else "strong" if ob["clear"] >= 3 else "good"
        best = min(group.values(), key=lambda l: EV_RANK[l["ev"]])
        why = [f"seen on {n} nights: {', '.join(map(_day, dates))}",
               f"the searches of {len(ob['dates'])} nights found it by themselves"]
        if EV_RANK[best["ev"]] <= EV_RANK[ev]:
            ev, why = best["ev"], (why if n > best["nights"] else []) + best["why"]     # same nights: said once
        filters = sorted({f for l in group.values() for f in l["filters"]} | {m["filter"] for m in ob["members"]} - {""},
                         key=lambda f: "griz".find(f) if f in "griz" else 9)
        sightings = max([l["sightings"] for l in group.values()] + [0])
        sightings += len(set(ob["dates"]) - set(max(group.values(), key=lambda l: l["sightings"])["dates"]))
        ranks = {l["rank"] for l in group.values()}
        if ob["state"] == "known":
            rank, st = 1, ob["name"]
        elif 1 in ranks:            # a follow-up knows more (reported by others, a check missing): its words win
            rank, st = 1, next(l["st"] for l in group.values() if l["rank"] == 1).split(" · ", 1)[-1]
        elif 2 in ranks:
            rank, st = 1, next(l["st"] for l in group.values() if l["rank"] == 2)
        elif ob["state"] == "open" and 0 not in ranks:
            rank, st = 1, "checks incomplete"
        else:
            rank, st = 0, "new?"
        for key, l in group.items():
            if l["rank"] == 5:      # impossible motion: stays an artefact
                continue
            l.update(ev=ev, why=why, nights=n, dates=dates, on=[_day(x) for x in dates], sightings=sightings,
                     filters=filters, rank=rank, grp=GROUP[rank], st=f"{n} nights · {st}", cls="mute" if rank else "red")
            o = objs.get(key)
            if o:
                new = dict(Status=l["st"], Evidence=f"{ev}: " + "; ".join(why))
                o["dl"] = [[a, new.get(a, v)] for a, v in o["dl"]]
                _linked_rows(o, l, ob, by, objs, imgs, out)
            if l is main or l.get("same"):
                continue
            l["same"], l["same_as"] = f"{main['k']}-{main['id']}", f"= #{main['id']} of {main['day']}"
            href = lambda x: f"object.html?k={x['k']}&id={x['id']}"
            if o and not o.get("same"):
                o["same"] = dict(id=main["id"], day=main["day"], href=href(main))
            om = objs.get(f"{main['k']}-{main['id']}")
            if om is not None and href(l) not in [x["href"] for x in om.get("also", [])]:
                om.setdefault("also", []).append(dict(id=l["id"], day=l["day"], href=href(l)))


def _linked_rows(o, l, ob, by, objs, imgs, out):
    """Object page: one picture per other night whose own search found the object, unless the page already shows it."""
    told = {_href_key(h) for r in o["rows"] for h in [r.get("href"), (r.get("link") or {}).get("href")] if h}
    for m in ob["members"]:
        key = f"{_key(m['run'])}-{m['id']}"
        if m["night"] == l["night"] or key in told or (m["low"] and any(
                x["night"] == m["night"] and not x["low"] for x in ob["members"])):
            continue
        png, sn = RUNS / m["run"] / "cands" / f"{m['id']:04d}.png", f"{_key(m['run'])}_{m['id']:04d}_s.png"
        has = png.exists() and _stamp(png, out / "img" / sn)
        if has:
            imgs.add(sn)
        o["rows"].append(dict(
            day=_day(m["night"]), img=sn if has else None, full=None, _n=m["night"], _o=(0,),
            href=f"object.html?k={_key(m['run'])}&id={m['id']}" if key in objs else None, link=None,
            short=f"{_day(m['night'])} · {m['filter']} · found",
            cap=[f"Found by that night's own search too, filter {m['filter']}" + (f", as lead #{m['id']}" if key in objs else ""),
                 "fainter than our usual limit, but in the right place and moving the same way" if m["low"] else
                 "in the right place and moving the same way"]))


def _links_data(linked, leads):
    """'Seen on several nights' rows, from the same count as everything else: [name, [dates], detections, page]."""
    pages = {f"{l['k']}-{l['id']}" for l in leads}
    rows = []
    for ob in linked:
        keys = [f"{_key(m['run'])}-{m['id']}" for m in ob["members"]]
        k = next((k for k in keys if k in pages), None)
        label = ob["name"] or ("in no catalogue so far" if ob["state"] == "new" else "checks incomplete")
        rows.append([label, [_date(x) for x in ob["dates"]], len(ob["members"]),
                     "object.html?k={}&id={}".format(*k.split("-")) if k else None])
    return rows


SALT = Path("/data/autopilot/site_salt")


def _key(run):
    """Public id of a run: a salted hash, because run names hold the field centre (a coarse position of every lead
    in it) and could be guessed back from an unsalted hash. The salt lives outside the site and the repo."""
    global _salt
    if _salt is None:
        try:
            _salt = SALT.read_text().strip()
        except OSError:
            _salt = ""
        if not _salt:
            import secrets
            _salt = secrets.token_hex(16)
            SALT.parent.mkdir(parents=True, exist_ok=True)
            SALT.write_text(_salt + "\n")
            SALT.chmod(0o600)
    return hashlib.sha256(f"{_salt}:{run}".encode()).hexdigest()[:10]


_salt = None


def _json(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def _redirect(to):
    """Small page for an old address (the site used to be one static page per night and per lead)."""
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="robots" content="noindex">'
            f'<meta http-equiv="refresh" content="0;url={_e(to)}"><title>Moved</title></head>'
            f'<body><p><a href="{_e(to)}">This page has moved.</a></p></body></html>')


LEAK_NEAR = 30      # characters: a printed position keeps RA and Dec together ("ra":348.5264,"dec":-6.0488)


def _near(text, a, b, n=LEAK_NEAR):
    """a and b both occur in text, within n characters of each other."""
    import re
    ia = [m.start() for m in re.finditer(re.escape(a), text)]
    ib = [m.start() for m in re.finditer(re.escape(b), text)]
    return any(abs(x - y) <= n for x in ia for y in ib)


def leaks(files, runs):
    """Text files that would publish a position of an unconfirmed lead or a run name (field centre):
    [(path, what)]. A position = its RA AND Dec next to each other (LEAK_NEAR) in one file, at 4 decimals as the
    known-object tables print them. One coordinate alone is not a position: in a field 0.2 deg wide, a known object
    shares one now and then, and on busy nights a lead's RA and Dec each turned up in DIFFERENT known-object rows of
    the same file (2019-08-31/09-01, export refused from 2026-12-18 on)."""
    pos = []
    for i in runs:
        c = i.get("_cands")
        if c is None or "ra_mid" not in c.colnames:
            continue
        st = np.asarray(c["status"]).astype(str)
        for r in c[np.isin(st, LEADS)]:
            ra, dec = float(r["ra_mid"]), float(r["dec_mid"])
            if np.isfinite(ra) and np.isfinite(dec):
                pos.append((f"{ra:.4f}", f"{dec:.4f}", f"position of lead #{int(r['id'])} of a {_night(i)} search"))
    names = {i["_dir"].name for i in runs}
    bad = []
    for path, text in files.items():
        bad += [(path, what) for ra, dec, what in pos if ra in text and dec in text and _near(text, ra, dec)]
        bad += [(path, "a run name") for n in names if n in text]
    return bad


def _put(path, text):
    """Write only when the content changed (the copy to the web server then only moves what changed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() == text:
        return False
    tmp = path.with_name(f".tmp-{path.name}")
    tmp.write_text(text)
    tmp.replace(path)
    return True


APP = Path(__file__).with_name("site_app.js")
SHELL = ('<main id=app data-page="{p}"><p class=mute>Loading…</p></main>'
         '<noscript><p>This page needs JavaScript to show the results.</p></noscript>')


def export(out="/data/site", log=print):
    """Write the site: data/*.json (the results, without positions of unconfirmed leads) + pages that draw them
    in the browser (app.js) + the static Method and Testing pages. Only changed files are rewritten."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and not (out / MARKER).exists():
        raise SystemExit(f"{out} is not empty and was not created by export-site; refusing to write there")
    (out / MARKER).write_text("written by python -m hunt export-site\n")
    (out / "img").mkdir(exist_ok=True)
    real, calib, alias = _load_runs()
    files, imgs = {}, set()
    TRUST.clear()
    TRUST.update(_trust(calib))

    by = {}
    for i in real:
        by.setdefault(_night(i), []).append(i)
    OBJ_BACK.clear()            # leads found again by another night's own search: link back from there
    for i in real:
        for cid, fl in _followups(i["_dir"]).items():
            for fu in fl:
                if fu.get("other"):
                    lst = OBJ_BACK.setdefault(fu["other"], [])
                    if (i["_dir"].name, cid, str(i.get("night"))) not in lst:     # once per lead, not per filter
                        lst.append((i["_dir"].name, cid, str(i.get("night"))))
    nights, all_leads, objs, stubs, night_data = [], [], {}, {}, {}
    for n in sorted(by, reverse=True):
        rs = sorted(by[n], key=lambda i: (str(i.get("ccdnum") or i.get("field")), _kind(i)))
        where = ", ".join(dict.fromkeys(_where(i) for i in rs))
        inst = rs[0].get("instrument") or ("DECam" if rs[0].get("survey") == "decam" else "")
        blocks = []
        for i in rs:
            b, leads, o = _search_data(i, out, imgs)
            blocks.append(b)
            all_leads += leads
            objs.update(o)
            for cid, fl in _followups(i["_dir"]).items():      # old address of a lead page -> new one
                if fl or OBJ_BACK.get((i["_dir"].name, cid)):
                    stubs[f"objects/{_obj_name(i['_dir'].name, cid)}"] = (_key(i["_dir"].name), cid)
        night_data[n] = dict(d=n, date=_date(n), where=where, inst=inst, searches=blocks)
        files[f"nights/{n}.html"] = _redirect(f"../night.html?d={n}")
        notes = sorted({NOTES[f["code"]][0] for i in rs for f in i.get("flags") or []
                        if f["level"] == "warn" and f["code"] in NOTES})
        nights.append(dict(d=n, date=_date(n), where=where, images=max(i.get("epochs") or 0 for i in rs),
                           depth=_num(max(float(i.get("maglim_median") or 0) for i in rs), 1),
                           known=len({k for i in rs for k in (i.get("known_recovered") or [])}),
                           leads=sum(i.get("n_pass") or 0 for i in rs), notes=notes))
    _merge_same(all_leads, objs)
    linked = _linked(real, alias)
    _count_nights(linked, all_leads, objs, imgs, out)
    all_leads, hidden = _hide_noise(all_leads, objs, night_data, _junk_keys(real), _finds_keys(alias))
    for n, nd in night_data.items():
        files[f"data/nights/{n}.json"] = _json(nd)
    for key, o in objs.items():
        _date_order(o)
        files[f"data/objects/{key}.json"] = _json(o)
    for p, (k, cid) in stubs.items():      # only for leads that still are leads
        if f"{k}-{cid}" in objs:
            files[p] = _redirect(f"../object.html?k={k}&id={cid}")

    over = _finds_data(out, alias, imgs, set(objs))
    finds_rows, also, counts = _auto_finds(over, all_leads, objs)
    known = {k for i in real for k in (i.get("known_recovered") or [])}
    fields = {(_night(i), i.get("ccdnum") or (i.get("field"), i.get("ccd"), i.get("qid"))) for i in real}
    site = dict(updated=time.strftime("%-d %B %Y", time.gmtime()), intro=_intro(counts), finds=finds_rows, also=also,
                totals=dict(nights=len(by), fields=len(fields), known=len(known),
                            depth=_num(max((float(i.get("maglim_median") or 0) for i in real), default=0), 1)),
                nights=nights, links=_links_data(linked, all_leads), hidden=hidden)
    files["data/site.json"] = _json(site)
    files["data/leads.json"] = _json(all_leads)
    files["style.css"] = CSS
    files["app.js"] = APP.read_text()
    files["index.html"] = _page("Asteroid Hunt", SHELL.format(p="index"), on="index", app=True)
    files["night.html"] = _page("Night", SHELL.format(p="night"), app=True)
    files["object.html"] = _page("Lead", SHELL.format(p="object"), app=True)
    notes = "".join(f"<dt>{_e(a)}</dt><dd>{_e(b)}</dd>" for a, b in NOTES.values())
    files["method.html"] = _page("Method", METHOD.replace("{notes}", notes)
                                 .replace("{credits}", _credits(real + calib)), on="method")
    files["testing.html"] = _page("Testing", _testing(calib, real), on="testing")

    imgs = _used_images(files, imgs)        # pictures of hidden leads are not published
    # older reruns of a shown search: only their names are checked (their positions are never read here, and a
    # lead there can be a known object, printed in full, in the newer run)
    runs = real + [dict(_dir=RUNS / r, _cands=None) for r in alias]
    bad = leaks(files, runs)
    if bad:      # nothing is written: the copy on the web server keeps the last good version
        raise RuntimeError(f"export-site refused: {len(bad)} leaks, e.g. {bad[:3]}")
    changed = sum(_put(out / p, t) for p, t in files.items())

    # remove what earlier exports wrote but this one did not; only inside our marked folder. Hidden files stay
    # (the marker, and the status page's temporary files: status.html/json are written by hunt/status.py)
    keep = set(files) | {f"img/{x}" for x in imgs} | {"status.html", "status.json"}
    gone = 0
    for p in sorted(out.rglob("*"), reverse=True):          # deepest first
        rel = p.relative_to(out).as_posix()
        if any(part.startswith(".") for part in p.relative_to(out).parts):
            continue
        if p.is_dir():
            if not any(p.iterdir()):
                p.rmdir()
        elif rel not in keep:
            p.unlink()
            gone += 1
    log(f"export-site: {len(real)} searches on {len(by)} nights, {len(all_leads)} leads, {len(calib)} calibration "
        f"runs -> {out} ({changed} files changed, {gone} removed)")
    return out
