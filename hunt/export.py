"""Read-only public copy of the results as a static website (plain HTML + images, no scripts, no server code).

    python -m hunt export-site [--out /data/site]

Pages: Results (finds, totals, one row per night), one page per night (every search of that night), Method and
Testing (calibration runs and validation results).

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
import html
import json
import shutil
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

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
.pair img.px{width:96px;height:96px}.pair figcaption{font-size:12px;color:#777;line-height:1.3;margin-top:4px}.checks figcaption{font-size:12px;color:#777;line-height:1.3;margin-top:4px}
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


def _page(title, body, depth=0, on=""):
    up = "../" * depth
    nav = "".join(f'<a class="{"on" if k == on else ""}" href="{up}{k}.html">{v}</a>'
                  for k, v in (("index", "Results"), ("method", "Method"), ("testing", "Testing"), ("status", "Status")))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>{_e(title)}</title><link rel="stylesheet" href="{up}style.css"></head>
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
        c = Table.read(d / "candidates.ecsv") if (d / "candidates.ecsv").exists() else None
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
        a = Table.read(RUNS / run / "candidates.ecsv")
        b = k["_cands"]
        r = a[a["id"] == cid][0]
        d = np.hypot((np.asarray(b["ra_mid"], float) - float(r["ra_mid"])) * np.cos(np.radians(float(r["dec_mid"]))),
                     np.asarray(b["dec_mid"], float) - float(r["dec_mid"])) * 3600
        j = int(np.argmin(d))
        return (k["_dir"].name, int(b["id"][j])) if d[j] < 2.0 else (None, None)
    except Exception:
        return None, None


def _search_block(i, outdir):
    """One search (detector + speed range) on a night page. Images go to outdir/img/."""
    d, c = i["_dir"], i.get("_cands")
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
    warn = [f for f in i.get("flags") or [] if f["level"] == "warn"]
    notes = "".join(f'<p class=small><span class=red>{_e(NOTES[f["code"]][0] if f["code"] in NOTES else f["code"])}.</span> '
                    f'{_e(NOTES[f["code"]][1] if f["code"] in NOTES else f.get("msg", ""))}</p>' for f in warn)
    parts = [f'<div class=search id="{_e(d.name)}"><h3>{_e(_detector(i))} · {_e(_kind(i))}</h3>',
             "<dl>" + "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in dl) + "</dl>", notes]
    if c is None:
        return "".join(parts) + "</div>"
    st = np.asarray(c["status"]).astype(str)
    g = lambda r, k: r[k] if k in c.colnames else None
    leads = [r for r, s_ in zip(c, st) if s_ in LEADS]
    conf = [r for r, s_ in zip(c, st) if s_ in CONFIRMED]
    if conf:
        rows, seen = [], set()
        for r in sorted(conf, key=lambda r: -float(g(r, "lh") or 0)):   # one row per object: its strongest track
            name = str(r["known"]) if "known" in c.colnames and str(r["known"]) not in ("", "--") else ""
            if not name and "mpc_dup_desig" in c.colnames and str(r["mpc_dup_desig"]) not in ("", "--"):
                name = str(r["mpc_dup_desig"])
            if name and name in seen:
                continue
            seen.add(name)
            rows.append([_e(name or "reported earlier"), _f(mag(g(r, "mag")), 1), _f(g(r, "rate_arcsec_h"), 1),
                         _f(g(r, "ra_mid"), 4), _f(g(r, "dec_mid"), 4), _f(g(r, "mjd_mid"), 4)])
        parts.append('<p class="small mute" style="margin-top:22px">Known objects found again</p>'
                     + _table(["Object", "Mag", "″/hour", "RA°", "Dec°", "MJD"], rows,
                              right=(1, 2, 3, 4, 5), muted=(3, 4, 5)))
    if leads:
        (outdir / "img").mkdir(parents=True, exist_ok=True)
        ident = _identity(d)
        codes = {f.get("code"): f.get("msg", "") for f in i.get("flags") or []}
        import re as _re
        from .sanity import WEAK_LH
        bad = {int(x) for x in _re.findall(r"#(\d+)", codes.get("impossible_motion", "").split(")")[0])}
        fol = _followups(d)
        th, pairs = [], []
        def status(cid, lh):
            """(rank, text, css class): the one thing that matters most about a lead."""
            fl = fol.get(cid, [])
            rec = [fu for fu in fl if fu["verdict"] == "recovered" and fu["night"] != i["night"]]   # other nights
            idt = ident.get(cid, "")
            if cid in bad:
                return 5, "artefact (impossible motion)", "mute"
            if rec:
                sa = rec[0]["same_as"]
                who = sa.split(", ", 1)[1] if sa.startswith("= #") and ", " in sa else (sa.split(" (")[0] if sa else "")
                if who and who != "unknown there too":
                    return 1, f"2 nights · {_short_id(who)}", "mute"
                if idt and idt != ID_NEW:
                    return 1, f"2 nights · {_short_id(idt)}", "mute"
                return 0, "2 nights · new?", "red"
            if idt and idt != ID_NEW:
                return 2, _short_id(idt), "mute"
            if "weak_candidates" in codes and lh < WEAK_LH:
                return 4, "weak: likely noise", "mute"
            for v in ("inconclusive", "unclear", "not seen"):
                fu = next((fu for fu in fl if fu["verdict"] == v), None)
                if fu:
                    return 3, f"{FOLLOW_WORDS[v]} {_day(fu['night'])}", "mute"
            return 3, "not in JPL/MPC" if idt == ID_NEW else (idt or "not checked"), "mute"

        lh_of = lambda r: float(g(r, "lh") or 0)
        for r in sorted(leads, key=lambda r: (status(int(r["id"]), lh_of(r))[0], -lh_of(r))):
            cid = int(r["id"])
            png = d / "cands" / f"{cid:04d}.png"
            _, txt, cls = status(cid, lh_of(r))
            cap = (f"#{cid} · mag {_f(mag(g(r, 'mag')), 1)}<br>{_f(g(r, 'rate_arcsec_h'), 1)}″/h · score "
                   f"{_f(g(r, 'lh'), 0)}<br><span class={cls}>{_e(txt)}</span>")
            for fu in fol.get(cid, []):
                if fu["verdict"] in ("recovered", "inconclusive") and fu["png"] is not None:
                    pairs.append((cid, fu))
            page = (_object_page(i, r, cid, fol.get(cid, []), outdir, mag)
                    if (fol.get(cid) or OBJ_BACK.get((d.name, cid))) and png.exists() else None)
            if png.exists():
                full = outdir / "img" / f"{d.name}_{cid:04d}.png"
                small = outdir / "img" / f"{d.name}_{cid:04d}_s.png"
                if not full.exists() or full.stat().st_mtime < png.stat().st_mtime:
                    shutil.copy2(png, full)
                img = f'<img class=px loading=lazy alt="" src="img/{small.name}">' if _stamp(png, small) else ""
                href = f"../objects/{page}" if page else f"img/{full.name}"
                th.append(f'<a id="{_e(d.name)}-{cid}" href="{_e(href)}">{img}{cap}</a>')
            else:
                th.append(f'<a id="{_e(d.name)}-{cid}">{cap}</a>')
        parts.append('<p class="small mute" style="margin-top:22px">Leads: unconfirmed, positions withheld. Each image '
                     'is all exposures added up along the detected motion; click one for details (and every sighting, if it '
                     'was looked for on other nights). Red: seen on two nights and in no catalogue.</p>'
                     f'<div class=thumbs>{"".join(th)}</div>')
        if pairs:          # grouped: each lead's discovery image next to its image on the other night
            rows = []
            for cid, fu in sorted(pairs, key=lambda p: (p[1]["verdict"] != "recovered", p[0])):
                a = outdir / "img" / f"{d.name}_{cid:04d}_s.png"
                b = outdir / "img" / f"fu_{d.name}_{fu['png'].stem}.png"
                if not a.exists() or not _recovery_stamp(fu["png"], b):
                    continue
                where = f" · CCD {fu['ccd']}" if fu["ccd"] else ""
                rows.append(f'<div class=pair><a href="#{_e(d.name)}-{cid}"><b>#{cid}</b></a>'
                            f'<figure><img class=px alt="" src="img/{a.name}"><figcaption>{_e(_day(i["night"]))} · '
                            f'found</figcaption></figure><figure><img class=px alt="" src="img/{b.name}">'
                            f'<figcaption>{_e(_day(fu["night"]))}{_e(where)} · {_e(FOLLOW_WORDS[fu["verdict"]])}'
                            + (f'<br>{_e(fu["same_as"])}' if fu["same_as"] else "") +
                            f'</figcaption></figure></div>')
            if rows:
                parts.append('<p class="small mute" style="margin-top:22px">Looked for on another night: where each '
                             'lead should be, given its motion (it may have moved onto a neighbouring detector). Found '
                             'again on a second night is the strongest sign that a lead is real.</p>'
                             f'<div class=pairs>{"".join(rows)}</div>')
    return "".join(parts) + "</div>"


ID_NEW = "unknown to JPL and MPC"
FOLLOW_WORDS = {"recovered": "found again", "inconclusive": "maybe seen", "unclear": "not clear",
                "not seen": "not found"}


def _followups(d):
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
        night0, filt0 = _i0.get("night"), _i0.get("filter")
    except (OSError, ValueError):
        night0 = filt0 = None
    seen = {}                    # (id, night, filter) -> index: later tables (follow-up) replace earlier ones
    for name in ("recovery_filters.ecsv", "recovery_colours.ecsv", "recovery.ecsv", "recovery_followup.ecsv"):
        f = d / name
        if not f.exists():
            continue
        try:
            t = Table.read(f)
        except Exception:
            continue
        for r in t:
            if "kind" in t.colnames and str(r["kind"]) != "lead":
                continue
            cid, night = int(r["id"]), str(r["night"])
            filt = str(r["filter"]) if "filter" in t.colnames else ""
            if night == night0 and filt == filt0:       # the discovery itself, re-measured: nothing new
                continue
            pngs = ([d / "recovery" / f"{cid:04d}_{night}_{filt}.png"] if filt else []) + \
                [d / "recovery" / f"{cid:04d}_{night}.png"]
            v = str(r["verdict"])
            snr = float(r["snr"]) if "snr" in t.colnames and np.isfinite(r["snr"]) else 0.0
            if v == "inconclusive" and snr < 5:      # a 3-4 sigma bump in a big box is usually nothing
                v = "unclear"
            fu = dict(night=night, filter=filt, verdict=v, snr=snr,
                      ccd=int(r["ccd"]) if "ccd" in t.colnames else None,
                      png=next((p for p in pngs if p.exists()), None), same_as="", other=None)
            if v in ("recovered", "inconclusive") and night != night0 and "ra_rec" in t.colnames \
                    and np.isfinite(r["ra_rec"]):
                hit = _same_as(night, fu["ccd"], float(r["ra_rec"]), float(r["dec_rec"]), float(r["mjd_rec"]),
                               rate=rates.get(cid))
                from .followup import dup_of, NO_DUP, NOT_CHECKED
                dup = dup_of(r)
                if not hit and dup not in (NO_DUP, NOT_CHECKED):    # MPC duplicate check at the other-night position
                    hit = (f"already reported by others ({dup.split(',')[0]})", None, None)
                if hit:
                    fu["same_as"], fu["other"] = hit[0], ((hit[1], hit[2]) if hit[1] else None)
                    # the other night's own blind search detected something at the very spot the follow-up
                    # points to: two independent methods agree, so it counts as found again
                    fu["verdict"] = "recovered"
            k = (cid, night, filt)
            lst = out.setdefault(cid, [])
            if k in seen:
                lst[seen[k]] = fu
            else:
                seen[k] = len(lst)
                lst.append(fu)
    return out


def _same_as(night, ccd, ra, dec, mjd, rate=None):
    """The other night's own search may have found the object too: ('= #N of <day>, <identity>', run, N) or None."""
    from .followup import other_night_match
    m = other_night_match(night, ccd, ra, dec, mjd, rate=rate)
    if not m:
        return None
    run, oid, st = m
    ident = _identity(RUNS / run).get(oid, "")
    who = ("already reported by others" if st == "REPORTED" else ident if ident and ident != ID_NEW
           else "unknown there too" if st in ("PASS", "UNCHECKED") else ident)
    return f"= #{oid} of {_day(night)}" + (f", {who}" if who else ""), run, oid


OBJ_BACK = {}      # (run, id) found on another night -> [(run, id, night)] of the leads that led there


def _obj_name(run, cid):
    return f"{run}-{cid}.html"


def _object_page(i, r, cid, fol, outdir, mag):
    """Static page with every sighting of one lead (no positions): discovery, other-night looks, same object
    found by the other night's own search, and leads from other nights that led here."""
    d = i["_dir"]
    g = lambda k: r[k] if k in r.colnames else None
    objdir = outdir.parent / "objects"
    objdir.mkdir(exist_ok=True)
    full = f"{d.name}_{cid:04d}.png"
    rows = [f'<div class=pair><b>{_e(_day(i["night"]))}</b><figure><a href="../nights/img/{full}">'
            f'<img class=px alt="" src="../nights/img/{d.name}_{cid:04d}_s.png"></a><figcaption>found by the search '
            f'(detector {_e(i.get("ccdnum"))}, filter {_e(i.get("filter"))})<br>{len(i.get("_exp") or []) or i.get("epochs")} '
            f'images added up</figcaption></figure></div>']
    for fu in fol:
        img = ""
        if fu["png"] is not None:
            small = outdir / "img" / f"fu_{d.name}_{fu['png'].stem}.png"
            big = outdir / "img" / f"fu_full_{d.name}_{fu['png'].name}"
            if not big.exists() or big.stat().st_mtime < fu["png"].stat().st_mtime:
                shutil.copy2(fu["png"], big)
            if _recovery_stamp(fu["png"], small):
                img = f'<a href="../nights/img/{big.name}"><img class=px alt="" src="../nights/img/{small.name}"></a>'
        other = ""
        if fu.get("other"):
            orun, oid = fu["other"]
            other = (f'<br><a href="../nights/{_e(fu["night"])}.html#{_e(orun)}-{oid}">{_e(fu["same_as"])}</a>')
        snr = f", S/N {fu['snr']:.1f}" if fu.get("snr") else ""
        rows.append(f'<div class=pair><b>{_e(_day(fu["night"]))}</b><figure>{img}<figcaption>'
                    f'{_e(("same night, other filter: " if fu["night"] == i["night"] else "") + FOLLOW_WORDS.get(fu["verdict"], fu["verdict"]).replace("found again", "seen" if fu["night"] == i["night"] else "found again"))}{_e(snr)}'
                    f'{" · detector " + str(fu["ccd"]) if fu.get("ccd") else ""} · filter {_e(fu["filter"])}'
                    f'{other}</figcaption></figure></div>')
    # colour pictures: this lead's, and those made from the same object's detection on another night
    srcs = [(d, cid)] + list(dict.fromkeys((RUNS / fu["other"][0], int(fu["other"][1])) for fu in fol
                                           if fu.get("other")))
    pics = [(sd, cp) for sd, sid in srcs for cp in sorted((sd / "recovery").glob(f"colour_{sid:04d}_*_rgb.png"))]
    for sd, cp in pics:
        night = cp.stem.split("_")[2]
        dst = outdir / "img" / f"{sd.name}_{cp.name}"
        if not dst.exists() or dst.stat().st_mtime < cp.stat().st_mtime:
            shutil.copy2(cp, dst)
        full = cp.with_name(cp.name.replace("_rgb.png", ".png"))
        fdst = outdir / "img" / f"{sd.name}_{full.name}"
        if full.exists() and (not fdst.exists() or fdst.stat().st_mtime < full.stat().st_mtime):
            shutil.copy2(full, fdst)
        rows.append(f'<div class=pair><b>{_e(_day(night))}</b><figure><a href="../nights/img/{fdst.name}">'
                    f'<img class=px alt="" src="../nights/img/{dst.name}"></a><figcaption>colour (i, r, g = red, '
                    f'green, blue; the Sun\'s colour = white)</figcaption></figure></div>')
    for brun, bid, bnight in OBJ_BACK.get((d.name, cid), []):
        rows.insert(0, f'<div class=pair><b>{_e(_day(bnight))}</b><figure><a href="{_obj_name(brun, bid)}">'
                       f'<img class=px alt="" src="../nights/img/{brun}_{bid:04d}_s.png"></a><figcaption>'
                       f'seen before: lead #{bid} of {_e(_day(bnight))}, found here again by its follow-up'
                       f'</figcaption></figure></div>')
    ident = _identity(d).get(cid, "")
    later = [f"{fu['same_as']}" for fu in fol if fu.get("same_as") and "unknown there too" not in fu["same_as"]]
    if ident and later:
        ident = f"{ident} on {_day(i['night'])}; " + "; ".join(later)
    dl = [("Brightness", f"magnitude {_f(mag(g('mag')), 1)}"), ("Speed", f"{_f(g('rate_arcsec_h'), 1)}″ per hour"),
          ("Score", _f(g("lh"), 0)), ("Identity check", ident or "not checked")]
    body = (f"<h1>Lead #{cid}</h1><p class=mute><a href=\"../nights/{_e(i['night'])}.html#{_e(d.name)}-{cid}\">"
            f"{_e(_date(i['night']))}</a> · {_e(_kind(i))} search · position withheld until confirmed</p>"
            + "<dl>" + "".join(f"<dt>{_e(a)}</dt><dd>{_e(b)}</dd>" for a, b in dl) + "</dl>"
            + '<h2>Every sighting</h2><p class="small mute">Each image is many exposures added up along the motion. '
              'Other nights: the place where the lead should be, given its motion, searched the same way (click for '
              'the details: left the stacked image, right how strongly each nearby position responds).</p>'
            + f'<div class=pairs style="flex-direction:column">{"".join(rows)}</div>')
    (objdir / _obj_name(d.name, cid)).write_text(_page(f"Lead #{cid}, {_date(i['night'])}", body, depth=1))
    return _obj_name(d.name, cid)


def _short_id(t):
    """Identity text for a three-line caption."""
    return {"reported by us to the MPC": "reported by us", "already reported by others": "reported by others",
            "seen before by others": "reported by others"}.get(t, t)


def _day(night):
    from datetime import date
    y, m, dd = map(int, night.split("-"))
    return f"{dd} {date(y, m, dd).strftime('%b')}"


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
        for sub in json.loads(SUBS.read_text()) if SUBS.exists() else []:
            for m in sub.get("members", []):
                run, _, cid = m.partition("#")
                if run == d.name and cid.isdigit():
                    out[int(cid)] = "reported by us to the MPC"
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


def _checks_html(f, out):
    figs = []
    for c in f.get("checks") or []:
        src = RUNS / str(c.get("run", "")) / "recovery" / Path(str(c.get("file", ""))).name
        dst = out / "img" / f"check_{c.get('run')}_{Path(str(c.get('file'))).stem}.png"
        if src.exists() and _recovery_stamp(src, dst):
            figs.append(f'<figure><img class=px alt="" src="img/{_e(dst.name)}"><figcaption>{_e(c.get("caption"))}'
                        f'</figcaption></figure>')
    if not figs:
        return ""
    return (f'<p class=small>{_e(f.get("checks_text") or "")}</p>' if f.get("checks_text") else "") + \
        f'<div class=checks>{"".join(figs)}</div>'


def _finds_html(out, alias):
    if not FINDS.exists():
        return "", []
    try:
        finds = json.loads(FINDS.read_text())
    except ValueError:
        return "", []
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    for f in finds:
        im, href = "<div></div>", ""
        if f.get("image"):
            run, cid = f["image"]["run"], int(f["image"]["id"])
            try:
                night = _night(json.loads((RUNS / run / "run.json").read_text()))
                srun, scid = _shown(run, cid, alias)
                href = f"nights/{night}.html" + (f"#{srun}-{scid}" if srun else "")
            except (OSError, ValueError):
                href = ""
            src = RUNS / run / "cands" / f"{cid:04d}.png"
            dst = out / "img" / f"find_{run}_{cid:04d}.png"
            if src.exists() and _stamp(src, dst):
                im = f'<img class=px alt="" src="img/{dst.name}">'
                if href:
                    im = f'<a href="{_e(href)}">{im}</a>'
        st = [_e(x) for x in (f.get("status_text") or "").split(" · ") if x]
        if f.get("status") in ("reported", "confirmed") and st:
            st[0] = f"<span class=red>{st[0]}</span>"
        rows.append(f'<div class="find{" dim" if f.get("status") == "dropped" else ""}">{im}<div>'
                    + (f'<h3><a class=plain href="{_e(href)}">{_e(f.get("title"))}</a></h3>' if href
                       else f'<h3>{_e(f.get("title"))}</h3>') + f'<p>{_e(f.get("text"))}</p>' + _checks_html(f, out)
                    + (f"<div class=st>{' · '.join(st)}</div>" if st else "") + "</div></div>")
    return f'<h2>Finds</h2><div class=finds>{"".join(rows)}</div>', finds


def _intro(finds):
    n = lambda s: sum(1 for f in finds if f.get("status") == s)
    word = lambda k: {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(k, str(k))
    pl = lambda k, s: f"{word(k)} {s}{'s' if k > 1 else ''}"
    bits = []
    if n("confirmed"):
        bits.append(f"<em>{pl(n('confirmed'), 'new asteroid')}</em> confirmed")
    if n("reported"):
        bits.append(f"<em>{pl(n('reported'), 'new asteroid')}</em> reported")
    if n("candidate"):
        bits.append(f"{pl(n('candidate'), 'candidate')} waiting for a second night")
    so_far = (" So far: " + ", ".join(bits) + ".") if bits else ""
    return ("<p class=intro>We search old public telescope images for asteroids too faint to see in any single "
            f"picture.{so_far}</p>")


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
            n = int(np.isin(np.asarray(Table.read(c)["status"]).astype(str), LEADS).sum()) if c.exists() else ""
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


def _links_section(finds):
    if not LINKS.exists():
        return ""
    t = Table.read(LINKS)
    if len(t) == 0 or "run" not in t.colnames:
        return ""
    rows = []
    for g in sorted(set(t["link"])):
        m = t[t["link"] == g]
        known = str(m["known"][0]) if "known" in m.colnames and str(m["known"][0]) not in ("", "--") else ""
        known = ", ".join(x.strip() for x in known.split(","))
        find = next((f for f in finds if f.get("image") and any(
            (str(r["run"]), int(r["id"])) == (f["image"]["run"], int(f["image"]["id"])) for r in m)), None)
        st = set(np.asarray(m["status"]).astype(str))
        label = (known or (f'{find["title"]} (see Finds)' if find else None)
                 or ("reported earlier by others" if "REPORTED" in st else "unconfirmed"))
        nights = ", ".join(_date(x) for x in sorted(set(np.asarray(m["night"]).astype(str))))
        rows.append([_e(label), nights, len(m)])
    return ("<h2>Seen on several nights</h2><p class='small mute'>Detections on different nights that move "
            "consistently, so they are the same object. This is how a lead gets confirmed.</p>"
            + _table(["Object", "Nights", "Detections"], rows, right=(2,)))


def export(out="/data/site", log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and not (out / MARKER).exists():
        raise SystemExit(f"{out} is not empty and was not created by export-site; refusing to write there")
    (out / MARKER).write_text("written by python -m hunt export-site\n")
    (out / "style.css").write_text(CSS)
    real, calib, alias = _load_runs()

    by = {}
    for i in real:
        by.setdefault(_night(i), []).append(i)
    (out / "nights").mkdir(exist_ok=True)
    OBJ_BACK.clear()            # leads found again by another night's own search: link back from there
    for i in real:
        for cid, fl in _followups(i["_dir"]).items():
            for fu in fl:
                if fu.get("other"):
                    OBJ_BACK.setdefault(fu["other"], []).append((i["_dir"].name, cid, str(i.get("night"))))
    if (out / "objects").exists():
        shutil.rmtree(out / "objects")          # rebuilt below from the current results
    nrows, written = [], set()
    for n in sorted(by, reverse=True):
        rs = sorted(by[n], key=lambda i: (str(i.get("ccdnum") or i.get("field")), _kind(i)))
        where = ", ".join(dict.fromkeys(_where(i) for i in rs))
        inst = rs[0].get("instrument") or ("DECam" if rs[0].get("survey") == "decam" else "")
        body = (f"<h1>{_e(_date(n))}</h1><p class=mute>{_e(where)} · {len(rs)} search{'es' if len(rs) > 1 else ''}"
                f"{' · ' + _e(inst) if inst else ''}</p>" + "".join(_search_block(i, out / "nights") for i in rs))
        (out / "nights" / f"{n}.html").write_text(_page(_date(n), body, depth=1))
        written.add(f"{n}.html")
        notes = sorted({NOTES[f["code"]][0] for i in rs for f in i.get("flags") or []
                        if f["level"] == "warn" and f["code"] in NOTES})
        nrows.append([f'<a href="nights/{n}.html">{_e(_date(n))}</a>', _e(where), max(i.get("epochs") or 0 for i in rs),
                      _f(max(float(i.get("maglim_median") or 0) for i in rs), 1),
                      len({k for i in rs for k in (i.get("known_recovered") or [])}),
                      sum(i.get("n_pass") or 0 for i in rs), _e(", ".join(notes))])

    finds_html, finds = _finds_html(out, alias)
    known = {k for i in real for k in (i.get("known_recovered") or [])}
    fields = {(_night(i), i.get("ccdnum") or (i.get("field"), i.get("ccd"), i.get("qid"))) for i in real}
    depth = max((float(i.get("maglim_median") or 0) for i in real), default=0)
    body = (_intro(finds) + finds_html
            + "<h2>So far</h2><div class=nums>"
            + f"<div><b>{len(by)}</b>nights searched</div><div><b>{len(fields)}</b>detector fields</div>"
            + f"<div><b>{len(known)}</b>known objects found again</div><div><b>{depth:.1f}</b>deepest magnitude</div></div>"
            + "<h2>Nights</h2>"
            + _table(["Night", "Constellation", "Images", "Depth", "Known", "Leads", "Notes"], nrows,
                     right=(2, 3, 4, 5), muted=(6,))
            + "<p class='small mute'>Depth is the faintest magnitude reached in a single image; stacking goes about "
              "one magnitude deeper. Leads are unconfirmed detections: most are noise, and only a second night can "
              "confirm one. Notes are explained on the <a href='method.html'>Method</a> page.</p>"
            + _links_section(finds))
    (out / "index.html").write_text(_page("Asteroid Hunt", body, on="index"))
    notes = "".join(f"<dt>{_e(a)}</dt><dd>{_e(b)}</dd>" for a, b in NOTES.values())
    (out / "method.html").write_text(_page("Method", METHOD.replace("{notes}", notes)
                                                   .replace("{credits}", _credits(real + calib)), on="method"))
    (out / "testing.html").write_text(_page("Testing", _testing(calib, real), on="testing"))

    # remove what earlier exports (incl. the old layout) wrote but this one did not; only inside our marked folder
    keep = {"style.css", MARKER, "index.html", "method.html", "testing.html", "img", "nights", "objects",
            "status.html", "status.json"}      # the status files are written by the notify tick (hunt/status.py)
    for p in list(out.iterdir()):
        if p.name not in keep:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    used = written | {"img"}
    for p in list((out / "nights").iterdir()):
        if p.name not in used:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    log(f"export-site: {len(real)} searches on {len(by)} nights, {len(calib)} calibration runs -> {out}")
    return out
