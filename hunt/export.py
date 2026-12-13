"""Read-only public copy of the results as a static website (plain HTML + images, no scripts, no server code).

    python -m hunt export-site [--out /data/site]

Meant to be served by a plain web server (e.g. nginx, see deploy/) and exposed to the internet. Deliberately leaves out
everything that is private or could be misused:
  * sky positions, times and motion directions of UNCONFIRMED candidates (status PASS/UNCHECKED/low/DUP): someone
    could otherwise report possible discoveries to the MPC first. Shown: images, brightness, speed, checks.
    Known (catalogued) and already-reported objects are shown in full.
  * review notes, logs, settings, file paths, job queue, archived runs.
Calibration runs (injected / scrambled) get a summary and the recovery table only.

Only writes inside --out, and only deletes files inside it if it carries this exporter's marker file.
"""
import html
import json
import shutil
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

RUNS = Path("/data/runs")
LINKS = Path("/data/links/links.ecsv")
MARKER = ".asteroid-hunt-site"
CONFIRMED = ("KNOWN", "REPORTED")
SHOW = ("PASS", "UNCHECKED", "KNOWN", "REPORTED")

CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:0;background:#0f1419;color:#d8dee6}
main{max-width:1150px;margin:0 auto;padding:18px}
a{color:#6cb6ff}h1,h2,h3{font-weight:600}h1{font-size:22px}h2{font-size:18px;margin-top:26px}
table{border-collapse:collapse;width:100%;margin:8px 0}th,td{padding:4px 8px;border-bottom:1px solid #26303b;text-align:left}
th{color:#9aa7b4;font-weight:500}td.n{text-align:right;font-variant-numeric:tabular-nums}
.card{background:#151c24;border:1px solid #26303b;border-radius:8px;padding:12px 14px;margin:10px 0}
.warn{color:#e3b341}.ok{color:#56d364}.mute{color:#8b98a5}.pass{color:#56d364;font-weight:600}
.badge{display:inline-block;padding:0 7px;border-radius:9px;background:#26303b;font-size:12px}
nav a{margin-right:14px}img{max-width:100%;border-radius:4px}
"""


def _e(x):
    return html.escape("" if x is None else str(x))


def _f(x, d=1):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return ""
    return "" if not np.isfinite(x) else f"{x:.{d}f}"


def _page(title, body, depth=0):
    up = "../" * depth
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>{_e(title)}</title><link rel="stylesheet" href="{up}style.css"></head>
<body><main><nav><a href="{up}index.html">Runs</a><a href="{up}links.html">Seen on several nights</a><a href="{up}about.html">About</a></nav>
{body}
<p class="mute" style="margin-top:30px">Read-only snapshot, generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.
Positions of unconfirmed candidates are withheld.</p></main></body></html>"""


def _table(headers, rows, num=()):
    h = "".join(f"<th>{_e(x)}</th>" for x in headers)
    out = []
    for r in rows:
        out.append("<tr>" + "".join(f"<td{' class=n' if i in num else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>")
    return f"<table><tr>{h}</tr>{''.join(out)}</table>"


def _flags_html(flags):
    if flags is None:
        return ""
    if not flags:
        return '<div class="card"><b>Checks</b><br><span class="ok">nothing unusual</span></div>'
    items = "".join(f'<div style="margin:4px 0"><span class="{"warn" if f["level"] == "warn" else "mute"}">'
                    f'{"⚠" if f["level"] == "warn" else "ℹ"} <b>{_e(f["code"].replace("_", " "))}</b></span> {_e(f["msg"])}</div>'
                    for f in flags)
    return f'<div class="card"><b>Checks</b>{items}</div>'


def _unit(i):
    if i.get("survey") == "decam":
        return f"DECam {i.get('night')} · field RA {_f(i.get('ra'))} Dec {_f(i.get('dec'))} · CCD {i.get('ccdnum')} · {i.get('filter')}"
    if i.get("field") is not None:
        return f"ZTF field {i.get('field')} / ccd {i.get('ccd')} / q{i.get('qid')} · {i.get('filter')}"
    return ""


def _is_calib(i):
    s = i.get("settings", {})
    return bool(s.get("inject") or s.get("scramble"))


def _run_page(d, i, outdir):
    calib = _is_calib(i)
    parts = [f"<h1>{_e(d.name)}</h1>",
             f'<p>{_e(_unit(i))}{" · <span class=badge>calibration test</span>" if calib else ""}</p>',
             _flags_html(i.get("flags"))]
    kv = [("search", {"night": "single night", "tno": "slow (TNO)", "mba": "asteroids"}.get(i.get("mode"), i.get("mode"))),
          ("speeds searched", f"{_f(i['settings'].get('vmin_arcsec_h'))}–{_f(i['settings'].get('vmax_arcsec_h'))} ″/h"
           if i.get("settings", {}).get("vmin_arcsec_h") is not None else ""),
          ("epochs", i.get("epochs")), ("single-image depth", f"{_f(i.get('maglim_median'), 2)} mag"),
          ("unknown candidates passing", f'<span class="pass">{i.get("n_pass")}</span>' if i.get("n_pass") else i.get("n_pass")),
          ("known objects found", ", ".join(i.get("known_recovered") or []) or "–"),
          ("expected known objects missed", ", ".join(i.get("known_missed") or []) or "none")]
    parts.append('<div class="card">' + "".join(f"<div><span class=mute>{_e(k)}:</span> {v if isinstance(v, str) and v.startswith('<') else _e(v)}</div>"
                                                for k, v in kv if v not in (None, "")) + "</div>")
    if calib:
        inj = d / "injection.ecsv"
        if inj.exists():
            t = Table.read(inj)
            bins = np.arange(np.floor(np.min(t["mag"])), np.max(t["mag"]) + 0.5, 0.5)
            rows = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (t["mag"] >= lo) & (t["mag"] < hi)
                if m.sum():
                    rows.append([f"{lo:.1f}–{hi:.1f}", f"{np.mean(t['passed'][m]):.0%}", int(m.sum())])
            parts.append("<h2>Synthetic objects recovered</h2>" + _table(["magnitude", "found", "n"], rows, num=(1, 2)))
        return parts
    cf = d / "candidates.ecsv"
    if not cf.exists():
        return parts
    c = Table.read(cf)
    st = np.asarray(c["status"]).astype(str)
    c = c[np.isin(st, SHOW)]
    st = np.asarray(c["status"]).astype(str)
    (outdir / "cands").mkdir(parents=True, exist_ok=True)
    conf_rows, unc_rows = [], []
    g = lambda r, k: r[k] if k in c.colnames else None
    for r, s in zip(c, st):
        cid = int(r["id"])
        png = d / "cands" / f"{cid:04d}.png"
        img = ""
        if png.exists():
            dst = outdir / "cands" / png.name
            if not dst.exists() or dst.stat().st_mtime < png.stat().st_mtime or dst.stat().st_size != png.stat().st_size:
                shutil.copy2(png, dst)
            img = f'<a href="cands/{png.name}">image</a>'
        if s in CONFIRMED:
            name = str(r["known"]) if "known" in c.colnames and str(r["known"]) not in ("", "--") else ""
            if not name and "mpc_dup_desig" in c.colnames:
                name = str(r["mpc_dup_desig"])
            conf_rows.append([cid, _e(s.lower()), _e(name), _f(g(r, "mag"), 2), _f(g(r, "rate_arcsec_h"), 1),
                              _f(g(r, "ra_mid"), 5), _f(g(r, "dec_mid"), 5), _f(g(r, "mjd_mid"), 4), img])
        else:
            unc_rows.append([cid, _f(g(r, "lh"), 1), _f(g(r, "mag"), 2), _f(g(r, "rate_arcsec_h"), 1),
                             g(r, "nobs") if g(r, "nobs") is not None else "", img])
    parts.append("<h2>Unconfirmed candidates</h2><p class=mute>Passed all cuts but not in any catalogue and not reported "
                 "before. Positions are withheld until confirmed. Single-night candidates need a second night.</p>"
                 + (_table(["#", "score", "mag", "speed ″/h", "epochs", ""], unc_rows, num=(1, 2, 3, 4)) if unc_rows else "<p>none</p>"))
    parts.append("<h2>Known / already reported objects</h2>"
                 + (_table(["#", "status", "object", "mag", "speed ″/h", "RA (deg)", "Dec (deg)", "MJD", ""], conf_rows,
                           num=(3, 4, 5, 6, 7)) if conf_rows else "<p>none</p>"))
    return parts


def _links_page(public_runs):
    if not LINKS.exists():
        return "<h1>Seen on several nights</h1><p>No links yet.</p>"
    t = Table.read(LINKS)
    if len(t) == 0 or "run" not in t.colnames:
        return "<h1>Seen on several nights</h1><p>No object has been linked across nights yet.</p>"
    rows = []
    for g in sorted(set(t["link"])):
        m = t[t["link"] == g]
        known = str(m["known"][0]) if "known" in m.colnames and str(m["known"][0]) not in ("", "--") else ""
        statuses = set(np.asarray(m["status"]).astype(str))
        confirmed = bool(known) or bool(statuses & set(CONFIRMED))
        for r in m:
            run = str(r["run"])
            rlink = f'<a href="runs/{_e(run)}/index.html">{_e(run)}</a>' if run in public_runs else _e(run)
            rows.append([g, _e(known or ("reported" if confirmed else "unconfirmed")), _e(r["night"]), rlink, int(r["id"]),
                         _f(r["mag"], 2),
                         _f(np.hypot(r["ra_rate"], r["dec_rate"]), 1),
                         _f(r["ra"], 5) if confirmed else "withheld", _f(r["dec"], 5) if confirmed else "withheld"])
    return ("<h1>Seen on several nights</h1><p class=mute>Candidates from different nights that move consistently: "
            "the same object seen again. This is how single-night candidates get confirmed.</p>"
            + _table(["link", "object", "night", "run", "#", "mag", "speed ″/h", "RA", "Dec"], rows, num=(4, 5, 6)))


ABOUT = """<h1>About</h1>
<p>A hobby search for faint asteroids and objects beyond Neptune in public archival telescope images (Dark Energy
Camera in Chile via NOIRLab, and the Zwicky Transient Facility via IRSA).</p>
<p>Many images of the same patch of sky taken during one night are shifted along thousands of possible
directions and speeds and added up ("shift-and-stack", using KBMOD on a graphics card). An object too faint to
see in any single image builds up into a visible dot when the shift matches its motion. Every candidate is then
checked: shape, brightness consistency, both halves of the night, known objects (SkyBoT, JPL) and observations
already published at the Minor Planet Center.</p>
<p>"Checks" are automatic warnings about results that look suspicious. Calibration tests add synthetic objects
(to measure how faint the search reaches) or scramble the image order (to count false alarms).</p>"""


def export(out="/data/site", log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and not (out / MARKER).exists():
        raise SystemExit(f"{out} is not empty and was not created by export-site; refusing to write there")
    (out / MARKER).write_text("written by python -m hunt export-site\n")
    (out / "style.css").write_text(CSS)
    rows, public = [], set()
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
        cf = d / "candidates.ecsv"
        if cf.exists() and not _is_calib(i):   # count from the list itself (older run.json could be stale)
            ct = Table.read(cf)
            st = np.asarray(ct["status"]).astype(str)
            i["n_pass"] = int(np.isin(st, ["PASS", "UNCHECKED"]).sum())
            if "known" in ct.colnames:
                i["known_recovered"] = sorted({str(k) for k, s_ in zip(ct["known"], st)
                                               if s_ == "KNOWN" and str(k) not in ("", "--", "None")})
        od = out / "runs" / d.name
        od.mkdir(parents=True, exist_ok=True)
        (od / "index.html").write_text(_page(d.name, "\n".join(_run_page(d, i, od)), depth=2))
        public.add(d.name)
        w = [f for f in i.get("flags") or [] if f["level"] == "warn"]
        rows.append([f'<a href="runs/{_e(d.name)}/index.html">{_e(d.name)}</a>' + (" <span class=badge>calibration</span>" if _is_calib(i) else ""),
                     _e(_unit(i)), i.get("epochs") or "", _f(i.get("maglim_median"), 2),
                     "–" if _is_calib(i) else (f'<span class="pass">{i["n_pass"]}</span>' if i.get("n_pass") else (i.get("n_pass") or 0)),
                     _e(", ".join(i.get("known_recovered") or [])),
                     (f'<span class="warn">⚠ {_e(", ".join(f["code"].replace("_", " ") for f in w))}</span>' if w
                      else ('<span class="ok">ok</span>' if i.get("flags") is not None else ""))])
    # remove pages of runs that are gone / archived (only inside our own marked folder)
    for od in (out / "runs").iterdir() if (out / "runs").exists() else []:
        if od.is_dir() and od.name not in public:
            shutil.rmtree(od)
    body = ("<h1>Asteroid hunt: results</h1><p class=mute>Each row is one search of one detector on one night. "
            "\"pass\" = unknown candidates that passed every cut (unconfirmed until seen again).</p>"
            + _table(["run", "data", "epochs", "depth (mag)", "pass", "known objects found", "checks"], rows, num=(2, 3, 4)))
    (out / "index.html").write_text(_page("Asteroid hunt", body))
    (out / "links.html").write_text(_page("Seen on several nights", _links_page(public)))
    (out / "about.html").write_text(_page("About", ABOUT))
    log(f"export-site: {len(public)} runs -> {out}")
    return out
