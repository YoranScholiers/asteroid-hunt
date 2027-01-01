"""DECam (Blanco 4 m, CTIO) from the NOIRLab Astro Data Archive: one CCD over one night's sequence.

Difference images are made here: each exposure minus the median of the whole night's sequence
(after alignment). Anything that moves more than ~2 PSF widths during the night drops out of the
median, so this suits single-night sequences of many exposures (e.g. 50-120 x 120 s). Slower
objects are partly subtracted; that sets the minimum rate (~0.7"/h for a 4 h night at 1.3" seeing).

Being polite to the archive (its server is slow; we don't know what it runs on):
  * only the CCD we need is requested, still Rice-compressed (~5 MB instead of the 318 MB exposure), and only
    that CCD of the mask file (earlier versions fetched the whole ~7 MB mask; those cached files are still used);
  * a few connections at a time (budget.limit(): 2, or up to 5 while holding the download permit that all our computers
    share; NOIRLab allows us 8 in total, 2026-12-23), >= MIN_INTERVAL_S between request starts,
    backoff on errors, and a circuit breaker that stops after repeated failures;
  * a slow answer (> SLOW_S: busy or throttled server) or an error switches to one connection and a gap that
    doubles up to MAX_GAP_S; fast answers relax it again. Slowness alone never stops a job; SLOW_STOP answers
    in a row near a timeout (> VERY_SLOW_S) do, like FAIL_STOP errors;
  * everything is cached under /data/decam/cache and never downloaded twice.
"""
import contextlib
import json
import math
import re
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from joblib import Parallel, delayed
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

# DECaLS headers carry non-standard cards (e.g. 'Nept'); astropy warns once per file and floods the logs
warnings.filterwarnings("ignore", category=fits.verify.VerifyWarning)
warnings.filterwarnings("ignore", message="The following header keyword is invalid")   # card.py, AstropyUserWarning

from . import budget, clouds
from .budget import ArchiveDown
from .stack import EDGE_PX, ZP_COMMON, finalize_stack, gaussian_kernel, reproject_bilinear

API = "https://astroarchive.noirlab.edu/api"
CACHE = Path("/data/decam/cache")
UA = {"User-Agent": "asteroid-hunt/0.1 (python-requests)"}
MIN_INTERVAL_S = 1.0
FAIL_STOP = 5                 # consecutive failed requests -> stop (ArchiveDown)
PIXSCALE = 0.263              # arcsec/px
CTIO = EarthLocation(lon=-70.81489 * u.deg, lat=-30.16606 * u.deg, height=2207 * u.m)
MPC_CODE = "W84"              # Cerro Tololo-DECam


class _Slots:
    """At most budget.limit() requests at a time; the limit may change while a job runs."""
    def __init__(self):
        self.n, self.cond = 0, threading.Condition()

    def __enter__(self):
        with self.cond:
            while self.n >= budget.limit():
                self.cond.wait(5)
            self.n += 1

    def __exit__(self, *a):
        with self.cond:
            self.n -= 1
            self.cond.notify_all()


_slots = _Slots()
_lock = threading.Lock()
_nolock = contextlib.nullcontext()
_state = dict(last=0.0, fails=0, slow=0, gap=MIN_INTERVAL_S, requests=0, bytes=0)
_single = threading.Lock()    # held around requests while the archive is strained: one request at a time
SLOW_S = 30.0                 # slower than this: the server is busy or throttling -> slow down (don't stop)
VERY_SLOW_S = 300.0           # slower than this (near a timeout) counts as trouble
SLOW_STOP = 3                 # consecutive very slow requests -> stop (ArchiveDown), like FAIL_STOP errors
MAX_GAP_S = 20.0


def _strain(why):
    """Back off: one connection at a time and a longer gap between requests (doubles up to MAX_GAP_S)."""
    _state["gap"] = min(MAX_GAP_S, max(10.0, _state["gap"] * 2))
    print(f"   archive strained ({why}): now 1 connection, >= {_state['gap']:.0f} s between requests", flush=True)


def _relax():
    if _state["gap"] > MIN_INTERVAL_S:
        _state["gap"] = max(MIN_INTERVAL_S, _state["gap"] / 2)
        if _state["gap"] <= MIN_INTERVAL_S:
            print("   archive responsive again: back to normal pacing", flush=True)


def _down(why):
    """Give up on the archive: every job on every computer leaves it alone for a day (hunt/budget.py)."""
    budget.report_outage(why)
    return ArchiveDown(why)


def usage():
    return dict(requests=_state["requests"], megabytes=round(_state["bytes"] / 1e6, 1))


def _request(method, url, tries=4, timeout=300, **kw):
    """The only function that talks to the archive. The 'noirlab' lock keeps the limits across processes, the download
    permit across computers (hunt/budget.py)."""
    with budget.session("NOIRLab request"):
        return _request1(method, url, tries, timeout, **kw)


class FileRefused(RuntimeError):
    """The archive works, but gives a server error for this one file (or one CCD of it), again and again."""


# One file with a lasting error is not an outage. From 28 to 31 December 2026 one CCD of one image of 2016-04-26 gave HTTP 500 at every
# try while other files arrived in between; each time that stopped all downloads for a day, and the next day began with the same file.
MAX_REFUSED = 3             # this many such files in one process: something bigger is wrong after all -> ArchiveDown
FILE_ERRORS = 6             # so many errors in a row for one file, whatever the CCD: the rest of that file is not asked for
_failing = set()            # files (or other addresses) of the errors since the last good answer
_refused = {}               # file -> addresses this process does not ask for again
_errors = {}                # file -> errors since it last gave something


def _file_id(url):
    m = re.search(r"/retrieve/([^/?]+)", url)
    return m.group(1) if m else None


def _may_ask(url):
    """Raises FileRefused or ArchiveDown when this address must not be asked for (any more)."""
    file = _file_id(url)
    if url in _refused.get(file, ()) or file in _refused and _errors.get(file, 0) >= FILE_ERRORS:
        raise FileRefused(f"the archive keeps giving an error for file {file}")
    if _state["fails"] >= FAIL_STOP and len(_failing) != 1:         # one file only: the next file tells if the archive is out
        raise _down(f"{_state['fails']} consecutive failures; stopping to spare the archive")
    if _state["slow"] >= SLOW_STOP:
        raise _down(f"{_state['slow']} requests in a row took over {VERY_SLOW_S:.0f} s; stopping to spare the archive")


def _request1(method, url, tries=4, timeout=300, **kw):
    file, ok0 = _file_id(url), _state.get("ok", 0)
    for attempt in range(tries):
        _may_ask(url)
        budget.ensure()
        strained = _state["gap"] > MIN_INTERVAL_S
        with _slots, (_single if strained else _nolock):
            with _lock:
                wait = _state["last"] + _state["gap"] - time.time()
                if wait > 0:
                    time.sleep(wait)
                _may_ask(url)                    # again: other connections may have failed while this one waited
                _state["last"] = time.time()
            t0 = time.time()
            try:
                r = requests.request(method, url, timeout=timeout, headers=UA, **kw)
                _state["requests"] += 1
                _state["bytes"] += len(r.content)
            except requests.RequestException as e:
                r, err = None, e
            dt = time.time() - t0
        if r is not None and r.status_code == 200:
            _state["fails"] = 0
            _state["ok"] = _state.get("ok", 0) + 1
            _failing.clear()
            _errors.pop(file, None)
            _state["slow"] = _state["slow"] + 1 if dt > VERY_SLOW_S else 0
            if dt > SLOW_S:     # busy or throttled: a slow answer is the server pacing us, so just go gently
                _strain(f"{dt:.0f} s for {len(r.content) / 1e6:.1f} MB")
            else:
                _relax()
            return r
        if r is not None and r.status_code == 404:
            raise FileNotFoundError(url)
        if r is not None and r.status_code in (400, 401, 403):     # our request is wrong/not allowed: no retry
            raise ValueError(f"NOIRLab HTTP {r.status_code}: {r.text[:300]}")
        _state["fails"] += 1
        _failing.add(file or url)
        n = _errors[file] = _errors.get(file, 0) + 1
        _strain(f"HTTP {r.status_code}" if r is not None else type(err).__name__)
        if file and n >= FILE_ERRORS:
            break
        time.sleep(min(300, 20 * 2 ** attempt))          # 20, 40, 80, 160 s
    if file and r is not None and len(set(_refused) | {file}) < MAX_REFUSED and (_failing <= {file} or _state.get("ok", 0) > ok0):
        _refused.setdefault(file, set()).add(url)
        raise FileRefused(f"the archive keeps giving an error (HTTP {r.status_code}) for file {file}")
    raise _down(f"giving up on {url} ({r.status_code if r is not None else err})")


# ------------------------------------------------------------------ finding a sequence
def find_exposures(night, proposal=None, ra=None, dec=None, radius=0.15, min_exptime=60):
    """instcal images (+ matching dqmask) of one night (caldat, YYYY-MM-DD) near (ra, dec).
    Returns a list of dicts sorted by time. One small metadata query, cached."""
    key = CACHE / "queries" / f"{night}_{proposal or 'any'}.json"
    if key.exists():
        rows = json.loads(key.read_text())
    else:
        search = [["instrument", "decam"], ["proc_type", "instcal"], ["caldat", night, night]]
        if proposal:
            search.append(["proposal", proposal])
        body = {"outfields": ["md5sum", "archive_filename", "prod_type", "dateobs_center", "exposure",
                              "ifilter", "ra_center", "dec_center", "proposal", "seeing", "filesize",
                              "release_date"],
                "search": search}
        r = _request("POST", f"{API}/adv_search/find/?limit=20000&format=json", json=body, timeout=600)
        rows = r.json()[1:]
        key.parent.mkdir(parents=True, exist_ok=True)
        key.write_text(json.dumps(rows))
    today = time.strftime("%Y-%m-%d", time.gmtime())
    stem = lambda r: "_".join(Path(r["archive_filename"]).name.split("_")[:3])   # c4d_YYMMDD_HHMMSS
    masks = {}
    for r in rows:
        if r["prod_type"] == "dqmask":
            masks[(stem(r), (r["ifilter"] or "")[:2], _version(r["archive_filename"]))] = r
    out = []
    for r in rows:
        if r["prod_type"] != "image" or (r["exposure"] or 0) < min_exptime or r["ra_center"] is None:
            continue
        if (r.get("release_date") or "")[:10] > today:     # still proprietary: never request it
            continue
        if ra is not None and _separation(r["ra_center"], r["dec_center"], ra, dec) > radius:
            continue
        m = masks.get((stem(r), (r["ifilter"] or "")[:2], _version(r["archive_filename"])))
        if m is None:
            continue
        out.append(dict(image=r["md5sum"], mask=m["md5sum"], name=Path(r["archive_filename"]).name,
                        date=r["dateobs_center"], exptime=r["exposure"], filter=(r["ifilter"] or "")[:2].strip(),
                        ra=r["ra_center"], dec=r["dec_center"], proposal=r["proposal"]))
    # The archive often holds one exposure in several reductions (community pipeline v1/v2, Legacy Surveys ls9/ls10,
    # ...). Searching two of them counts the same photons twice (single-exposure noise peaks then look like 2
    # detections, and a real object's track is weighed wrongly): keep ONE product per exposure, with its own mask.
    best = {}
    for e in out:
        k = (e["name"].split("_")[1], e["name"].split("_")[2])          # YYMMDD, HHMMSS
        if k not in best or _version_rank(e["name"]) > _version_rank(best[k]["name"]):
            best[k] = e
    out = sorted(best.values(), key=lambda x: x["date"])
    return out


def _separation(ra1, dec1, ra2, dec2):
    """Degrees between two places (a SkyCoord per image row took 95% of find_exposures' time)."""
    a1, d1, a2, d2 = (math.radians(float(x)) for x in (ra1, dec1, ra2, dec2))
    h = math.sin((d2 - d1) / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin((a2 - a1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h))))


def _version(filename):
    """Processing version of an archive file name: c4d_160311_005952_ooi_z_v1.fits.fz -> 'v1'."""
    return Path(filename).name.split(".")[0].split("_")[-1]


def _version_rank(filename):
    """Which reduction of an exposure to use: the DECam community pipeline (vN, newest first), then other
    NOIRLab reductions (aN, ...), then Legacy Surveys reprocessings (lsN). The searches were validated on vN."""
    v = _version(filename)
    num = int("".join(ch for ch in v if ch.isdigit()) or 0)
    kind = 3 if v[:1] == "v" and v[1:].isdigit() else 0 if v.startswith("ls") else 2 if v[1:].isdigit() else 1
    return kind, num


def ccd_boxes(e):
    """Sky boxes of every CCD of one exposure: {ccdnum: (ra_min, ra_max, dec_min, dec_max, hdu_idx)}.
    Documented HDU search (adv_search/find?rectype=hdu, fields hdu:ra_min.. hdu:CCDNUM); one small query, cached.
    CCDs the archive has no position for are left out ({} for a whole image without one, seen on 2021-09-07)."""
    key = CACHE / "hdus" / f"{e['image']}.json"
    if key.exists():
        rows = json.loads(key.read_text())
    else:
        body = {"outfields": ["md5sum", "hdu:hdu_idx", "hdu:ra_min", "hdu:ra_max", "hdu:dec_min", "hdu:dec_max",
                              "hdu:CCDNUM"],
                "search": [["instrument", "decam"], ["proc_type", "instcal"], ["md5sum", e["image"]]]}
        rows = _request("POST", f"{API}/adv_search/find/?rectype=hdu&limit=100&format=json", json=body,
                        timeout=300).json()[1:]
        key.parent.mkdir(parents=True, exist_ok=True)
        key.write_text(json.dumps(rows))
    return {int(r["hdu:CCDNUM"]): (float(r["hdu:ra_min"]), float(r["hdu:ra_max"]), float(r["hdu:dec_min"]),
                                   float(r["hdu:dec_max"]), int(r["hdu:hdu_idx"])) for r in rows
            if all(r[k] is not None for k in ("hdu:CCDNUM", "hdu:ra_min", "hdu:ra_max", "hdu:dec_min", "hdu:dec_max"))}


def ccd_at(boxes, ra, dec, margin_arcsec=0.0):
    """CCD whose box contains (ra, dec) at least `margin` inside its edges, or None (gap / off the camera)."""
    m = margin_arcsec / 3600
    for ccd, (r0, r1, d0, d1, _) in boxes.items():
        if r1 - r0 > 180:                       # box across RA 0/360, given as (0.05, 359.9); the archive gives (-0.06, 0.23)
            r0, r1 = r1 - 360, r0
        c = math.cos(math.radians(dec))
        x = r0 + (ra - r0) % 360
        if r0 + m / c <= x <= r1 - m / c and d0 + m <= dec <= d1 - m:
            return ccd
    return None


# Broad-band filters only. Narrow-band ones (N419, N540, N964, ... shown as N4/N5/N9/N1) pass a thin slice of light:
# 15-min narrow-band exposures of COSMOS were searched once by mistake (2016-03-10/11): shallow, and asteroids trail.
BROADBAND = ("g", "r", "i", "z", "Y", "u", "VR")
MAX_TRAIL_ARCSEC = 5.0          # drop exposures in which the fastest searched motion trails more than this


def usable(ex, vmax_arcsec_h=None, log=None):
    """Exposures worth searching: broad-band filter, and (given the fastest searched rate) not so long that the
    object smears into a streak the point-source search cannot see."""
    out = [e for e in ex if e["filter"] in BROADBAND]
    if log and len(out) < len(ex):
        log(f"   skipped {len(ex) - len(out)} narrow-band/unknown-filter exposures "
            f"({', '.join(sorted({e['filter'] for e in ex} - set(BROADBAND)))})")
    if vmax_arcsec_h:
        tmax = MAX_TRAIL_ARCSEC / vmax_arcsec_h * 3600
        keep = [e for e in out if float(e["exptime"]) <= tmax]
        if log and len(keep) < len(out):
            log(f"   skipped {len(out) - len(keep)} exposures longer than {tmax:.0f} s (motion up to "
                f"{vmax_arcsec_h:g}\"/h would trail over {MAX_TRAIL_ARCSEC:g}\")")
        out = keep
    return out


MIN_EXPOSURES = 10              # fewer images in one filter: no search (too shallow, too many false alarms)


def one_filter(ex):
    """The exposures of the most used filter: a search never mixes filters."""
    if not ex:
        return []
    fs = [e["filter"] for e in ex]
    f = max(sorted(set(fs)), key=fs.count)
    return [e for e in ex if e["filter"] == f]


def pointings(night, proposal=None, min_n=10):
    """Summary of the night: pointings (0.1 deg) with their exposure counts."""
    ex = find_exposures(night, proposal)
    groups = {}
    for e in ex:
        k = (round(e["ra"], 1), round(e["dec"], 1), e["filter"])
        groups.setdefault(k, []).append(e)
    return sorted(((k, len(v)) for k, v in groups.items() if len(v) >= min_n), key=lambda x: -x[1])


# ------------------------------------------------------------------ downloads
def _valid_fits(p):
    try:
        with fits.open(p) as h:
            h.verify("silentfix")
            return len(h) >= 1
    except Exception:
        return False


def _download(url, dest):
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = _request("GET", url, timeout=900)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(r.content)
    if not _valid_fits(tmp):
        tmp.unlink()
        raise RuntimeError(f"not a FITS file: {url}")
    tmp.rename(dest)
    return dest


def ccd_hdu_index(ccdnum):
    """Index of a CCD in DECam instcal files (verified against EXTNAME/CCDNUM after download)."""
    return int(ccdnum)


def _file_ccdnum(path):
    """CCDNUM of the image extension of a downloaded single-CCD file (-1 if unreadable)."""
    try:
        with fits.open(path) as h:
            ext = next(x for x in h[1:] if x.data is not None)
            return int(ext.header.get("CCDNUM", -1))
    except Exception:
        return -1


class CcdMissing(ValueError):
    """The file does not hold this CCD (it was dead that night)."""


_shifts = {}         # (date, processing version) -> {ccd: how many CCDs the files leave out before it}, learned here


def _shift(e, ccdnum):
    """How far this CCD's extension is moved down in the files of this night: as seen for this CCD, else for the
    nearest CCD seen, else 0."""
    seen = dict(_shifts.get((e["date"][:10], _version(e["name"])), {}))
    return seen[min(seen, key=lambda c: abs(c - ccdnum))] if seen else 0


def _fetch_ccd(e, ccdnum, img, key="image"):
    """One CCD of an exposure's image (key='image') or mask (key='mask'), checked against CCDNUM. Some instcal
    files leave out a dead CCD, so later extensions shift down by one: a wrong guess is fetched once more at the
    corrected index, and remembered for the other files of that night."""
    if img.exists():
        return True
    first = idx = max(1, ccd_hdu_index(ccdnum) - _shift(e, ccdnum))
    held = {}
    while idx > 0 and idx not in held and len(held) < 3:
        _download(f"{API}/retrieve/{e[key]}/?hdus=0,{idx}", img)
        got = held[idx] = _file_ccdnum(img)
        if got > 0:
            _shifts.setdefault((e["date"][:10], _version(e["name"])), {})[got] = got - idx
        if got == ccdnum:
            if key == "image":
                _note_broken(img, False)
            return True
        img.unlink(missing_ok=True)
        if got <= 0:
            if key == "image":
                _note_broken(img, True)
            break
        idx -= got - ccdnum
    # its place lies between two neighbours that both are in the file: this CCD is not
    kind = CcdMissing if any(held.get(i, 99) < ccdnum < held.get(i + 1, -1) for i in held) else ValueError
    raise kind(f"CCD {ccdnum} not found in the {key} of {e['name']} (extension {first} holds CCDNUM {held.get(first)})")


def _ccd_paths(e, ccdnum):
    """Cache paths of one exposure's CCD image and its mask (whole mask file if an older download has it)."""
    d = CACHE / e["date"][:10]
    img = d / f"{e['name'].replace('.fits.fz', '')}.ccd{ccdnum:02d}.fits"
    msk = d / f"{e['image']}.mask_{e['mask']}.fits.fz"
    if not msk.exists():
        msk = d / f"{e['image']}.mask_{e['mask']}.ccd{ccdnum:02d}.fits"
    return img, msk


def missing_files(exposures, ccdnum):
    """How many image/mask files fetch() would still have to download (0 = everything is cached). Images known to be
    broken are not asked for, so they (and their masks) don't count."""
    lacks = [(i, (not i.exists()) + (not m.exists())) for i, m in (_ccd_paths(e, ccdnum) for e in exposures)]
    return sum(n for i, n in lacks if n and not is_broken(i))


# Images that arrive complete but cannot be read (2021-05-07, exposure c4d_210508_032750, CCD 29: 4 x 5 MB for nothing).
# Only an answer that is a FITS file whose CCD can't be read counts, never a server error, a timeout or an outage.
BROKEN_AFTER = 2                # this many unreadable downloads (one could be a hiccup) ...
BROKEN_DAYS = 30                # ... then leave it alone this long; after that one new try, in case it was repaired
_broken_mu = threading.Lock()


def _broken_list():
    try:
        return json.loads((CACHE / "broken.json").read_text())
    except (OSError, ValueError):
        return {}


REFUSED_H = 20                  # an image the archive gave only server errors for (FileRefused) is left alone this long after the first time


def is_broken(img):
    b, now = _broken_list().get(img.name), time.time()
    return bool(b) and (b["n"] >= BROKEN_AFTER and now - b["last"] < BROKEN_DAYS * 86400
                        or bool(b.get("refused")) and now - b["last"] < REFUSED_H * 3600)


def _note_refused(imgs):
    """One more day on which the archive gave only errors for these images. Called at the end of a fetch in which the archive
    worked: never after an outage, which says nothing about one image."""
    if not imgs:
        return
    with _broken_mu:
        d, now = _broken_list(), time.time()
        for i in imgs:
            b = d.get(i.name, {})
            if not (b.get("refused") and now - b["last"] < REFUSED_H * 3600):
                d[i.name] = dict(n=b.get("n", 0) + 1, last=now, refused=True)
        _save_broken(d)


def _save_broken(d):
    tmp = CACHE / "broken.json.part"
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(CACHE / "broken.json")


def _note_broken(img, broken):
    """Count one more unreadable download of this image, or forget it because it is fine now. Called while downloading,
    so under the 'noirlab' lock: no other process writes the list."""
    with _broken_mu:
        d = _broken_list()
        if broken:
            d[img.name] = dict(n=d.get(img.name, {}).get("n", 0) + 1, last=time.time())
        elif d.pop(img.name, None) is None:
            return
        _save_broken(d)


def query_cached(night, proposal=None):
    """True if find_exposures(night, proposal) is answered from the cache (no archive request)."""
    return (CACHE / "queries" / f"{night}_{proposal or 'any'}.json").exists()


def _fetch_one(e, ccdnum, log, refused=None):
    """One exposure's CCD image + mask (cached). (img, mask) or None; ArchiveDown propagates.
    refused: a list that collects the images the archive gives only errors for, with the number of good answers so far."""
    img, msk = _ccd_paths(e, ccdnum)
    if not (img.exists() and msk.exists()) and is_broken(img):
        log(f"  left out {e['name']} CCD {ccdnum}: the archive's file is unreadable or not given out (next try later)")
        return None
    try:
        if not msk.name.endswith(".fits.fz"):
            try:
                _fetch_ccd(e, ccdnum, msk, key="mask")
            except (ArchiveDown, CcdMissing, FileRefused):
                raise
            except (ValueError, RuntimeError) as ex:    # fall back to the whole mask file
                log(f"  one-CCD mask of {e['name']} failed ({ex}); fetching the whole mask file")
                msk = CACHE / e["date"][:10] / f"{e['image']}.mask_{e['mask']}.fits.fz"
                _download(f"{API}/retrieve/{e['mask']}/", msk)
        _fetch_ccd(e, ccdnum, img)       # after its 30x smaller mask: a wrong guess of the extension costs little
        return img, msk
    except ArchiveDown:
        raise
    except FileRefused as ex:
        if refused is not None:
            refused.append((img, _state.get("ok", 0)))
        log(f"  left out {e['name']} CCD {ccdnum}: {ex}")
        return None
    except Exception as ex:
        log(f"  failed {e['name']} CCD {ccdnum}: {ex!r}")
        return None


def fetch(exposures, ccdnum, log=print):
    """Download one CCD of each image + each mask file (cached). Returns list of (img_path, mask_path) or None."""
    return fetch_ccds(exposures, [ccdnum], log=log)[int(ccdnum)]


def fetch_ccds(exposures, ccds, log=print):
    """Several CCDs of each exposure, EXPOSURE BY EXPOSURE (NOIRLab is tape-backed: once an exposure is staged its
    other CCDs come quickly, so all wanted CCDs of one exposure are fetched before the next one). At most
    budget.limit() requests at a time, the usual >= MIN_INTERVAL_S spacing (_request). Returns
    {ccd: [(img, mask) or None per exposure]}."""
    ccds = [int(c) for c in ccds]
    jobs = [(e, c) for e in exposures for c in ccds]
    todo = sum(missing_files(exposures, c) for c in ccds)
    log(f"DECam fetch: {len(exposures)} exposures x {len(ccds)} CCD(s), {todo} files to download "
        f"(cached: {2 * len(jobs) - todo}); {budget.wanted()} connections, >= {MIN_INTERVAL_S:.0f} s apart")
    t0 = time.time()
    done = [0]
    refused = []

    def one(job):
        try:
            return _fetch_one(*job, log, refused)
        finally:
            done[0] += 1
            if done[0] % (10 * len(ccds)) == 0:
                log(f"  {done[0] // len(ccds)}/{len(exposures)} exposures ready ({time.time() - t0:.0f} s, {usage()})")

    label = f"DECam download CCD {ccds[0]}" if len(ccds) == 1 else f"DECam download CCDs {','.join(map(str, ccds))}"
    # one downloading job at a time (jobs may run side by side)
    with (budget.session(label, log) if todo else contextlib.nullcontext()):
        if todo:
            budget.ensure(log)
        with ThreadPoolExecutor(budget.wanted()) as pool:
            res = list(pool.map(one, jobs))          # pool.map keeps the exposure-major order of the requests
        # only when the archive gave something AFTERWARDS: else it may have gone out. Still in the session: no other process writes
        _note_refused([i for i, ok in refused if _state.get("ok", 0) > ok])
    log(f"DECam fetch done in {time.time() - t0:.0f} s; archive usage {usage()}")
    out = {c: [] for c in ccds}
    for (e, c), r in zip(jobs, res):
        out[c].append(r)
    return out


# ------------------------------------------------------------------ stack
def _read(img_path, msk_path, ccdnum):
    with fits.open(img_path) as h:
        prim = h[0].header
        ext = next(x for x in h[1:] if x.data is not None)
        if int(ext.header.get("CCDNUM", -1)) != ccdnum:
            raise ValueError(f"{img_path.name}: got CCDNUM {ext.header.get('CCDNUM')} instead of {ccdnum}")
        data = ext.data.astype(np.float32)
        hdr = ext.header
    with fits.open(msk_path) as h:
        m = next(x for x in h[1:] if int(x.header.get("CCDNUM", -1)) == ccdnum)
        # DECam Community Pipeline mask values: 1 bad pixel, 2 no data, 3 saturated, 4 bleed trail,
        # 5 cosmic ray, 6 low weight, 7 "transient" (found by comparing overlapping exposures: this is
        # exactly the moving objects we look for!), 8 streak. Keep 7; mask the rest.
        bad = (m.data != 0) & (m.data != 7)
    sat = float(hdr.get("SATURATE", np.inf))
    bad |= binary_dilation(data >= 0.9 * sat, iterations=12)        # ~3": bleed trails, wings
    data[bad] = np.nan
    zp = float(prim.get("MAGZERO", np.nan))           # for counts in this exposure; missing if CP photometry failed
    exptime = float(prim["EXPTIME"])
    mjd = float(prim["MJD-OBS"]) + exptime / 2 / 86400
    fwhm = float(hdr.get("FWHM", 4.5))                # px
    return data, hdr, zp, mjd, fwhm, exptime


def _load_one(img_path, msk_path, ccdnum, ref_hdr, shape, quality=False):
    """(img, mjd, fwhm, exptime, zp); with quality=True also the cloud-check measurements (hunt/clouds.py)."""
    data, hdr, zp, mjd, fwhm, exptime = _read(img_path, msk_path, ccdnum)
    sky = np.nanmedian(data)
    data -= sky
    if np.isfinite(zp):          # without a zero point the image stays in counts; callers must handle zp = NaN
        data *= 10 ** (-0.4 * (zp - ZP_COMMON))
        sky = sky * 10 ** (-0.4 * (zp - ZP_COMMON))
    img = reproject_bilinear(data, WCS(hdr), WCS(ref_hdr), shape)
    good = binary_erosion(np.isfinite(img), iterations=EDGE_PX, border_value=0)
    img[~good] = np.nan
    if quality:
        return (img, mjd, fwhm, exptime, zp), clouds.measure(img, sky, len(_stars(img, 10.0, fwhm)), fwhm)
    return img, mjd, fwhm, exptime, zp


def _nanmedian_rows(cube, rows=64):
    T, H, W = cube.shape
    out = np.empty((H, W), np.float32)

    def part(y):
        out[y:y + rows] = np.nanmedian(cube[:, y:y + rows], axis=0)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(part, range(0, H, rows)))
    return out


GHOST_RATIO = 3.0       # a moving object is at least this many times brighter, while it is there, than its smear in the median
GHOST_NSIG = 8.0        # and at least this many sigma in a few consecutive exposures together
GHOST_SHARE = 0.5       # share of a source's pixels that must say so
GHOST_AREA = 40.0       # largest smear, in seeing widths squared (bigger = uneven sky at an edge, not an object)


def _smooth(a, sig):
    """PSF-smoothed image; NaN where the pixel, or more than 30% of the light around it, is missing."""
    ok = np.isfinite(a)
    w = gaussian_filter(ok.astype(np.float32), sig)
    v = gaussian_filter(np.where(ok, a, 0).astype(np.float32), sig)
    with np.errstate(invalid="ignore", divide="ignore"):
        v /= w
    v[~ok | (w < 0.7)] = np.nan
    return v


def moving_pixels(cube, tmpl, fwhm_px):
    """Pixels whose light in the night's median comes from something that passed by (2026-12-29). A slow, bright object
    stays long enough on each pixel to leave a faint smear in the median; masked as a 'star', it hid the object itself
    (2008 UK208 and 2017 HJ27, V 21 and 22, 2021-09-09). A star is as bright in a few consecutive exposures as in the
    median, whatever the time of the night; a passing object is far brighter for a short while. Compared in medians of 3
    exposures (bright ones) and of a third of the night (fainter ones), so one cosmic ray or satellite never counts."""
    T = len(cube)
    sig = fwhm_px / 2.355
    ts = _smooth(tmpl, sig)
    ts -= np.nanmedian(ts[::4, ::4])

    def one(c):
        if len(c) == 3:                 # median of three; NaN where one of them is missing
            part = np.maximum(np.minimum(c[0], c[1]), np.minimum(np.maximum(c[0], c[1]), c[2]))
        else:
            part = _nanmedian_rows(c)
            part[np.isfinite(c).sum(0) < 3] = np.nan
        part = _smooth(part, sig)
        part -= np.nanmedian(part[::4, ::4])
        noise = 1.4826 * np.nanmedian(np.abs(part[::4, ::4] - ts[::4, ::4]))
        with np.errstate(invalid="ignore"):
            return (part > GHOST_NSIG * noise) & (part > GHOST_RATIO * ts)

    blocks = [cube[k * n:(k + 1) * n] for n in sorted({3, max(3, T // 3)}) for k in range(T // n)]
    out = np.zeros(tmpl.shape, bool)
    for m in Parallel(n_jobs=8, prefer="threads", return_as="generator")(delayed(one)(c) for c in blocks):
        out |= m
    return out


def template_source_mask(tmpl, fwhm_px, nsig=3.0, grow=0, moving=None, log=None):
    """Static sources (stars, galaxies) detected in the deep nightly median. Without PSF matching their
    residuals in single exposures change sign with the seeing and add up along slow tracks, so they are
    masked in every epoch. A moving object only loses the few epochs in which it crosses one.
    moving (moving_pixels): sources that are mostly the smear of a passing object are not masked."""
    import sep
    t = np.ascontiguousarray(np.nan_to_num(tmpl, nan=0.0), dtype=np.float32)
    bad = ~np.isfinite(tmpl)
    bkg = sep.Background(t, mask=bad, bw=128, bh=128)
    t -= bkg.back()
    sep.set_extract_pixstack(5_000_000)
    sep.set_sub_object_limit(4096)
    _, seg = sep.extract(t, nsig, err=bkg.globalrms, mask=bad, minarea=5, segmentation_map=True)
    m = seg > 0
    if moving is not None:
        n = np.bincount(seg.ravel())
        smear = np.bincount(seg.ravel(), weights=moving.ravel()) >= GHOST_SHARE * np.maximum(n, 1)
        smear &= n <= GHOST_AREA * fwhm_px ** 2
        smear[0] = False
        m &= ~smear[seg]
        if log:
            log(f"{int(smear.sum())} of {len(n) - 1} sources in the night's median are smears of moving objects: not masked")
    return binary_dilation(m, iterations=max(2, int(round(fwhm_px))) + int(grow))


def relative_scale(img, tmpl, bright=None, s_i=None, s_t=None, min_stars=20):
    """Flux scale k with k*img ~ tmpl: median flux ratio of stars measured in both with a large circular
    aperture (radius 3x the worse FWHM, so seeing differences don't matter) after background maps. Stars: well-measured, unsaturated, unmasked sources of the template. None if too few."""
    import sep
    s = max(s_i or 1.5, s_t or 1.5)
    r = 3.0 * 2.355 * s
    t = np.ascontiguousarray(np.nan_to_num(tmpl), dtype=np.float32)
    a = np.ascontiguousarray(np.nan_to_num(img), dtype=np.float32)
    bad_t, bad = ~np.isfinite(tmpl), ~np.isfinite(img) | ~np.isfinite(tmpl)
    bkg = sep.Background(t, mask=bad_t, bw=128, bh=128)
    t -= bkg.back()          # 128-px background maps (an annulus fails on heavily masked areas)
    a -= sep.Background(a, mask=bad, bw=128, bh=128).back()
    objs = sep.extract(t, 20.0, err=bkg.globalrms, mask=bad_t, minarea=9)
    H, W = t.shape
    x, y = objs["x"], objs["y"]
    keep = (objs["flag"] == 0) & (x > r + 10) & (x < W - r - 10) & (y > r + 10) & (y < H - r - 10)
    if keep.sum() > 2 * min_stars:     # drop the brightest (saturation / non-linearity) and the faintest
        lo, hi = np.percentile(objs["flux"][keep], [20, 95])
        keep &= (objs["flux"] > lo) & (objs["flux"] < hi)
    x, y = x[keep], y[keep]
    if len(x) < min_stars:
        return None
    ft, _, fl_t = sep.sum_circle(t, x, y, r, mask=bad)
    fi, _, fl_i = sep.sum_circle(a, x, y, r, mask=bad)
    ok = ((fl_t & sep.APER_HASMASKED) == 0) & ((fl_i & sep.APER_HASMASKED) == 0) & (fi > 0) & (ft > 0)
    if ok.sum() < min_stars:
        return None
    q = ft[ok] / fi[ok]
    for _ in range(3):                  # clipped median (variables, blends, cosmic rays)
        med = np.median(q)
        mad = 1.4826 * np.median(np.abs(q - med))
        q = q[np.abs(q - med) < 3 * max(mad, 1e-6 * med)]
    return float(np.median(q)) if len(q) >= min_stars else None


def _stars(img, nsig, fwhm_px, min_flux_pct=20, max_flux_pct=95):
    """Windowed centroids of well-measured, unsaturated point sources (background-subtracted image)."""
    import sep
    bad = ~np.isfinite(img)
    a = np.ascontiguousarray(np.nan_to_num(img), dtype=np.float32)
    bkg = sep.Background(a, mask=bad, bw=128, bh=128)
    a -= bkg.back()
    o = sep.extract(a, nsig, err=bkg.globalrms, mask=bad, minarea=9)
    o = o[o["flag"] == 0]
    if len(o) > 40:
        lo, hi = np.percentile(o["flux"], [min_flux_pct, max_flux_pct])
        o = o[(o["flux"] > lo) & (o["flux"] < hi)]
    if not len(o):
        return np.zeros((0, 2))
    x, y, fl = sep.winpos(a, o["x"], o["y"], fwhm_px / 2.355)
    ok = fl == 0
    return np.column_stack([x[ok], y[ok]])


def register_affine(img, ref_xy, fwhm_px, max_shift=100.0, tol=1.5, min_stars=20):
    """Affine map template pixel -> frame pixel from star matches: (A (2x3), rms px, n) or None.
    A frame whose WCS is off (CP astrometry failed: no SCAMP solution) is shifted/rotated by up to
    max_shift px. The shift is found by voting over all star pairs, then matches are refined with an
    affine least-squares fit with 3-sigma clipping."""
    xy = _stars(img, 10.0, fwhm_px)
    if len(xy) < min_stars or len(ref_xy) < min_stars:
        return None
    tree = cKDTree(xy)
    near = tree.query_ball_point(ref_xy, max_shift)
    dd = np.concatenate([xy[p] - r for p, r in zip(near, ref_xy) if p] or [np.zeros((0, 2))])
    if len(dd) < min_stars:
        return None
    nb = int(2 * max_shift)
    H, ex, ey = np.histogram2d(dd[:, 0], dd[:, 1], bins=nb, range=[[-max_shift, max_shift]] * 2)
    i, j = np.unravel_index(np.argmax(H), H.shape)
    shift = np.array([(ex[i] + ex[i + 1]) / 2, (ey[j] + ey[j + 1]) / 2])
    pred = ref_xy + shift
    A = np.array([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]])
    rad = tol + 1.0
    for _ in range(4):
        dist, k = tree.query(pred, distance_upper_bound=rad)
        ok = np.isfinite(dist)
        if ok.sum() < min_stars:
            return None
        P = np.column_stack([ref_xy[ok], np.ones(ok.sum())])
        Q = xy[k[ok]]
        keep = np.ones(len(P), bool)
        for _ in range(3):
            A = np.linalg.lstsq(P[keep], Q[keep], rcond=None)[0].T
            r = np.hypot(*(P @ A.T - Q).T)
            sig = max(1.4826 * np.median(r[keep]), 0.02)
            keep = r < 3 * sig
        pred = np.column_stack([ref_xy, np.ones(len(ref_xy))]) @ A.T
        rad = max(tol, 4 * sig)
    rms = float(np.sqrt(np.mean(r[keep] ** 2)))
    return A, rms, int(keep.sum())


def resample_affine(img, A):
    """img resampled so that out[template pixel p] = img[A p] (bilinear; NaN where any input is NaN)."""
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    fx = A[0, 0] * xx + A[0, 1] * yy + A[0, 2]
    fy = A[1, 0] * xx + A[1, 1] * yy + A[1, 2]
    good = np.isfinite(img)
    out = map_coordinates(np.where(good, img, 0).astype(np.float32), [fy, fx], order=1, mode="constant", cval=0.0,
                          prefilter=False)
    cover = map_coordinates(good.astype(np.float32), [fy, fx], order=1, mode="constant", cval=0.0, prefilter=False)
    out[cover < 0.999] = np.nan
    return out


def _max_displacement(A, shape):
    H, W = shape
    c = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1], [W / 2, H / 2, 1]], float)
    return float(np.max(np.hypot(*(c @ A.T - c[:, :2]).T)))


class NoCalibration(ValueError):
    """No image of the night has a brightness calibration (2021-09-07): nothing to search, and the same next time."""


class EmptyImages(ValueError):
    """The images of this detector have no usable pixels left, so no depth: nothing to search (2021-09-07, RA 311.3:
    16 searches ended as 'finished, 0 leads' and their tests crashed on a depth of nan)."""


def scale_missing_zp(res, names, log=print, min_ref=5, max_ref=40, max_dzp=1.5, max_rms=0.3, n_check=5):
    """Exposures whose CP calibration failed (no MAGZERO) are rescued with the stars, against a template of
    the calibrated exposures:
      1. astrometry: in such frames the CP astrometric fit usually failed too (no SCAMP solution; the WCS
         can be off by ~10"), so each is registered to the template with an affine star fit and resampled;
         dropped if the fit is worse than max_rms px;
      2. photometry: flux scale from the stars; dropped if the implied zero point is more than max_dzp below
         the calibrated median (thick cloud: the frame adds little).
    A few calibrated frames are checked the same way (their offsets should be ~0). res: _load_one tuples.
    Returns (res with corrected entries, list of dropped indices)."""
    cal = [k for k, r in enumerate(res) if np.isfinite(r[4])]
    miss = [k for k, r in enumerate(res) if not np.isfinite(r[4])]
    if not miss:
        return res, []
    if len(cal) < min_ref:
        log(f"DECam: {len(miss)} exposure(s) without MAGZERO and only {len(cal)} calibrated: skipped")
        return res, miss
    pick = [cal[i] for i in np.linspace(0, len(cal) - 1, min(max_ref, len(cal))).astype(int)]
    tmpl = _nanmedian_rows(np.stack([res[k][0] for k in pick]))
    fwhm_t = float(np.median([res[k][2] for k in pick]))
    s_t = fwhm_t / 2.355
    ref_xy = _stars(tmpl, 10.0, fwhm_t)
    zp_med = float(np.median([res[k][4] for k in cal]))
    chk = []
    for k in [cal[i] for i in np.linspace(0, len(cal) - 1, min(n_check, len(cal))).astype(int)]:
        r = register_affine(res[k][0], ref_xy, res[k][2])
        if r:
            chk.append(_max_displacement(r[0], tmpl.shape))
    if chk:
        log(f"DECam: registration check on {len(chk)} calibrated exposures: max offset {max(chk):.2f} px")
    bright = template_source_mask(tmpl, fwhm_t)
    out, dropped, zps, offs = list(res), [], [], []
    for k in miss:
        img, mjd, fwhm, exptime, _ = res[k]
        why = None
        if np.isnan(img).mean() > 0.5:
            why = "mostly masked"
        else:
            r = register_affine(img, ref_xy, fwhm)
            if r is None:
                why = "too few stars to register"
            elif r[1] > max_rms:
                why = f"registration rms {r[1]:.2f} px"
            else:
                off = _max_displacement(r[0], img.shape)
                if off > 0.1:
                    img = resample_affine(img, r[0])
                offs.append(off)
        f = None if why else relative_scale(img, tmpl, bright, fwhm / 2.355, s_t)
        zp = ZP_COMMON - 2.5 * np.log10(f) if f else np.nan
        if why is None and (not np.isfinite(zp) or abs(zp - zp_med) > max_dzp):
            why = "no usable stars for the flux scale" if f is None else f"relative zero point {zp:.2f} vs median {zp_med:.2f}"
        if why:
            dropped.append(k)
            log(f"DECam: {names[k]}: no MAGZERO, {why}; skipped")
            continue
        out[k] = (img * f, mjd, fwhm, exptime, zp)
        zps.append(zp)
    if zps:
        log(f"DECam: {len(zps)} exposure(s) without MAGZERO registered and scaled on the stars "
            f"(WCS offsets corrected up to {max(offs):.1f} px, median {np.median(offs):.1f}; relative zero points "
            f"{min(zps):.2f}..{max(zps):.2f}, calibrated median {zp_med:.2f})")
    return out, dropped


BKG_MESH = 64     # px; smooth residual background removed from each difference epoch (0 = off)
# Image cleaning default (user, 2026-12-16: a clear A/B winner becomes the default): leave out the noisiest 20% of
# a night's DECam exposures. A/B on 2019-07-08 c27: asteroid speeds depth 62% -> 75% of 300 fakes, scrambled false
# alarms 4 -> 1, known 4/4; distant-object speeds 71% -> 79%, false alarms 8 -> 6, no more search-limit hits.
DROP_NOISY = 0.2


def block_scatter(d, var, b=64):
    """Scatter of b x b block means in units of the white-noise expectation (1 = clean difference image)."""
    H, W = d.shape
    blk = d[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b)
    n = np.isfinite(blk).sum(axis=(1, 3))
    ok = n > 0.5 * b * b
    if ok.sum() < 10:
        return float("nan")
    with np.errstate(invalid="ignore"):
        m = np.nanmean(blk, axis=(1, 3))[ok]
    z = m / (np.sqrt(np.nanmedian(var)) / np.sqrt(n[ok]))
    return float(1.4826 * np.median(np.abs(z - np.median(z))))


def subtract_background(d, mesh=BKG_MESH):
    """In place: remove a smooth (mesh-px, sigma-clipped) background from a difference image. Point
    sources and short trails are far smaller than the mesh and survive; leftover sky gradients,
    scattered light and large-scale template mismatch go."""
    import sep
    bad = ~np.isfinite(d)
    a = np.ascontiguousarray(np.nan_to_num(d), dtype=np.float32)
    d -= sep.Background(a, mask=bad, bw=mesh, bh=mesh, fw=3, fh=3).back()


def cleaning_record(drop_noisy=0.0, mask_grow=0, bkg_mesh=BKG_MESH, dropped=0, cloudy=None, keep_movers=False):
    """run.json `cleaning`: the image-cleaning options that made a run, with a short method name ('standard',
    'drop-noisy 0.2', 'drop-noisy 0.2 + mask-grow 3', ...). Runs without this key were made before 2026-12-16 with
    'standard' (unless their settings say otherwise)."""
    parts = []
    if drop_noisy:
        parts.append(f"drop-noisy {float(drop_noisy):g}")
    if cloudy is not None:
        parts.append(f"cloud-check v{clouds.VERSION}")
    if mask_grow:
        parts.append(f"mask-grow {int(mask_grow)}")
    if bkg_mesh != BKG_MESH:
        parts.append(f"bkg-mesh {int(bkg_mesh or 0)}")
    if keep_movers:
        parts.append("keep-movers")
    out = dict(method=" + ".join(parts) or "standard", drop_noisy=float(drop_noisy or 0), dropped=int(dropped),
               mask_grow=int(mask_grow or 0), bkg_mesh=int(bkg_mesh or 0))
    if cloudy is not None:            # exposures the cloud check called cloudy (some may be among the noisy ones)
        out.update(cloud_check=clouds.VERSION, cloudy=int(cloudy))
    if keep_movers:
        out["keep_movers"] = True
    return out


def stack_from_res(ok_names, res, ref_hdr, shape, log, max_epochs=40, static_frac=0.5, bkg_mesh=BKG_MESH,
                   mask_grow=0, drop_noisy=0.0, keep_movers=False, fakes=None, label="DECam", unit="", pixscale=PIXSCALE, location=CTIO, mpc_code=MPC_CODE, instrument="DECam",
                   t0=None, info=None, quality=None):
    """Instrument-independent part of a single-night sequence: res = [(img on the reference grid, mjd, fwhm px,
    exptime, zp)], images already scaled to ZP_COMMON. Difference against the night's median, mask static sources,
    group consecutive exposures into epochs, remove a smooth background -> Stack.
    fakes: function that plants fake objects in the images BEFORE the median is taken (inject.raw), so the test also sees
    what the median and the star mask do to them; what it returns ends up in Stack.fakes.
    quality: the cloud-check measurements of each exposure (hunt/clouds.py) = cloudy exposures are left out too."""
    t0 = t0 or time.time()
    ok_names = list(ok_names)
    mjd = np.sort([float(r[1]) for r in res])
    if len(mjd) > 1 and np.min(np.diff(mjd)) * 86400 < 1.0:
        # the same exposure twice (e.g. two reductions of it, 2026-12-15): noise would count as two sightings
        raise RuntimeError(f"{label}: two images with the same exposure time ({ok_names}); refusing to stack them")
    dropped, applied = 0, bool(drop_noisy) and len(res) >= 10      # too few exposures: nothing is left out
    keep, cloudy = np.ones(len(res), bool), None
    if applied:       # default since 2026-12-16 (DROP_NOISY): leave out the noisiest exposures
        noise = np.array([1.4826 * np.nanmedian(np.abs(r[0][::8, ::8] - np.nanmedian(r[0][::8, ::8]))) for r in res])
        if not np.isfinite(noise).any():
            raise EmptyImages(f"the {len(res)} images left of {unit} are empty (no pixels to measure)")
        keep = noise <= np.nanquantile(noise, 1.0 - float(drop_noisy))          # an empty image (NaN) is left out
        log(f"{label}: --drop-noisy {drop_noisy}: leaving out {int((~keep).sum())} of {len(res)} exposures "
            f"(noise > {np.nanquantile(noise, 1.0 - float(drop_noisy)):.3g})")
    if quality is not None:
        a = clouds.assess(quality, [r[4] for r in res], [r[3] for r in res])
        out = clouds.leave_out(a, already=~keep)
        cloudy, extra = int(a["cloudy"].sum()), out & keep
        log(f"{label}: --cloud-check: {cloudy} of {len(res)} exposures look cloudy; leaving out {int(extra.sum())} more")
        for k in np.flatnonzero(a["cloudy"]):
            log(f"{label}:   {'left out' if out[k] else 'kept (few cloudy ones, or too much signal to lose)'}: {ok_names[k]}: {a['why'][k]} ({a['dim'][k]:.2f} mag dimmer, "
                f"stars {a['stars'][k]:.0%}, sky {a['sky'][k]:.1f}x, patchiness {a['patchy'][k]:.1f})")
        keep &= ~out
    if not keep.all():
        res = [r for r, k in zip(res, keep) if k]
        ok_names = [n for n, k in zip(ok_names, keep) if k]
        dropped = int((~keep).sum())
    clean = cleaning_record(drop_noisy if applied else 0.0, mask_grow, bkg_mesh, dropped, cloudy, keep_movers)
    log(f"{label}: image cleaning: {clean['method']}")
    cube = np.stack([r[0] for r in res])
    mjd = np.array([r[1] for r in res])
    fwhm = np.array([r[2] for r in res])
    expt = np.array([r[3] for r in res])
    log(f"{label}: {len(res)} exposures of {unit} aligned ({time.time() - t0:.0f} s); "
        f"seeing median {np.median(fwhm) * pixscale:.2f}\"")

    planted = fakes(cube, mjd, fwhm, expt, pixscale) if fakes else None
    # template = median of the night; difference in place
    tmpl = _nanmedian_rows(cube)
    moving = moving_pixels(cube, tmpl, float(np.median(fwhm))) if keep_movers else None
    srcmask = template_source_mask(tmpl, float(np.median(fwhm)), grow=mask_grow, moving=moving,
                                   log=lambda m: log(f"{label}: {m}"))
    del moving
    cube -= tmpl[None]
    del tmpl
    cube[:, srcmask] = np.nan
    log(f"{label}: masked {srcmask.mean():.1%} of the CCD around static sources found in the night's median")
    N = len(res)
    sig = np.array([1.4826 * np.nanmedian(np.abs(c[::4, ::4] - np.nanmedian(c[::4, ::4]))) for c in cube])
    var_pix = sig ** 2 * (1 + np.pi / 2 / N)          # + noise of the median template
    for t in range(N):
        cube[t][np.abs(cube[t]) > 200 * sig[t]] = np.nan

    # group consecutive exposures (GPU memory, and S/N per epoch); inverse-variance weighted
    g = max(1, int(np.ceil(N / max_epochs)))
    T = int(np.ceil(N / g))
    H, W = shape
    sci = np.empty((T, H, W), np.float32)
    var = np.empty((T, H, W), np.float32)
    times, sigp, names, maglim, exps = [], [], [], [], []
    before, after = [], []
    for k in range(T):
        sl = slice(k * g, min(N, (k + 1) * g))
        w = (1.0 / var_pix[sl])[:, None, None] * np.isfinite(cube[sl])
        wsum = w.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            sci[k] = np.nansum(np.nan_to_num(cube[sl]) * w, 0) / wsum
            var[k] = 1.0 / wsum
        sci[k][wsum == 0] = np.nan
        var[k][wsum == 0] = np.nan
        times.append(float(np.mean(mjd[sl])))
        sp = float(np.sqrt(np.mean((fwhm[sl] / 2.355) ** 2)))
        sigp.append(sp)
        exps.append(float(expt[sl].sum()))
        names.append(",".join(ok_names[sl]))
        if bkg_mesh:
            before.append(block_scatter(sci[k], var[k]))
            subtract_background(sci[k], bkg_mesh)
            after.append(block_scatter(sci[k], var[k]))
        noise = float(np.sqrt(np.nanmedian(var[k])))
        maglim.append(ZP_COMMON - 2.5 * np.log10(5 * noise * np.sqrt(4 * np.pi) * sp))
    del cube
    psfs = [gaussian_kernel(s, size=max(15, int(6 * s) | 1)) for s in sigp]
    log(f"{label}: {N} exposures -> {T} epochs of {g}; single-epoch depth median {np.median(maglim):.2f} mag")
    if bkg_mesh:
        log(f"{label}: background residuals on 64 px scales (1 = pure noise): median {np.nanmedian(before):.1f} "
            f"(max {np.nanmax(before):.1f}) -> {np.nanmedian(after):.1f} after a {bkg_mesh}-px background fit")
    st = finalize_stack(sci, var, psfs, np.array(sigp), np.array(times), WCS(ref_hdr), names, np.array(maglim),
                        t0, log, static_frac=static_frac, pixscale=pixscale, location=location, mpc_code=mpc_code,
                        exptime=float(np.median(exps)), instrument=instrument)
    # the per-pixel noise above underestimates PSF-scale noise (reprojection correlates pixels); the
    # renormalisation measured the factor, so the depth estimate takes it into account too
    fac = np.asarray(st.info.get("noise_renorm_native", np.ones(T)), float)
    st.maglim = st.maglim - 2.5 * np.log10(np.clip(fac, 1e-3, None))
    st.info.update(exposures_used=N, **(info or {}))
    if planted is not None:
        for f in planted:           # positions at the exposures -> at the epochs (straight tracks)
            f["track"] = np.stack([np.interp(st.times, mjd, f["track"][:, j]) for j in (0, 1)], -1)
        st.fakes = planted
    st.info["cleaning"] = clean        # which cleaning made this run: to find and redo runs with another one later
    if bkg_mesh:
        st.info["bkg_mesh"] = bkg_mesh
        st.info["bkg_block_scatter"] = dict(before=float(np.nanmedian(before)), after=float(np.nanmedian(after)))
    log(f"{label}: single-epoch depth after noise correction: median {np.median(st.maglim):.2f} mag (5 sigma)")
    return st


def reference_grid(img_path):
    """(WCS header, shape) of one CCD image: the grid a sequence is aligned to."""
    with fits.open(img_path) as h:
        ext = next(x for x in h[1:] if x.data is not None)
        return WCS(ext.header).to_header(relax=True), ext.data.shape


def load_sequence(exposures, paths, ccdnum, log=print, max_epochs=40, n_jobs=8, static_frac=0.5, bkg_mesh=BKG_MESH,
                  ref=None, mask_grow=0, drop_noisy=0.0, cloud_check=False, keep_movers=False, fakes=None):
    """Align, difference against the night's median, group consecutive exposures, mask -> Stack.
    ref: (wcs header, shape) of the grid to align to (multi-night searches: one grid for every night); default
    the night's middle exposure."""
    t0 = time.time()
    ok = [(e, p) for e, p in zip(exposures, paths) if p is not None]
    wrong = [e["name"] for e, p in ok if _file_ccdnum(p[0]) != ccdnum]
    if wrong:      # fetch() checks this; a stale cache file must not sink the whole night
        log(f"DECam: dropping {len(wrong)} exposure(s) without CCD {ccdnum}: {', '.join(wrong[:5])}")
        ok = [(e, p) for e, p in ok if e["name"] not in set(wrong)]
    if ref is None:
        ref = reference_grid(ok[len(ok) // 2][1][0])
    ref_hdr, shape = ref
    res = Parallel(n_jobs=n_jobs)(delayed(_load_one)(p[0], p[1], ccdnum, ref_hdr, shape, quality=cloud_check)
                                  for _, p in ok)
    quality = None
    if cloud_check:
        res, quality = [r for r, _ in res], [q for _, q in res]
    no_zp = [not np.isfinite(r[4]) for r in res]
    # CP photometric calibration failed for some exposures (no MAGZERO): scale them on the stars
    n_listed = len(exposures)
    n_nozp = sum(no_zp)
    res, bad_zp = scale_missing_zp(res, [e["name"] for e, _ in ok], log=log)
    if res and len(bad_zp) == len(res):
        raise NoCalibration(f"none of the {len(res)} images has a brightness calibration (MAGZERO)")
    if quality:       # rescued exposures were measured in counts: same flux scale as the others
        quality = [clouds.scaled(q, 10 ** (-0.4 * (r[4] - ZP_COMMON))) if m and np.isfinite(r[4]) else q
                   for q, r, m in zip(quality, res, no_zp)]
        quality = [q for k, q in enumerate(quality) if k not in set(bad_zp)]
    if bad_zp:
        ok = [x for k, x in enumerate(ok) if k not in set(bad_zp)]
        res = [r for k, r in enumerate(res) if k not in set(bad_zp)]
    st = stack_from_res([e["name"] for e, _ in ok], res, ref_hdr, shape, log, max_epochs=max_epochs,
                        static_frac=static_frac, bkg_mesh=bkg_mesh, mask_grow=mask_grow, drop_noisy=drop_noisy, quality=quality,
                        keep_movers=keep_movers, fakes=fakes, label="DECam", unit=f"CCD {ccdnum}",
                        pixscale=PIXSCALE, location=CTIO, mpc_code=MPC_CODE, instrument="DECam", t0=t0,
                        info=dict(exposures_listed=n_listed, exposures_rescued=n_nozp - len(bad_zp)))
    if not np.isfinite(st.maglim).any():
        raise EmptyImages(f"the {len(res)} images left of CCD {ccdnum} are empty (no pixels to measure)")
    return st
