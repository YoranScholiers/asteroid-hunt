"""What went wrong with a failed job, what happens next, and what the user can do (user, 2026-12-27: nothing may start
Claude by itself, and everything has to work without it).

diagnose() reads the last lines of the job's log and compares them with CAUSES: the failures that really happened here,
plus a full disk and a graphics driver that needs a restart. autopilot.handle_failure acts on the answer:
  retry   hours to wait before each new try; a try also waits until the reason is gone (hunt/autopilot._ready)
  push    "now": phone message at once, the user has to do something; "after": only when the tries are used up;
          "": never, one line in the daily summary
Anything else is "unknown": one phone message with the line of the log that says most. The same failure is pushed at
most once a day. The texts here go to the phone: no run names, positions or paths in them.
To teach it a new cause: add an entry with words from a real log and a case in tests/test_failures.py.
"""
import re
from dataclasses import dataclass

LAST_LINES = 8          # the reason is at the end; earlier lines may tell of trouble that was solved on the way


@dataclass(frozen=True)
class Cause:
    code: str
    title: str
    say: str
    words: str = ""                 # regular expression
    todo: str = ""
    retry: tuple = ()
    push: str = ""
    rcs: tuple = ()


CAUSES = (
    Cause("disk", "the disk is full", "There is no room left on the disk.",
          r"No space left on device|Errno 28\b|Disk quota exceeded",
          "Please free some space on the data drive. After that the job is tried again by itself.", (0.1, 1, 6), "now"),
    Cause("gpu_driver", "the graphics card can't be used", "The programs can't reach the graphics card.",
          r"No CUDA GPUs are available|no CUDA-capable device|Driver/library version mismatch|"
          r"CUDA driver version is insufficient|CUDA unknown error",
          "This often happens after a system update. Please restart the computer.", (1, 6), "now"),
    Cause("gpu_memory", "the graphics card ran out of memory", "The graphics card did not have enough free memory.",
          r"CUDA out of memory|OutOfMemoryError|Unable to allocate GPU memory|GPU search kernel launch failed",
          "Close other programs that use the graphics card (a game, video) and try the job again. If it still fails, this "
          "search is too big for the card.", (0.5,), "after"),
    Cause("memory", "the computer ran out of memory", "The computer did not have enough free memory.",
          r"\bMemoryError\b|Cannot allocate memory|^Killed$",
          "Close programs you don't need and try the job again.", (1,), "after", rcs=(-9, 137)),
    Cause("archive", "the image archive did not answer", "The image archive did not answer, so downloads rest for a day.",
          r"(?:archive|NOIRLab|IRSA|CADC) (?:looks )?unavailable|ArchiveDown", retry=(1, 24, 48), rcs=(3,)),
    Cause("no_calibration", "the images have no brightness calibration",
          "The archive has no brightness calibration for these images, so they can't be searched. Trying again won't help.",
          r"without MAGZERO and only [0-4] calibrated|has a brightness calibration"),
    Cause("empty_images", "the images are empty",
          "Almost all pixels of these images are marked unusable, so there is nothing to search. Trying again won't help.",
          r"EmptyImages|images left of CCD \d+ are empty"),
    Cause("not_saved", "images are not saved on this computer",
          "The job may only use saved images, and some are not saved. A later job fetches them.",
          r"files are not cached|images? (?:list of \S+ is )?not cached|list of \S+ is not cached"),
    Cause("lookup", "JPL or the MPC did not answer",
          "The service that knows the known asteroids did not answer.",
          r"JPL or the MPC did not answer|JPL sb_ident failed|identity check of the chosen candidates did not complete",
          retry=(6, 24, 24)),
    Cause("network", "no connection to a website", "A website or the internet connection did not answer.",
          r"Name or service not known|Temporary failure in name resolution|NameResolutionError|Network is unreachable|"
          r"No route to host|ConnectionError|ConnectTimeout|ReadTimeout|Max retries exceeded|Read timed out",
          retry=(1, 6, 24)),
    Cause("no_measurements", "nothing measured on that night",
          "There are no measurements of this object on the chosen night, so there is nothing to draw.",
          r"no recovered rows with positions"),
    Cause("command", "the command was not right", "The job was started with a wrong or missing setting.",
          r"error: (?:argument|the following arguments|unrecognized arguments)|invalid choice"),
    Cause("stopped", "the job was stopped", "The job was stopped before it was finished.",
          r"KeyboardInterrupt", rcs=(-15, 143)),
    Cause("part_of_night", "part of a night was not searched", "Some detectors of this night could not be searched.",
          r"^night done: [1-9]\d* of \d+ searches; failed", "The other detectors are done and kept.", (1,)),
)
UNKNOWN = Cause("unknown", "a job failed, reason unknown", "This failure is new to me.", push="now",
                todo="You can try the job again, or press Ask Claude to have it looked into.")

_ERROR = re.compile(r"^\s*(?:[\w.]*(?:Error|Exception|Exit|Interrupt)\b|!!|.*\b(?:error|failed|refused)\b)", re.I)


def diagnose(rc, tail):
    """The Cause for an exit code and the last lines of a log (UNKNOWN if none fits)."""
    last = [ln.rstrip() for ln in tail if ln.strip()][-LAST_LINES:]
    for c in CAUSES:                       # what the log says beats the exit code
        if any(re.search(c.words, ln) for ln in last):
            return c
    return next((c for c in CAUSES if rc in c.rcs), UNKNOWN)


def key_line(tail, limit=160):
    """The line that says most about a failure, for the dashboard: the last one that looks like an error."""
    lines = [ln.strip() for ln in tail if ln.strip() and not ln.startswith("$ ")]
    best = next((ln for ln in reversed(lines) if _ERROR.match(ln)), lines[-1] if lines else "")
    return best[:limit]


def public_key_line(tail):
    """key_line for the phone. names.public_text takes out names, positions and paths; numbers with decimals and web
    addresses go too, because a log line can hold half a position. '' when nothing safe is left."""
    from . import names
    s = re.sub(r"\w+://\S+", "(a web address)", key_line(tail, 1000))
    s = re.sub(r"[+-]?\d+\.\d+", "…", names.public_text(s))[:160]
    s = names.public_text(s)
    return s if names.is_public(s) and re.search(r"[A-Za-z]{3}", s) else ""


def signature(cause, cmd, tail):
    """The same failure again? Known causes by their name, unknown ones by command and line without runs and numbers."""
    return cause.code if cause is not UNKNOWN else f"{cmd}: " + re.sub(
        r"[0-9]+", "0", re.sub(r"\b(?:decam|ztf)_\S+", "RUN", key_line(tail)))


def retried_by(j):
    """Who tries this job again by itself ('' = nobody, so autopilot.handle_failure does)."""
    label = j.get("label") or ""
    if j.get("cmd") == "followup-next":
        return "the follow-up list"
    if j.get("cmd") == "filter-check":
        return "the filter check"
    if "[idle]" in label:
        return "the list of tests"
    if label.startswith("[worker]"):
        return "the work list"
    if "[autopilot]" in label and j.get("cmd") == "decam-batch":
        return "the autopilot"
    return ""
