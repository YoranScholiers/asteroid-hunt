"""Leads the user marked by hand (user, 2026-12-16): the dashboard's "junk" button (label 'artefact' in the run's
notes.json, written by dashboard.save_note).

A junk mark HIDES a lead, it never deletes anything: the candidate, its pictures and all its numbers stay in the run,
so later filter versions can be checked against these marks (does the new filter flag them by itself?). Effects:
  - the public site leaves it out (export.py);
  - the follow-up queue does not look for it (followup._leads, fuqueue._do);
  - linking across nights still uses it: a junk-marked lead that links up with another night may be a mistake,
    so that link is flagged to the user (autopilot notifications, dashboard "Needs you").
"""
import json
from pathlib import Path
from .names import parse_member

RUNS = Path("/data/runs")
JUNK = "artefact"          # the notes.json label the "junk" button writes


def notes(run, runs_dir=None):
    """{id(str): {label, text, time}} of a run, {} when there are none."""
    f = Path(runs_dir or RUNS) / str(run) / "notes.json"
    try:
        return json.loads(f.read_text()) if f.exists() else {}
    except (OSError, ValueError):
        return {}


def junk_ids(run, runs_dir=None):
    """Lead ids of a run that the user marked junk."""
    return {int(k) for k, v in notes(run, runs_dir).items() if isinstance(v, dict) and v.get("label") == JUNK
            and str(k).isdigit()}


def junk_members(members, runs_dir=None):
    """The 'run#id' members (or (run, id) pairs) of a link that the user marked junk."""
    out, cache = [], {}
    for m in members:
        run, cid = parse_member(m)
        if run not in cache:
            cache[run] = junk_ids(run, runs_dir)
        if int(cid) in cache[run]:
            out.append(f"{run}#{int(cid)}")
    return out
