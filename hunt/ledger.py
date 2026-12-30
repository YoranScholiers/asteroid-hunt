"""Work ledger for the server/worker split (user, 2026-12-15): which work exists, who does it, what came back.

The server (later on the NAS) owns this SQLite file. Workers (the PCs) never touch it directly: they ask the
server over HTTP, outward connections only. Pure standard library, so the server needs no scientific packages.

  units      one piece of work: kind (a fixed set, see KINDS), arguments, status
             queued -> claimed (by one worker, until claim_expires) -> done / failed.
             A claim that expires (the worker crashed or lost power) goes back to queued; after MAX_ATTEMPTS
             failed or expired tries the unit is 'failed' and waits for a person.
  permits    the download budget, shared by ALL workers: per archive at most `max_active` downloads at a time
             and at least `gap_s` between the start of two. A worker asks before downloading and returns the permit
             when done (or it expires). So adding PCs never adds load on an archive.
             A worker that slept past its hold learns from its next heartbeat that the unit or permit is gone.
  outages    an archive that stopped answering is left alone for a day by ALL workers: no permits, no download units
             (a unit that ended with exit code 3 = archive down goes back on the list and loses no attempt).
  history    one line per thing that happened to a unit (claimed, resumed, expired, lost, done, ...): who and when.
  workers    last heartbeat + a small status dict per worker (shown on the status page).
"""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

MAX_ATTEMPTS = 2
OTHER_WORKER_S = 6 * 3600          # a unit that failed on a worker goes to another one first (e.g. too little GPU
                                   # memory on a laptop); the same worker may take it again after this long
CLAIM_S = 3 * 3600                 # a claim lasts this long unless the worker renews it (heartbeat)
PERMIT_S = 1800                    # a download permit expires after this (a crashed worker frees it)
# what a unit may be: the worker maps each kind to a fixed command line builder, nothing else runs
KINDS = {"decam-run", "decam-night", "decam-multinight", "followup-next", "mpc-check", "revet", "link", "photcal",
         "colour-image", "cfht-run"}
# archive -> (max downloads at a time over all workers, seconds between two starts)
# kind -> archive it downloads images from. '--offline' turns a DECam run into a local one.
DOWNLOAD_ARCHIVE = {"decam-run": "noirlab", "decam-night": "noirlab", "followup-next": "noirlab",
                    "colour-image": "noirlab", "cfht-run": "cadc"}
OUTAGE_RC = 3                      # exit code of a job that stopped because its archive is down
OUTAGE_S = 24 * 3600
ARCHIVES = {"noirlab": (1, 60), "cadc": (1, 60), "irsa": (1, 60)}

SCHEMA = """
create table if not exists units (
  key text primary key, kind text not null, args text not null, label text default '',
  priority integer default 0, status text not null default 'queued', worker text, claimed_at real,
  claim_expires real, attempts integer default 0, added real, ended real, result text, error text,
  failed_by text);
create table if not exists permits (
  id text primary key, archive text not null, worker text, granted real, expires real, returned real);
create table if not exists workers (name text primary key, seen real, status text);
create table if not exists results (
  id text primary key, key text not null, worker text not null, run text not null, size integer, added real);
create table if not exists outages (archive text primary key, until real not null, worker text);
create table if not exists history (
  n integer primary key, key text not null, worker text, event text not null, at real not null);
create index if not exists history_key on history(key, n);
create index if not exists units_status on units(status, priority, added);
"""


class Ledger:
    def __init__(self, path, now=time.time, archives=None):
        self.path, self.now = str(path), now
        self.archives = dict(ARCHIVES, **(archives or {}))
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.executescript(SCHEMA)          # (executescript commits by itself: outside _db's transaction)
            if "failed_by" not in {r[1] for r in db.execute("pragma table_info(units)")}:   # older ledgers
                db.execute("alter table units add column failed_by text")
            db.execute("update units set ended=? where status='failed' and ended is null", (now(),))   # (before
            db.commit()                                 # 2026-12-30 an expired unit got no end time: never reported)
            db.execute("pragma journal_mode=wal")
        finally:
            db.close()

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("begin immediate")          # one writer at a time: claims can't be handed out twice
            yield db
            db.execute("commit")
        except BaseException:
            db.execute("rollback")
            raise
        finally:
            db.close()

    # ---------------------------------------------------------------- units
    def add(self, key, kind, args, label="", priority=0):
        """Add a unit (ignored if the key exists). Returns True if it was new."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        if not isinstance(args, list) or not all(isinstance(a, str) and len(a) < 300 for a in args):
            raise ValueError("args must be a list of short strings")
        with self._db() as db:
            cur = db.execute("insert or ignore into units(key, kind, args, label, priority, added) values (?,?,?,?,?,?)",
                             (key, kind, json.dumps(args), label[:200], int(priority), self.now()))
            return cur.rowcount == 1

    def _note(self, db, key, worker, event):
        db.execute("insert into history(key, worker, event, at) values (?,?,?,?)", (key, worker, event, self.now()))

    def history(self, key):
        """What happened to a unit, oldest first: [{worker, event, at}]."""
        with self._db() as db:
            return [dict(r) for r in db.execute("select worker, event, at from history where key=? order by n", (key,))]

    def _expire(self, db):
        now = self.now()
        for r in db.execute("select key, worker, attempts from units where status='claimed' and claim_expires < ?",
                            (now,)).fetchall():
            st = "queued" if r["attempts"] < MAX_ATTEMPTS else "failed"
            db.execute("update units set status=?, worker=null, error=coalesce(error, 'claim expired'), "
                       "ended=case when ?='failed' then ? else ended end where key=?", (st, st, now, r["key"]))
            self._note(db, r["key"], r["worker"], "expired")
        db.execute("update permits set returned=? where returned is null and expires < ?", (now, now))

    def claim(self, worker, kinds=None):
        """The next unit for this worker (highest priority, then oldest), or None."""
        with self._db() as db:
            self._expire(db)
            # a worker runs one unit at a time: one that asks while it still holds a claim lost track of it (it
            # restarted, or its dashboard refused the job before it could report): give it that unit back
            own = db.execute("select * from units where status='claimed' and worker=? order by claimed_at limit 1",
                             (worker,)).fetchone()
            if own is not None and (not kinds or own["kind"] in kinds):
                db.execute("update units set claim_expires=? where key=?", (self.now() + CLAIM_S, own["key"]))
                self._note(db, own["key"], worker, "resumed")
                return dict(key=own["key"], kind=own["kind"], args=json.loads(own["args"]), label=own["label"])
            q = "select * from units where status='queued' and not (failed_by is not null and failed_by=? and ended>?)"
            p = [worker, self.now() - OTHER_WORKER_S]
            for r in db.execute("select archive from outages where until>?", (self.now(),)).fetchall():
                down = [k for k, a in DOWNLOAD_ARCHIVE.items() if a == r["archive"]]
                q += f""" and (kind not in ({','.join('?' * len(down))}) or args like '%"--offline"%')"""
                p += down
            if kinds:
                q += f" and kind in ({','.join('?' * len(kinds))})"
                p += list(kinds)
            r = db.execute(q + " order by priority desc, added limit 1", p).fetchone()
            if r is None:
                return None
            now = self.now()
            db.execute("update units set status='claimed', worker=?, claimed_at=?, claim_expires=?, "
                       "attempts=attempts+1 where key=?", (worker, now, now + CLAIM_S, r["key"]))
            self._note(db, r["key"], worker, "claimed")
            return dict(key=r["key"], kind=r["kind"], args=json.loads(r["args"]), label=r["label"])

    def finish(self, worker, key, ok, result=None, error=None):
        """A worker reports a unit. Only the worker holding the claim may finish it."""
        with self._db() as db:
            r = db.execute("select kind, args, status, worker, attempts from units where key=?", (key,)).fetchone()
            if r is None or r["status"] != "claimed" or r["worker"] != worker:
                raise PermissionError(f"{key} is not claimed by {worker}")
            if not ok and isinstance(result, dict) and result.get("ccds"):
                self._narrow(db, key, r["kind"], json.loads(r["args"]), str(result["ccds"]))
            archive = DOWNLOAD_ARCHIVE.get(r["kind"]) if "--offline" not in json.loads(r["args"]) else None
            if not ok and archive and isinstance(result, dict) and result.get("rc") == OUTAGE_RC:
                self._outage(db, worker, archive)           # not the unit's fault: try it again after the pause
                db.execute("update units set status='queued', worker=null, ended=?, attempts=max(0, attempts-1), "
                           "error='archive down' where key=?", (self.now(), key))
                self._note(db, key, worker, "archive down")
                return "queued"
            st = "done" if ok else ("queued" if r["attempts"] < MAX_ATTEMPTS else "failed")
            db.execute("update units set status=?, ended=?, result=?, error=?, worker=case when ?='queued' "
                       "then null else worker end, failed_by=case when ? then failed_by else ? end where key=?",
                       (st, self.now(), json.dumps(result) if result is not None else None,
                        (error or "")[:500] or None, st, bool(ok), worker, key))
            self._note(db, key, worker, "done" if ok else "failed")
            return st

    @staticmethod
    def _narrow(db, key, kind, args, ccds):
        """A night of which some detectors are done (and sent back): the next try is only for the detectors in `ccds`,
        so another machine doesn't download and search the finished ones again."""
        if kind != "decam-night" or "--ccds" not in args[:-1]:
            return
        i = args.index("--ccds") + 1
        left = [c for c in args[i].split(",") if c in ccds.split(",")]
        if left:
            args[i] = ",".join(left)
            db.execute("update units set args=? where key=?", (json.dumps(args), key))

    def retry(self, key):
        with self._db() as db:
            cur = db.execute("update units set status='queued', attempts=0, worker=null where key=? and status='failed'",
                             (key,))
            if cur.rowcount == 1:
                self._note(db, key, None, "retry")
            return cur.rowcount == 1

    # ---------------------------------------------------------------- download budget
    def permit(self, worker, archive):
        """Ask to download from an archive now. Returns (permit id, None) or (None, seconds to wait)."""
        if archive not in self.archives:
            raise ValueError(f"unknown archive {archive!r}")
        max_active, gap = self.archives[archive]
        with self._db() as db:
            self._expire(db)
            now = self.now()
            down = self._outage_until(db, archive)
            if down:
                return None, int(down - now) + 1
            active = db.execute("select count(*) from permits where archive=? and returned is null",
                                (archive,)).fetchone()[0]
            last = db.execute("select max(granted) from permits where archive=?", (archive,)).fetchone()[0] or 0
            if active >= max_active:
                return None, 60
            if now - last < gap:
                return None, int(gap - (now - last)) + 1
            pid = uuid.uuid4().hex
            db.execute("insert into permits(id, archive, worker, granted, expires) values (?,?,?,?,?)",
                       (pid, archive, worker, now, now + PERMIT_S))
            return pid, None

    def release(self, worker, pid):
        with self._db() as db:
            db.execute("update permits set returned=? where id=? and worker=? and returned is null",
                       (self.now(), pid, worker))

    # ---------------------------------------------------------------- archive outages
    def _outage_until(self, db, archive):
        r = db.execute("select until from outages where archive=? and until>?", (archive, self.now())).fetchone()
        return r["until"] if r else None

    def _outage(self, db, worker, archive):
        if not self._outage_until(db, archive):        # reported twice: the first report counts
            db.execute("insert or replace into outages(archive, until, worker) values (?,?,?)",
                       (archive, self.now() + OUTAGE_S, worker))

    def outage(self, worker, archive):
        """An archive stopped answering: nobody downloads from it for OUTAGE_S."""
        if archive not in self.archives:
            raise ValueError(f"unknown archive {archive!r}")
        with self._db() as db:
            self._outage(db, worker, archive)

    def clear_outage(self, archive):
        with self._db() as db:
            db.execute("delete from outages where archive=?", (archive,))

    def outage_until(self, archive):
        with self._db() as db:
            return self._outage_until(db, archive)

    # ---------------------------------------------------------------- workers
    def heartbeat(self, worker, status=None, renew=(), permits=()):
        """A worker is alive; renews the claims and download permits it still holds, and returns those as
        {units, permits}. What it listed but is not in the answer it has lost (the hold ran out while it slept, and
        the work or the download slot may be another worker's now): it must stop that work."""
        held = dict(units=[], permits=[])
        with self._db() as db:
            now = self.now()
            if status is not None:         # without: a single job renewing its permit (hunt/budget.py), not a worker
                db.execute("insert into workers(name, seen, status) values (?,?,?) on conflict(name) do update set "
                           "seen=excluded.seen, status=excluded.status", (worker, now, json.dumps(status)))
            for k in renew:
                cur = db.execute("update units set claim_expires=? where key=? and worker=? and status='claimed'",
                                 (now + CLAIM_S, k, worker))
                if cur.rowcount == 1:
                    held["units"].append(k)
                    continue
                last = db.execute("select event from history where key=? and worker=? order by n desc limit 1",
                                  (k, worker)).fetchone()
                if last is not None and last["event"] != "lost":       # once, however often it asks
                    self._note(db, k, worker, "lost")
            for pid in permits:
                cur = db.execute("update permits set expires=? where id=? and worker=? and returned is null",
                                 (now + PERMIT_S, pid, worker))
                if cur.rowcount == 1:
                    held["permits"].append(pid)
        return held

    # ---------------------------------------------------------------- results (bundles; files live beside the db)
    def may_upload(self, worker, key):
        """Only the worker that finished (or still holds) a unit may upload its results."""
        with self._db() as db:
            r = db.execute("select status, worker from units where key=?", (key,)).fetchone()
            return r is not None and r["worker"] == worker and r["status"] in ("claimed", "done")

    def add_result(self, worker, key, run, size):
        with self._db() as db:
            rid = uuid.uuid4().hex
            db.execute("insert into results(id, key, worker, run, size, added) values (?,?,?,?,?,?)",
                       (rid, key, worker, run, int(size), self.now()))
            return rid

    def results(self, since=0.0, limit=200):
        """Bundles added after `since`, oldest first, and units that ended 'failed' after `since`."""
        with self._db() as db:
            res = [dict(r) for r in db.execute("select id, key, worker, run, size, added from results where added>? "
                                               "order by added limit ?", (float(since), int(limit)))]
            failed = [dict(r) for r in db.execute("select key, error, ended from units where status='failed' and "
                                                  "ended>? order by ended limit ?", (float(since), int(limit)))]
        return res, failed

    def add_units(self, units):
        """Admin: add several units [{key, kind, args, label?, priority?}]. Returns how many were new."""
        n = 0
        for u in units[:500]:
            n += self.add(str(u["key"])[:200], str(u["kind"]), u["args"], str(u.get("label", "")),
                          int(u.get("priority", 0)))
        return n

    def summary(self):
        with self._db() as db:
            self._expire(db)
            counts = {r[0]: r[1] for r in db.execute("select status, count(*) from units group by status")}
            workers = [dict(name=r["name"], seen=r["seen"]) for r in db.execute("select name, seen from workers")]
            active = {r[0]: r[1] for r in db.execute(
                "select archive, count(*) from permits where returned is null group by archive")}
            outages = {r[0]: r[1] for r in db.execute("select archive, until from outages where until>?", (self.now(),))}
        return dict(units=counts, workers=workers, downloads_active=active, outages=outages)
