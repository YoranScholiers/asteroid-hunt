"""scripts/update.sh with a pretend docker: when does it restart the dashboard?"""
import os
import shutil
import subprocess
import time
import unittest
from pathlib import Path

from helpers import TempCase

SCRIPT = Path(__file__).parent.parent / "scripts" / "update.sh"
DOCKER = """#!/bin/bash
case "$*" in *StartedAt*) cat "$STARTED";; *Created*) date -u +%FT%TZ;; ps*) ;; *) echo "docker $*";; esac
"""


@unittest.skipUnless(shutil.which("git") and shutil.which("bash") and SCRIPT.exists(), "needs git and bash")
class TestUpdate(TempCase):
    def git(self, *a, cwd=None, days_ago=0):
        when = f"{int(time.time() - days_ago * 86400)} +0000"
        subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@example.com", "-c", "commit.gpgsign=false", *a],
                       cwd=cwd or self.dev, check=True, capture_output=True,
                       env=dict(os.environ, GIT_COMMITTER_DATE=when, GIT_AUTHOR_DATE=when))

    def commit(self, text, days_ago, name="hunt/dashboard.py"):
        (self.dev / name).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-m", text, days_ago=days_ago)
        self.git("push", "origin", "HEAD")

    def started(self, hours_ago):
        (self.tmp / "started").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - hours_ago * 3600)))

    def update(self):
        """True if the dashboard was restarted (which then starts now)."""
        env = dict(os.environ, PATH=f"{self.tmp / 'bin'}:{os.environ['PATH']}", STARTED=str(self.tmp / "started"))
        r = subprocess.run(["bash", "scripts/update.sh", "--now"], cwd=self.pc, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        done = "restart dashboard" in r.stdout
        if done:
            self.started(0)
        return done

    def test_restarts_when_the_code_is_new_here(self):
        """2026-12-30: yesterday's commit, pulled today, was older than the dashboard's start: no restart."""
        self.dev, self.pc = self.tmp / "dev", self.tmp / "pc"
        self.git("init", "--bare", "origin.git", cwd=self.tmp)
        self.git("clone", "origin.git", "dev", cwd=self.tmp)
        for d in ("hunt", "config", "scripts"):
            (self.dev / d).mkdir()
        shutil.copy(SCRIPT, self.dev / "scripts")
        for f in ("Dockerfile", "requirements.txt", "config/c", "README.md",
                  *(f"hunt/{m}.py" for m in ("__init__", "ledger", "server", "worker", "bundle"))):
            (self.dev / f).write_text("")
        self.commit("v1", 3)
        self.git("clone", "origin.git", "pc", cwd=self.tmp)
        (self.pc / ".env").write_text("JUPYTER_TOKEN=x\n")
        (self.tmp / "bin").mkdir()
        (self.tmp / "bin" / "docker").write_text(DOCKER)
        (self.tmp / "bin" / "docker").chmod(0o755)
        self.commit("v2", 1)
        self.started(5)                                       # after that commit was made, before it was pulled
        self.assertTrue(self.update())
        self.assertFalse(self.update())
        self.commit("text", 1, "README.md")                   # nothing the dashboard runs
        self.assertFalse(self.update())
        self.commit("v3", 1)
        self.assertTrue(self.update())


if __name__ == "__main__":
    unittest.main()
