"""Remembered tables and shared answers (dashboard speed, 2026-12-23)."""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from astropy.table import Table

from hunt import dashboard as D
from hunt import tablecache as T


class TableCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.f = Path(tmp.name) / "t.ecsv"
        self.write([1, 2])

    def write(self, ids):
        new = self.f.with_suffix(".new.ecsv")
        Table(dict(id=ids)).write(new, overwrite=True)
        os.replace(new, self.f)

    def test_parsed_once_until_the_file_changes(self):
        with mock.patch.object(T, "_read", wraps=T._read) as read:
            T.table(self.f), T.table(self.f)
            self.assertEqual(read.call_count, 1)
            self.write([3, 4])                    # same size, same number of rows
            self.assertEqual(list(T.table(self.f)["id"]), [3, 4])
            self.assertEqual(read.call_count, 2)

    def test_missing_file_is_an_error_also_when_it_was_remembered(self):
        T.table(self.f)
        self.f.unlink()
        with self.assertRaises(FileNotFoundError):
            T.table(self.f)

    def test_failed_read_is_not_remembered(self):
        with mock.patch.object(T, "_read", side_effect=ValueError):
            with self.assertRaises(ValueError):
                T.table(self.f)
        self.assertEqual(len(T.table(self.f)), 2)

    def test_callers_can_change_their_rows(self):
        rows, _ = D.read_table(self.f)
        rows[0]["png"] = True
        rows.pop()
        self.assertEqual(D.read_table(self.f)[0], [{"id": 1}, {"id": 2}])

    def test_oldest_goes_first(self):
        with mock.patch.object(T, "MAX_TABLES", 1), mock.patch.object(T, "_store", type(T._store)()):
            T.cached(self.f, "a", lambda p: 1)
            T.cached(self.f, "b", lambda p: 2)
            self.assertEqual([k[1] for k in T._store], ["b"])


class SharedAnswer(unittest.TestCase):
    def test_requests_together_share_one_answer(self):
        calls = []

        def make():
            calls.append(1)
            time.sleep(0.2)
            return len(calls)
        s, got = D.Shared(make, 5), []
        ts = [threading.Thread(target=lambda: got.append(s.get())) for _ in range(4)]
        [t.start() for t in ts], [t.join() for t in ts]
        self.assertEqual(got, [1, 1, 1, 1])

    def test_new_answer_after_a_click_or_when_old(self):
        n = iter(range(10))
        s = D.Shared(lambda: next(n), 5)
        self.assertEqual((s.get(), s.get()), (0, 0))
        s.reset()
        self.assertEqual(s.get(), 1)
        s.max_age = 0
        self.assertEqual(s.get(), 2)

    def test_click_during_the_work_makes_the_answer_old(self):
        def make():
            made.append(1)
            if len(made) == 1:
                s.reset()
            return len(made)
        made, s = [], None
        s = D.Shared(make, 5)
        self.assertEqual((s.get(), s.get()), (1, 2))

    def test_error_is_not_kept(self):
        s = D.Shared(mock.Mock(side_effect=[ValueError, 7]), 5)
        with self.assertRaises(ValueError):
            s.get()
        self.assertEqual(s.get(), 7)


if __name__ == "__main__":
    unittest.main()
