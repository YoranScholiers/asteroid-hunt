import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

TOK1, TOK2 = "a" * 40, "b" * 40


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hunt.ledger import Ledger
        from hunt.server import make_handler
        cls.L = Ledger(Path(tempfile.mkdtemp()) / "l.sqlite")
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.L, {TOK1: "pc1", TOK2: "pc2"}))
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def call(self, path, body=None, token=TOK1):
        r = urllib.request.Request(self.url + path, data=json.dumps(body or {}).encode(),
                                   headers={"X-Token": token, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=10) as f:
                return f.status, json.loads(f.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_flow_and_auth(self):
        self.assertEqual(self.call("/api/summary", token="wrong")[0], 401)
        self.L.add("u1", "revet", ["run1"])
        code, out = self.call("/api/claim")
        self.assertEqual((code, out["unit"]["key"]), (200, "u1"))
        self.assertEqual(self.call("/api/finish", {"key": "u1", "ok": True}, token=TOK2)[0], 403)   # not pc2's
        self.assertEqual(self.call("/api/finish", {"key": "u1", "ok": True, "result": {"n": 1}}), (200, {"status": "done"}))
        self.assertEqual(self.call("/api/finish", {"ok": True})[0], 400)
        code, out = self.call("/api/permit", {"archive": "cadc"})
        self.assertIn("permit", out)
        self.assertIn("wait", self.call("/api/permit", {"archive": "cadc"}, token=TOK2)[1])
        self.assertEqual(self.call("/api/release", {"permit": out["permit"]})[0], 200)
        self.assertEqual(self.call("/api/heartbeat", {"status": {"gpu": "idle"}, "renew": ["u1"]}),
                         (200, {"units": [], "permits": []}))                 # u1 is finished: not held any more
        self.assertEqual(self.call("/api/history", {"key": "u1"})[0], 403)      # admins only
        self.assertEqual(self.call("/api/nothing")[0], 404)
        s = self.call("/api/summary")[1]
        self.assertEqual(s["units"].get("done"), 1)


if __name__ == "__main__":
    unittest.main()
