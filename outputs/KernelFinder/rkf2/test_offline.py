"""Exercise each public command without invoking a shell."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import unittest
from unittest.mock import patch

from .__main__ import main


class OfflineTests(unittest.TestCase):
    def call(self, *args, data=""):
        out = StringIO()
        with patch("sys.argv", ["rkf2", *args]), patch("sys.stdin", StringIO(data)), redirect_stdout(out):
            main()
        record = json.loads(out.getvalue())
        self.assertFalse(record["device_access"])
        self.assertIs(record["synthetic"], "--stdin" not in args)
        return record["result"]

    def test_examples(self):
        self.assertEqual(self.call()["cost"], 4)
        self.assertEqual(self.call("plan")["plans"]["B"]["common_cost"], 44)
        self.assertEqual(self.call("design")["first"], [0])
        self.assertEqual(self.call("adapt")["updates"][-1]["state"]["labels"], [0, 0, 0])
        self.assertEqual(self.call("gate")["decision"]["action"], "probe")
        self.assertEqual(self.call("cover")["selected"], [0, 2])

    def test_input(self):
        result = self.call("design", "--stdin", data='{"rows":[[0,0],[0,1]]}')
        self.assertEqual(result["first"], [1])
        with redirect_stderr(StringIO()):
            for text in ["null", "[]", "{}", "{", '{"rows":[[0]],"unknown":4}']:
                with self.assertRaises(SystemExit) as ctx:
                    self.call("design", "--stdin", data=text)
                self.assertEqual(ctx.exception.code, 2)
