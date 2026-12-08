"""config.log_error: caught errors leave one line each on stderr."""
import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402


class LogError(unittest.TestCase):
    def setUp(self):
        config._LOGGED.clear()

    def test_each_distinct_error_is_printed_once(self):
        buf = io.StringIO()
        with redirect_stderr(buf):
            for _ in range(3):
                config.log_error("camera", OSError("gone"))
            config.log_error("camera", OSError("busy"))
        self.assertEqual(buf.getvalue().splitlines(), ["[camera] OSError: gone", "[camera] OSError: busy"])

    def test_crashes_carry_their_traceback(self):
        buf = io.StringIO()
        try:
            raise ValueError("boom")
        except ValueError as exc:
            with redirect_stderr(buf):
                config.log_error("Learn mode", exc, trace=True)
        out = buf.getvalue()
        self.assertTrue(out.startswith("[Learn mode] ValueError: boom"))
        self.assertIn("Traceback", out)
        self.assertIn("test_crashes_carry_their_traceback", out)


if __name__ == "__main__":
    unittest.main()
