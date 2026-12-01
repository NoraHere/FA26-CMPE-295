"""Import this first in every test that touches qjudge.core.common.

qjudge.core.common reads QJUDGE_ROOT at import time and creates directories under it, so a test
that forgot to redirect it would create ~/qjudge on the machine running the tests.  This module
points QJUDGE_ROOT at a throw-away directory unless the caller already set one.
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

if not os.environ.get("QJUDGE_ROOT"):
    _tmp = tempfile.mkdtemp(prefix="qjudge-test-root-")
    os.environ["QJUDGE_ROOT"] = _tmp
    atexit.register(shutil.rmtree, _tmp, ignore_errors=True)
os.environ.setdefault("PYTHONHASHSEED", "0")


def assert_not_real_home():
    """Fail loudly if QJUDGE_ROOT is the real default location."""
    root = Path(os.environ["QJUDGE_ROOT"]).resolve()
    if root == (Path.home() / "qjudge").resolve():
        raise RuntimeError("tests must not run against the real ~/qjudge; set QJUDGE_ROOT to a scratch dir")


assert_not_real_home()
