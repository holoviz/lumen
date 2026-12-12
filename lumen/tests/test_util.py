import subprocess
import sys


def test_lumen_util_does_not_eagerly_import_holoviews_or_hvplot():
    code = """
import sys
import lumen.util

assert "holoviews" not in sys.modules
assert "hvplot" not in sys.modules
assert "colorcet" not in sys.modules

from lumen.util import Dimensioned, hvplot_extension
assert Dimensioned.__name__ == "Dimensioned"
assert hvplot_extension is not None
"""
    subprocess.run([sys.executable, "-c", code], check=True)
