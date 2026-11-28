import os
import subprocess
import sys

from pathlib import Path

REPO = Path(__file__).parents[2]


def test_evals_import_while_another_tests_package_is_installed(tmp_path):
    # An editable install of param (or any project with a tests/__init__.py at
    # its root) puts a regular `tests` package on sys.path, which beats a
    # namespace package wherever it sits on the path.
    other = tmp_path / "tests"
    other.mkdir()
    (other / "__init__.py").write_text("")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", "import tests.evals, tests; print(tests.__file__)"],
        cwd=REPO, env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == REPO / "tests" / "__init__.py"
