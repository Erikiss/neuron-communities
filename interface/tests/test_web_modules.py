"""The web page's ES modules link as a browser links them (tests/web_modules.mjs, run by Node).

The page has no build step: a module that does not parse, an import of a file that is not there or of a
name its module does not export each leave the page without its scripts.  Skipped where Node is missing.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "src" / "nc_interface" / "web"
SCRIPT = Path(__file__).with_name("web_modules.mjs")
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node (it links the page's modules)")


def link(web: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [NODE or "node", "--experimental-vm-modules", "--no-warnings", str(SCRIPT), str(web)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_pages_modules_link():
    run = link(WEB)
    assert run.returncode == 0 and "module link check ok" in run.stdout, run.stdout + run.stderr


@pytest.mark.parametrize(
    ("module", "old", "new", "expected"),
    [
        # a renamed export: `node --check` (the syntax check) passes it, the browser does not
        ("js/dom.js", "export function tokenEl(", "export function tokenElement(", "export named 'tokenEl'"),
        ("js/neuron.js", "from './search.js'", "from './searching.js'", "which is no file of the page"),
        (
            "js/charts.js",
            "import { t } from './i18n.js';",
            "import { t } from './i18n.js'; let let;",
            "SyntaxError",
        ),
    ],
)
def test_a_module_the_browser_cannot_link_fails_the_check(tmp_path, module, old, new, expected):
    web = tmp_path / "web"
    shutil.copytree(WEB, web)
    text = (web / module).read_text("utf-8")
    assert old in text, (module, old)
    (web / module).write_text(text.replace(old, new, 1), "utf-8")
    run = link(web)
    assert run.returncode == 1 and expected in run.stdout, run.stdout + run.stderr
    assert "module link check FAILED" in run.stdout
