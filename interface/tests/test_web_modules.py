"""The web page's scripts load as the pages load them (tests/web_modules.mjs, run by Node).

The page has no build step: a file a page names that is not there, a classic script (js/boot.js) that does
not parse as one, a module that does not parse, an import of a file that is not there or of a name its
module does not export each leave the page without its scripts.  Skipped where Node is missing or older than
the page's scripts need (tests.conftest.NODE_MINIMUM).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from .conftest import node_problem

WEB = Path(__file__).resolve().parents[1] / "src" / "nc_interface" / "web"
SCRIPT = Path(__file__).with_name("web_modules.mjs")
NODE = shutil.which("node")
NODE_PROBLEM = node_problem(NODE)

pytestmark = pytest.mark.skipif(
    NODE_PROBLEM is not None, reason=f"{NODE_PROBLEM} (it links the page's modules)"
)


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


def copy_of_web(tmp_path: Path) -> Path:
    web = tmp_path / "web"
    shutil.copytree(WEB, web)
    return web


def test_a_classic_script_is_checked_as_the_page_loads_it(tmp_path):
    # index.html loads js/boot.js without type="module": module syntax breaks it in the browser, and what
    # only a classic script may hold is no fault.  Before, both checks parsed it as a module.
    web = copy_of_web(tmp_path)
    boot = web / "js" / "boot.js"
    original = boot.read_text("utf-8")
    boot.write_text(original + "\nexport {};\n", "utf-8")
    run = link(web)
    assert run.returncode == 1 and "js/boot.js (a classic script of the page): SyntaxError" in run.stdout, (
        run.stdout + run.stderr
    )
    boot.write_text(original + "\nvar legacy = 010;\n", "utf-8")  # valid in a classic script only
    run = link(web)
    assert run.returncode == 0 and "1 classic script" in run.stdout, run.stdout + run.stderr


@pytest.mark.parametrize(
    ("page", "tag", "said"),
    [
        ("index.html", '<script src="static/js/gone.js"></script>', '<script src="static/js/gone.js">'),
        (
            "docs.html",
            '<script type="module" src="static/js/gone.js"></script>',
            '<script src="static/js/gone.js">',
        ),
        # a page loads only its own files (and its Content-Security-Policy allows no other site)
        (
            "index.html",
            '<script type="module" src="https://cdn.example/x.js"></script>',
            "https://cdn.example/x.js",
        ),
        (
            "docs.html",
            '<link rel="stylesheet" href="static/gone.css">',
            '<link rel="stylesheet" href="static/gone.css">',
        ),
    ],
)
def test_every_file_a_page_names_is_there(tmp_path, page, tag, said):
    web = copy_of_web(tmp_path)
    html = (web / page).read_text("utf-8")
    assert "</head>" in html
    (web / page).write_text(html.replace("</head>", f"  {tag}\n</head>", 1), "utf-8")
    run = link(web)
    assert run.returncode == 1 and f"{page}: " in run.stdout and said in run.stdout, run.stdout + run.stderr
    assert "which is no file of the page" in run.stdout
