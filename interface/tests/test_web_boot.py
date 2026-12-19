"""The note of a page whose scripts did not run, as js/boot.js decides it (tests/web_boot.mjs).

index.html carries a note for a page without its scripts; app.js removes it first thing, styles.css keeps it
out of sight while the scripts load, and boot.js (a classic script, run before the first paint) shows it when
DOMContentLoaded came and the note is still there (the scripts failed), or when a module has not arrived after
a wait (they take long).  A wrong edit to any of the four files would leave a blank page without a word, or
greet every working page with "could not load its scripts", while the other tests pass: the page's scripts
parse and link either way (tests/web_modules.mjs).  tests/web_boot.mjs runs boot.js in a document of its own
and plays the load step by step; here it runs on the page, and on copies of the page with one such edit each,
which it must refuse.  Skipped where Node is missing or older than the page's scripts need
(tests.conftest.NODE_MINIMUM).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from .conftest import node_problem

WEB = Path(__file__).resolve().parents[1] / "src" / "nc_interface" / "web"
SCRIPT = Path(__file__).with_name("web_boot.mjs")
NODE = shutil.which("node")
NODE_PROBLEM = node_problem(NODE)

needs_node = pytest.mark.skipif(
    NODE_PROBLEM is not None, reason=f"{NODE_PROBLEM} (it runs the page's boot script)"
)


def run_boot(web: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [NODE or "node", "--no-warnings", str(SCRIPT), str(web)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@needs_node
def test_the_note_shows_when_the_scripts_failed_or_hang_and_never_when_they_ran() -> None:
    done = run_boot(WEB)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "boot note check ok" in done.stdout


@needs_node
@pytest.mark.parametrize(
    ("path", "old", "new", "problem"),
    [
        # the failed scripts are never named: a blank page in a frame that blocks the module scripts
        (
            "js/boot.js",
            "root.className += ' boot-failed';",
            "; // no note",
            "does not show the note at DOMContentLoaded",
        ),
        # the wait is dropped: every page on a slow connection says at once that it takes long
        ("js/boot.js", "}, 8000);", "}, 0);", "the slow note should wait 5 to 15 s"),
        # the slow note ignores whether the document has loaded
        ("js/boot.js", "if (!loaded && document", "if (document", "also says that they take long"),
        # app.js keeps the note: every working page would say that its scripts failed
        (
            "app.js",
            "document.getElementById('boot-fallback')?.remove();",
            "// document.getElementById('boot-fallback')?.remove();",
            "app.js does not remove the note",
        ),
        # a module script instead of a classic one runs after the first paint and the module that failed
        (
            "index.html",
            '<script src="static/js/boot.js"></script>',
            '<script type="module" src="static/js/boot.js"></script>',
            "as a classic, blocking script",
        ),
        # styles.css forgets to show the note of slow scripts
        (
            "styles.css",
            ".js.boot-failed .boot-fallback,\n.js.boot-slow .boot-fallback {",
            ".js.boot-failed .boot-fallback {",
            "does not show the note of slow scripts",
        ),
    ],
    ids=["no-failed-note", "no-wait", "slow-after-load", "note-kept", "boot-as-module", "slow-note-hidden"],
)
def test_a_page_that_would_show_the_wrong_note_is_refused(
    tmp_path: Path, path: str, old: str, new: str, problem: str
) -> None:
    web = tmp_path / "web"
    shutil.copytree(WEB, web)
    target = web / path
    text = target.read_text("utf-8")
    assert text.count(old) == 1, f"{path} no longer has {old!r}: update this test with the page"
    target.write_text(text.replace(old, new), "utf-8")
    done = run_boot(web)
    assert done.returncode == 1, done.stdout + done.stderr
    assert problem in done.stdout, done.stdout
