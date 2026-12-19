"""The search request of the list page (js/state.js apiParams, js/api.js toQuery), as tests/web_state.mjs checks it.

The list searches while the reader types, so the text goes out at every stage of typing: "plural OR" on the way
to "plural OR verb".  The search reads an operator at the end of the text as joining nothing, but it refuses OR
next to a filter and NOT before a filter other than class:, so a page that added a filter of its state to the
reader's text (a gamma of a local release as gamma:0.5) turned "plural OR" into a 400 about a filter the reader
never typed.  tests/web_state.mjs checks that the text goes out as it is and every gamma in the gamma parameter;
here it runs on the page, and on copies of the page with one such edit each, which it must refuse (the server's
side: tests/test_local_source.py).  Skipped where Node is missing or older than the page's scripts need
(tests.conftest.NODE_MINIMUM).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from .conftest import node_problem

WEB = Path(__file__).resolve().parents[1] / "src" / "nc_interface" / "web"
SCRIPT = Path(__file__).with_name("web_state.mjs")
NODE = shutil.which("node")
NODE_PROBLEM = node_problem(NODE)

needs_node = pytest.mark.skipif(
    NODE_PROBLEM is not None, reason=f"{NODE_PROBLEM} (it runs the page's own scripts)"
)


def run_checks(web: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [NODE or "node", "--no-warnings", str(SCRIPT), str(web)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@needs_node
def test_the_list_page_sends_the_readers_text_as_it_is_and_every_gamma_apart() -> None:
    done = run_checks(WEB)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "search request check ok" in done.stdout


@needs_node
@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        # a fractional gamma added to the text: "plural OR" goes out as "plural OR gamma:0.5", a 400
        (
            "  if (q) p.q = q;",
            "  const inline = s.gammas.filter((g) => !Number.isInteger(g)).join(',');\n"
            "  if (q || inline) p.q = [q, inline && `gamma:${inline}`].filter(Boolean).join(' ');",
            'apiParams q="plural OR" gammas=[0.5]: the text',
        ),
        # a fractional gamma left out of the request: the list shows every gamma's communities
        (
            "  if (s.gammas.length) p.gamma = s.gammas;",
            "  if (s.gammas.some(Number.isInteger)) p.gamma = s.gammas.filter(Number.isInteger);",
            "gammas=[0.5]: every gamma in the gamma parameter",
        ),
    ],
    ids=["gamma-in-the-text", "fractional-gamma-dropped"],
)
def test_a_page_that_would_change_the_readers_search_is_refused(
    tmp_path: Path, old: str, new: str, problem: str
) -> None:
    web = tmp_path / "web"
    shutil.copytree(WEB, web)
    target = web / "js" / "state.js"
    text = target.read_text("utf-8")
    assert text.count(old) == 1, f"js/state.js no longer has {old!r}: update this test with the page"
    target.write_text(text.replace(old, new), "utf-8")
    done = run_checks(web)
    assert done.returncode == 1, done.stdout + done.stderr
    assert problem in done.stdout, done.stdout
