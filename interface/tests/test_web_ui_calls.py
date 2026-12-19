"""The code of js/ui.js calls every decision that tests/web_ui.mjs checks (tests/web_ui_calls.mjs).

tests/web_ui.mjs checks the decisions about the page's messages in a frame as pure functions; they decide only if
the page calls them.  Its own count took any text ``name(`` for a call, so a decision that the code bypassed but
named in a comment (``// was keyedOpen(...)``) or in a message passed.  Here the calls are counted in the code
alone, on the page and on copies of it whose only calls of a decision are in a comment or a string next to a
function that decides nothing: still a page whose scripts parse, which must be refused.  What ui.js passes into
a decision, and what it does with the answer, is not checked here: tests/web_ui_dom.mjs runs that code on a small
DOM (tests/test_web_ui.py).  Skipped where Node is missing or older than the page's scripts need
(tests.conftest.NODE_MINIMUM).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from .conftest import node_problem

WEB = Path(__file__).resolve().parents[1] / "src" / "nc_interface" / "web"
SCRIPT = Path(__file__).with_name("web_ui_calls.mjs")
NODE = shutil.which("node")
NODE_PROBLEM = node_problem(NODE)

needs_node = pytest.mark.skipif(
    NODE_PROBLEM is not None, reason=f"{NODE_PROBLEM} (it runs the page's own scripts)"
)


def decisions() -> list[str]:
    """The decisions tests/web_ui.mjs checks (its list DECISIONS)."""
    text = Path(__file__).with_name("web_ui.mjs").read_text("utf-8")
    listed = re.search(r"const DECISIONS = \[([^\]]*)\]", text)
    assert listed, "tests/web_ui.mjs names no DECISIONS"
    return re.findall(r"'([A-Za-z_$][\w$]*)'", listed.group(1))


def run_checks(web: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [NODE or "node", "--no-warnings", str(SCRIPT), str(web)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def bypassed(source: str, name: str, how: str) -> str:
    """``source`` with every call of ``name`` in its code made a call of a function that decides nothing, the name
    kept next to it in a comment (``how="comment"``) or in a string (``"string"``)."""
    call = re.compile(rf"(?<![\w.$])(?<!function ){re.escape(name)}\(")
    stand_in = f"/* {name}( */ (() => undefined)(" if how == "comment" else f"('{name}(', () => undefined)("
    lines = []
    for line in source.splitlines(keepends=True):
        if line.lstrip().startswith(("*", "//", "/*")):
            lines.append(line)  # a comment of its own
            continue
        # a comment after the code stays as it is
        code, *comment = re.split(r"(?<=\s)(?=//)", line, maxsplit=1)
        lines.append(call.sub(lambda _: stand_in, code) + "".join(comment))
    return "".join(lines)


@needs_node
def test_the_page_calls_every_decision_in_its_code() -> None:
    done = run_checks(WEB)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"ui.js calls every decision in its code: {len(decisions())} decisions" in done.stdout


@needs_node
@pytest.mark.parametrize("how", ["comment", "string"])
@pytest.mark.parametrize("name", decisions())
def test_a_decision_named_only_in_a_comment_or_a_string_is_no_call(
    tmp_path: Path, name: str, how: str
) -> None:
    # Before: tests/web_ui.mjs counted the text "name(" anywhere in ui.js, so each of these copies passed it.
    copy = tmp_path / "web"
    shutil.copytree(WEB, copy)
    script = copy / "js" / "ui.js"
    source = script.read_text("utf-8")
    changed = bypassed(source, name, how)
    assert changed != source, f"ui.js has no call of {name} to take away"
    script.write_text(changed, "utf-8")
    parsed = subprocess.run(
        [NODE or "node", "--input-type=module", "--check"],
        input=changed,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert parsed.returncode == 0, parsed.stderr  # still a script that runs, deciding otherwise
    done = run_checks(copy)
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"ui.js calls {name} in its code nowhere" in done.stdout
