"""The decisions of the page's messages about frames, as js/ui.js makes them (tests/web_ui.mjs).

In a notebook's frame the page says, right at the link or button that was used, that no tab opened, that it may
not print, or that a document that needs the API key is ready; a message that comes after the reader moved on
shows at the top of the part of the frame that the window shows instead, and takes the focus only from a reader
still at that link or button or on no control.  Whether a tab opened in front is told from the focus and the
visibility of the page, and whether a click still lets the page open a window from the browser's user
activation, for 5 s at the most.  A wrong edit to one of these decisions passes every other test (the scripts
parse and link either way, tests/web_modules.mjs) and shows only in a browser: a message at a control the reader
scrolled away from, one in the frame's corner or at the top of a frame scrolled out of the window, a "no tab
opened" over a tab that opened, none where none opened, or one that takes the focus from the search the reader
is typing.  tests/web_ui.mjs checks them as the pure functions of ui.js that the code calls; here it runs on the
page, and on copies of the page with one such edit each, which it must refuse.  Skipped where Node is missing
or older than the page's scripts need (tests.conftest.NODE_MINIMUM).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from .conftest import node_problem

WEB = Path(__file__).resolve().parents[1] / "src" / "nc_interface" / "web"
SCRIPT = Path(__file__).with_name("web_ui.mjs")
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
def test_the_page_decides_where_and_whether_a_frame_message_shows() -> None:
    done = run_checks(WEB)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "frame message decisions ok" in done.stdout


@needs_node
@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        # a page hidden before window.open counts as proof that a tab opened: no message where none opened
        (
            "return !!(left || (hidden && !wasHidden) || (hadFocus && !hasFocus));",
            "return !!(left || hidden || (hadFocus && !hasFocus));",
            "tabOpened: a page hidden before the call",
        ),
        # the focus alone decides: a page hidden by the new tab, whose focus stayed, gets the message
        (
            "return !!(left || (hidden && !wasHidden) || (hadFocus && !hasFocus));",
            "return !!(left || (hadFocus && !hasFocus));",
            "tabOpened: the page was hidden",
        ),
        # any box counts as in view (<main>): a late message lands at a control the reader left
        (
            "return r.height < innerHeight / 3 && r.bottom > seenTop",
            "return r.bottom > seenTop",
            "inViewRect: a box taller than a third of the view",
        ),
        # a control scrolled away above still counts as in view
        (
            "&& r.bottom > seenTop && r.top < seenBottom",
            "&& r.top < seenBottom",
            "inViewRect: a button scrolled away above",
        ),
        # a control in the frame's view but below the part of the frame that the window shows counts as in view:
        # the message lands where the reader does not see it
        (
            "r.top < seenBottom",
            "r.top < innerHeight",
            "inViewRect: a button in the frame's view below the part in sight",
        ),
        # the same above the part in sight (the top of a tall frame, scrolled out of the window)
        (
            "r.bottom > seenTop",
            "r.bottom > 0",
            "inViewRect: a button in the frame's view above the part in sight",
        ),
        # no room below and none above: the message goes above, off the top of the frame
        (
            "> seenBottom - 8 && above >= seenTop + 8 ? above",
            "> seenBottom - 8 ? above",
            "placeNear: below a control without room above either",
        ),
        # the room below is measured to the end of the frame's view: below a control at the bottom of the window,
        # the message is cut off by the window's edge
        (
            "> seenBottom - 8",
            "> innerHeight - 8",
            "placeNear: above a control at the bottom of the part of the frame in sight",
        ),
        # the room above is measured to the top of the frame's view: the message goes above, out of the window
        (
            "above >= seenTop + 8",
            "above >= 8",
            "placeNear: below where the part in sight has room on neither side",
        ),
        # the message runs off the right side of the view
        (
            "Math.max(8, Math.min(r.left, clientWidth - size.width - 8))",
            "Math.max(8, r.left)",
            "placeNear: kept 8 px from the right side",
        ),
        # a message whose control left the view goes to the frame's corner, out of sight in a tall frame
        (
            "place: at ? 'at' : dialog || framed ? 'top' : 'corner'",
            "place: at ? 'at' : dialog ? 'top' : 'corner'",
            "noteSpot: at the top of the frame when neither is in view",
        ),
        # a message at the top of the frame's view, out of sight when the window shows a later part of the frame
        (
            "return Math.max(boxTop, seenTop) + 8;",
            "return Math.max(boxTop, 0) + 8;",
            "topSpot: 8 px below the top of the part of the frame in sight",
        ),
        # the page places such a message on its own again: the decision checked here would no longer be the page's
        (
            "topSpot(b.top, part ? part.top : 0)",
            "Math.max(b.top, 0) + 8",
            "ui.js calls topSpot",
        ),
        # a message about something outside an open modal dialog shows behind it, where nothing reaches it
        ("return modals > 0 && !inDialog;", "return false;", "waitsForModals: a message about something"),
        # a late message takes the focus from the control the reader uses (the search the reader is typing)
        (
            "return !!hasFocus && (!!onAnchor || !onControl);",
            "return !!hasFocus;",
            "takesFocus: the reader is on another control",
        ),
        # ... or from outside the page (the notebook around the frame, where the reader types)
        (
            "return !!hasFocus && (!!onAnchor || !onControl);",
            "return !!onAnchor || !onControl;",
            "takesFocus: the reader is outside the page",
        ),
        # the page decides on its own again whether a message takes the focus
        ("const take = takesFocus({", "const take = Boolean({", "ui.js calls takesFocus"),
        # the focus goes to a control in a popover that closed, not to the popover's button
        (
            "return candidates.find(usable) || null;",
            "return candidates[0] || null;",
            "focusBack: to the popover's button",
        ),
        # the click counts for 5 s whatever the browser says: a document after that meets the popup blocker
        (
            "return typeof active === 'boolean' ? active : elapsed < 1000;",
            "return elapsed < 5000;",
            "clickStillCounts: the browser's answer, no",
        ),
        # the browser's answer alone decides: a later gesture of the reader's (typing) makes an old click count,
        # and a document that comes long after it opens a tab without the reader's word
        ("  if (!(elapsed < ACTIVATION_MS)) return false;\n", "", "clickStillCounts: a later gesture"),
        # a document that comes after the click stopped counting opens a tab, which the popup blocker stops
        (
            "return counts ? 'tab' : 'ready';",
            "return 'tab';",
            "keyedOpen: in a frame, a message with a button",
        ),
        # openTab decides on its own again: the decision checked here would no longer be the page's
        (
            "if (!tabOpened({ left, hidden: document.hidden, wasHidden, hadFocus, hasFocus: document.hasFocus() }))",
            "if (!(left || document.hidden))",
            "ui.js calls tabOpened",
        ),
    ],
    ids=[
        "hidden-before",
        "focus-only",
        "any-box",
        "scrolled-away",
        "below-the-part-in-sight",
        "above-the-part-in-sight",
        "no-room-above",
        "room-of-the-whole-view",
        "room-above-the-part",
        "off-the-right",
        "corner-in-frame",
        "top-of-the-view",
        "top-bypassed",
        "behind-modal",
        "focus-from-control",
        "focus-from-notebook",
        "focus-bypassed",
        "focus-into-closed-popover",
        "click-5s",
        "later-gesture",
        "tab-after-activation",
        "decision-bypassed",
    ],
)
def test_a_page_that_would_misplace_or_mistake_a_frame_message_is_refused(
    tmp_path: Path, old: str, new: str, problem: str
) -> None:
    web = tmp_path / "web"
    shutil.copytree(WEB, web)
    target = web / "js" / "ui.js"
    text = target.read_text("utf-8")
    assert text.count(old) == 1, f"js/ui.js no longer has {old!r}: update this test with the page"
    target.write_text(text.replace(old, new), "utf-8")
    done = run_checks(web)
    assert done.returncode == 1, done.stdout + done.stderr
    assert problem in done.stdout, done.stdout
