"""The page's messages about frames: the decisions of js/ui.js (tests/web_ui.mjs) and what its code does with them
(tests/web_ui_dom.mjs).

In a notebook's frame the page says, right at the link or button that was used, that no tab opened, that it may
not print, or that a document that needs the API key is ready; a message that comes after the reader moved on
shows at the top of the part of the frame that the window shows instead, wholly in the frame, and takes the
focus only from a reader still at that link or button or on no control, and only while it is wholly in sight;
otherwise it is a status right after the reader's control (the next Tab reaches it), said by a live region that
was on the page before it.  Whether a tab opened in front is told from the focus and the visibility of the page,
and whether a click still lets the page open a window from the browser's user activation, for 5 s at the most.
A page that offers to mirror a community reads the server's policy anew first (js/community.js).  A wrong edit
to one of these passes every other test (the scripts parse and link either way, tests/web_modules.mjs) and shows
only in a browser: a message at a control the reader scrolled away from, one in the frame's corner or at the top
of a frame scrolled out of the window, a "no tab opened" over a tab that opened, none where none opened, one that
takes the focus from the search the reader is typing or that Space would open out of sight, one at the end of
the page, 50 Tabs away, one in a card's heading (part of its name), in a box's label (a click on it toggles the
box) or among the examples under the search box (part of the search field's description), one still drawn where
the list was before it searched anew.  tests/web_ui.mjs checks the decisions as the pure functions of ui.js that
the code calls; tests/web_ui_dom.mjs runs the code that calls them (ui.js, community.js) on a small DOM
(tests/web_dom.mjs) with what the browser would say set by the checks.  Here both run on the page, and on copies of
the page with one such edit each, which they must refuse.  Skipped where Node is missing or older than the page's
scripts need (tests.conftest.NODE_MINIMUM).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from .conftest import node_problem

WEB = Path(__file__).resolve().parents[1] / "src" / "nc_interface" / "web"
SCRIPT = Path(__file__).with_name("web_ui.mjs")
CALLS = Path(__file__).with_name("web_ui_dom.mjs")
NODE = shutil.which("node")
NODE_PROBLEM = node_problem(NODE)

needs_node = pytest.mark.skipif(
    NODE_PROBLEM is not None, reason=f"{NODE_PROBLEM} (it runs the page's own scripts)"
)


def run_checks(web: Path, script: Path = SCRIPT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [NODE or "node", "--no-warnings", str(script), str(web)],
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
def test_the_page_shows_a_frame_message_where_the_reader_is() -> None:
    done = run_checks(WEB, CALLS)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "frame message calls ok" in done.stdout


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
            "Math.max(boxTop, seenTop) + 8",
            "Math.max(boxTop, 0) + 8",
            "topSpot: 8 px below the top of the part of the frame in sight",
        ),
        # where the window shows only the end of the frame, the message runs past the frame's lower edge
        (
            "Math.min(Math.max(boxTop, seenTop) + 8, innerHeight - height - 8)",
            "Math.max(boxTop, seenTop) + 8",
            "topSpot: where the window shows only the end of the frame, wholly in the frame",
        ),
        # ... and in a short view above the top of the box it shows in
        (
            "return Math.max(boxTop + 8, Math.min(",
            "return (Math.min(",
            "topSpot: never above the box it shows in",
        ),
        # the page places such a message on its own again: the decision checked here would no longer be the page's
        (
            "topSpot(b.top, part ? part.top : 0, { height: origin.height, innerHeight: window.innerHeight })",
            "Math.max(b.top, 0) + 8",
            "ui.js calls topSpot",
        ),
        # a message above the part of the frame in sight counts as in sight, and takes the focus out of sight
        ("r.top >= seenTop - 1 && ", "", "inSightRect: a message above the part in sight"),
        # ... or one that reaches below it
        (
            "r.bottom <= seenBottom + 1",
            "r.top <= seenBottom",
            "inSightRect: a message reaching below the part in sight",
        ),
        # ... or one cut off by a side of the view
        (
            "r.left >= -1 && r.right <= clientWidth + 1",
            "true",
            "inSightRect: a message cut off by the right side",
        ),
        # the page decides on its own again whether a message is in sight
        (
            "return !!part && isShown(x) && inSightRect(x.getBoundingClientRect(), view(part));",
            "return !!part && isShown(x);",
            "ui.js calls inSightRect",
        ),
        # a message about something outside an open modal dialog shows behind it, where nothing reaches it
        ("return modals > 0 && !inDialog;", "return false;", "waitsForModals: a message about something"),
        # a late message takes the focus from the control the reader uses (the search the reader is typing)
        (
            "return !!hasFocus && !!inSight && (!!onAnchor || !onControl);",
            "return !!hasFocus && !!inSight;",
            "takesFocus: the reader is on another control",
        ),
        # ... or from outside the page (the notebook around the frame, where the reader types)
        (
            "return !!hasFocus && !!inSight && (!!onAnchor || !onControl);",
            "return !!inSight && (!!onAnchor || !onControl);",
            "takesFocus: the reader is outside the page",
        ),
        # ... or out of the reader's sight (the notebook was scrolled on): Space would open a document from it
        (
            "return !!hasFocus && !!inSight && (!!onAnchor || !onControl);",
            "return !!hasFocus && (!!onAnchor || !onControl);",
            "takesFocus: the message is not wholly in sight",
        ),
        # the page decides on its own again whether a message takes the focus
        (
            "const take = !noFocus && takesFocus({",
            "const take = !noFocus && Boolean({",
            "ui.js calls takesFocus",
        ),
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
        "past-the-frame",
        "above-the-box",
        "top-bypassed",
        "in-sight-above",
        "in-sight-below",
        "in-sight-sides",
        "in-sight-bypassed",
        "behind-modal",
        "focus-from-control",
        "focus-from-notebook",
        "focus-out-of-sight",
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


@needs_node
@pytest.mark.parametrize(
    ("path", "old", "new", "problem"),
    [
        # Where the code hands a decision wrong facts, or does something else with its answer.  The reader on
        # another control (typing a new search) counts as on no control: the message takes the focus from them
        (
            "js/ui.js",
            "return x.matches(CONTROLS) || !(x.tabIndex < 0);",
            "return false;",
            "late document: a status where the reader types a new search",
        ),
        # ... or as still at the link the message is about
        (
            "js/ui.js",
            "onAnchor: anchor instanceof Element && opener instanceof Element && anchor.contains(opener),",
            "onAnchor: true,",
            "late document: a status where the reader types a new search",
        ),
        # ... or the page counts as having the focus where the reader is in the notebook around the frame
        (
            "js/ui.js",
            "hasFocus: document.hasFocus(),",
            "hasFocus: true,",
            "page without the focus: a status at the link",
        ),
        # ... or the message counts as in sight where the notebook was scrolled on
        (
            "js/ui.js",
            "inSight: inSight(el, part),",
            "inSight: true,",
            "frame out of sight: a status, the focus stays on the link",
        ),
        # the message takes the focus with a scroll of the frame
        (
            "js/ui.js",
            "if (take) focus.focus({ preventScroll: true });",
            "if (take) focus.focus();",
            "no tab: the focus moves without scrolling",
        ),
        # the whole view counts as in sight (the part of the frame that the window shows is never asked)
        (
            "js/ui.js",
            "finish(seen && seen.isIntersecting && r.height > 0 ? { top: r.top, bottom: r.bottom } : null);",
            "finish({ top: 0, bottom: window.innerHeight });",
            "link above the part in sight: at the top of the part in sight",
        ),
        # ... or the part is asked but left out of the view the decisions get
        (
            "js/ui.js",
            "seenTop: part ? part.top : 0, seenBottom: part ? part.bottom : innerHeight,",
            "seenTop: 0, seenBottom: innerHeight,",
            "link above the part in sight: at the top of the part in sight",
        ),
        # ... or any control with a box counts as in sight
        (
            "js/ui.js",
            "inView: (x) => inView(x, part)",
            "inView: isShown",
            "link above the part in sight: at the top of the part in sight",
        ),
        # the message at the top goes to the top of the frame's view, out of sight in a tall frame
        (
            "js/ui.js",
            "el.style.top = `${topSpot(b.top, part ? part.top : 0, { height: origin.height, innerHeight: window.innerHeight }) - origin.top}px`;",
            "el.style.top = '8px';",
            "link above the part in sight: at the top of the part in sight",
        ),
        # ... and runs past the frame's lower edge where the window shows only the frame's end
        (
            "js/ui.js",
            "{ height: origin.height, innerHeight: window.innerHeight }",
            "{}",
            "the end of the frame in sight: the message ends 8 px above its lower edge",
        ),
        # the message at the top scrolls the frame or the notebook to itself again
        (
            "js/ui.js",
            "if (spot === 'at') el.scrollIntoView({ block: 'nearest', inline: 'nearest' });",
            "el.scrollIntoView({ block: 'nearest', inline: 'nearest' });",
            "neither the frame nor the window scrolls for it",
        ),
        # the message goes to the frame's corner, out of sight in a tall frame
        (
            "js/ui.js",
            "const inPage = spot !== 'corner';",
            "const inPage = false;",
            "no tab: in the page at the link, below it (not in the corner)",
        ),
        # the message goes to the end of the page: the reader's Tab reaches it after the whole list
        (
            "js/ui.js",
            "const [parent, next] = homeOf(opener, dialog);",
            "const [parent, next] = [dialog || document.body, null];",
            "late document: the third Tab from the search field reaches it",
        ),
        # ... into the search form (Enter in its address field would search) or a group
        (
            "js/ui.js",
            "if (p.matches(NO_HOME)) at = p;",
            "",
            "late document: in the page after the search form, in no form, label or group",
        ),
        # ... or into a drawing (an SVG mark the reader focused), where a box of HTML is not drawn
        (
            "js/ui.js",
            "select, svg, [role]",
            "select, [role]",
            "the reader on a mark of a drawing: the message right after the drawing",
        ),
        # ... or into the heading of a card in the list, whose name (a screen reader's list of headings) takes its text
        (
            "js/ui.js",
            "label, h1, h2, h3, h4, h5, h6, summary",
            "label, summary",
            "the reader on a card link: a status right after the card's heading",
        ),
        # ... or into the label of a filter's box: a click on its text toggles the box, and the list searches anew
        (
            "js/ui.js",
            "button, label, h1",
            "button, h1",
            "the reader on a checkbox: a status right after its label",
        ),
        # ... or into a live region (the footer's mirror panel), which reads it out again and draws it away
        (
            "js/ui.js",
            ", [role], [aria-live], .search-hint'",
            ", [role], .search-hint'",
            "the reader on a button of a live region: a status right after the region",
        ),
        # ... or among the examples under the search box, the search field's description, which takes its title
        (
            "js/ui.js",
            ", [aria-live], .search-hint'",
            ", [aria-live]'",
            "the reader on an example of the search field's description: a status right after the examples",
        ),
        # ... or into a <details> after its summary, where a closed one hides it
        (
            "js/ui.js",
            "summary, details, form",
            "summary, form",
            "the reader on the summary of a <details>: the message right after the <details>",
        ),
        # ... or out of the innermost container only: after the search help's popover, in the search form
        (
            "js/ui.js",
            "if (p.matches(NO_HOME)) at = p;",
            "if (p.matches(NO_HOME)) { at = p; break; }",
            "a link of the search help: the message takes the focus and stays after the search form",
        ),
        # ... or after <main> with the focus, behind all of the page, instead of at the start of its view
        (
            "js/ui.js",
            "if (at === opener && !isControl(opener) && opener.querySelector(CONTROLS)) {",
            "if (false) {",
            "<main> with the focus, the page without it: a status first in the shown view in <main>",
        ),
        # ... or at the start of <main> itself, which no page change draws anew: back in the list from another
        # community, the message stays there, out of sight, without the focus and 19 Tabs from the reader's card
        (
            "js/ui.js",
            "const box = [...opener.children].find((c) => !c.hidden && c.querySelector(CONTROLS)) || opener;",
            "const box = opener;",
            "back to the list from another community: the message shows anew right after the heading of the card",
        ),
        # ... or at the start of a view that is hidden (the list's, while a community page shows)
        (
            "js/ui.js",
            "(c) => !c.hidden && c.querySelector(CONTROLS)",
            "(c) => c.querySelector(CONTROLS)",
            "another community: the message shows anew first in the page's view in <main>",
        ),
        # ... in the page's layout instead of the top layer, cut off or moved by the boxes around it
        (
            "js/ui.js",
            "el.setAttribute('popover', 'manual');",
            "",
            "late document: shown in the top layer (a popover)",
        ),
        # the page draws the box anew and the message is gone
        (
            "js/ui.js",
            "keep?.observe(document.body, { childList: true, subtree: true });",
            "",
            "drawn anew: the message is in the page again",
        ),
        # ... or it goes into the page where the reader is, but stays drawn where its box was
        (
            "js/ui.js",
            "close();\n      requestAnimationFrame(() => {\n"
            "        if (asked === notesAsked) stickyNote({ ...note, noFocus: !holds });\n"
            "      });",
            "showInPage(el, document.activeElement, null);\n      place();",
            "a list that searched anew: the message shows anew at the search field",
        ),
        # ... or it shows anew before the page has given the focus back (in a tab of its own, where the part in
        # sight is known at once: in the corner, with the focus)
        (
            "js/ui.js",
            "requestAnimationFrame(() => {",
            "setTimeout(() => {",
            "back to the list (in a tab of its own): the message shows anew right after the heading",
        ),
        # ... or it shows anew over a later message, which is lost
        (
            "js/ui.js",
            "if (asked === notesAsked) stickyNote({ ...note, noFocus: !holds });",
            "stickyNote({ ...note, noFocus: !holds });",
            "a later message asked for while one waits to show anew: the later one shows",
        ),
        # ... or it takes the focus anew where the reader had left it or never was in it (a link to another
        # community): from the new page's title, which a screen reader then never reads out
        (
            "js/ui.js",
            "stickyNote({ ...note, noFocus: !holds })",
            "stickyNote(note)",
            "a status, then another community: the message shows anew right after the new page's title, a status",
        ),
        # ... or the page learns that it should not, and takes the focus all the same
        (
            "js/ui.js",
            "const take = !noFocus && takesFocus({",
            "const take = takesFocus({",
            "another community: the message shows anew first in the page's view in <main>, at the top of the part in sight, a status",
        ),
        # ... or it never notes that it has the focus: drawn anew under the reader's keys, it shows anew without
        # them, and the focus is lost to the page itself
        (
            "js/ui.js",
            "document.addEventListener('focusin', trackFocus, true);",
            "",
            "drawn anew under the focus: the message shows anew and takes the focus back",
        ),
        # a status comes with its text in a live region of its own, which a screen reader need not announce
        (
            "js/ui.js",
            "announce(`${title}. ${text}`, dialog);",
            "",
            "late document: said by the live region that was on the page before it",
        ),
        # ... or is said behind an open modal dialog, where everything is inert
        (
            "js/ui.js",
            "announce(`${title}. ${text}`, dialog);",
            "announce(`${title}. ${text}`);",
            "in a dialog: said by the dialog's live region",
        ),
        # the page has no live region before a message comes
        (
            "index.html",
            '<div id="announce" class="sr-only" aria-live="polite" aria-atomic="true"></div>',
            "",
            "index.html has an empty live region #announce from the start",
        ),
        # Escape gives the focus to a link of a popover that closed meanwhile: it is lost to the page
        (
            "js/ui.js",
            "(x) => x instanceof HTMLElement && x !== document.body && x.isConnected)",
            "(x) => x instanceof HTMLElement && x !== document.body)",
            "popover: Escape gives the focus to the popover's button",
        ),
        # a page hidden before window.open (the reader on another tab) counts as hidden by a new tab
        (
            "js/ui.js",
            "const wasHidden = document.hidden;",
            "const wasHidden = false;",
            "hidden before the call: the message comes when the page is shown again",
        ),
        # a hidden page stops waiting for the part in sight: the message shows at the top of the frame's view
        (
            "js/ui.js",
            "if (document.hidden || timer) return;",
            "if (timer) return;",
            "hidden before the call: no message while the page is hidden",
        ),
        # the page waits ten times as long for a frame that does not say which part of it is in sight
        (
            "js/ui.js",
            "const SEEN_WAIT = 500;",
            "const SEEN_WAIT = 5000;",
            "no answer from the frame: after SEEN_WAIT",
        ),
        # a document that comes 9 s after the click opens a tab (the popup blocker stops it)
        (
            "js/ui.js",
            "const how = keyedOpen({ framed, counts: clickCounts(since) });",
            "const how = framed ? 'tab' : 'window';",
            "late document: no tab opens 9 s after the click",
        ),
        # ... as the time since the click is not counted
        (
            "js/ui.js",
            "elapsed: performance.now() - since",
            "elapsed: 0",
            "late document: no tab opens 9 s after the click",
        ),
        # ... or the browser's answer is not asked
        (
            "js/ui.js",
            "active: ua ? ua.isActive : undefined",
            "active: undefined",
            "browser's answer no: no tab",
        ),
        # a short message about a control out of sight shows at it all the same
        (
            "js/ui.js",
            "show(inView(anchor, part) ? anchor : null, part)",
            "show(isShown(anchor) ? anchor : null, part)",
            "fetch failed, the link out of sight: the error in the corner",
        ),
        # ... or at it, below it, out of the part in sight
        (
            "js/ui.js",
            "if (at) placeAt(el, at, part);",
            "if (at) placeAt(el, at, null);",
            "copy failed: an error at its button, above it within the part in sight",
        ),
        # ... or in the corner of a tall frame, out of sight, where its control is in sight
        (
            "js/ui.js",
            "{ kind: 'error', timeout: 6000, anchor: a }",
            "{ kind: 'error', timeout: 6000 }",
            "fetch failed: an error at the link in sight",
        ),
        (
            "js/ui.js",
            "{ kind: 'error', timeout: 6000, anchor: btn }",
            "{ kind: 'error', timeout: 6000 }",
            "copy failed: an error at its button",
        ),
        # js/community.js offers to mirror a community as the server allowed it when the page loaded
        (
            "js/community.js",
            "await refreshStatus();\n        if (signal.aborted) return;",
            "if (signal.aborted) return;",
            "not mirrored: the page asks the server's mirror policy after the detail file",
        ),
        # ... also where the server could not store the file (its data directory may have turned read-only)
        (
            "js/community.js",
            "(err.code === 'not_mirrored' || err.code === 'storage')",
            "(err.code === 'not_mirrored')",
            "not stored: the mirror button is disabled",
        ),
        # ... and after the server refused a job (403): the button stays as if it ran jobs
        (
            "js/community.js",
            "if (e && e.status === 403) await refreshStatus();",
            "",
            "job refused (403): the page asks the server's mirror policy again",
        ),
        # The list drawn anew under the reader's card (back from a community with its search changed, a refresh
        # after a mirror job) loses the focus to the page itself: a message at the card shows anew as the first
        # thing of the page, and Escape leaves the reader at the top of the page
        (
            "js/search.js",
            "(links.find((a) => a.dataset.id === id) || links[0])?.focus({ preventScroll: true });",
            "",
            "a list that searched anew under the focused card: the focus stays on that community's card",
        ),
        # ... or the focus goes to the first card, whichever card the reader was on
        (
            "js/search.js",
            "links.find((a) => a.dataset.id === id) || links[0]",
            "links[0]",
            "a list that searched anew under the focused card: the focus stays on that community's card",
        ),
        # ... or the list takes the focus from the search the reader is typing
        (
            "js/search.js",
            "const on = list.contains(document.activeElement) ? document.activeElement.closest('li.card') : null;",
            "const on = list.querySelector('li.card');",
            "a list that searched anew while the reader types: the focus stays in the search field",
        ),
    ],
    ids=[
        "control-never",
        "anchor-always",
        "page-focus-always",
        "in-sight-always",
        "focus-scrolls",
        "part-never-asked",
        "part-left-out",
        "any-box-in-sight",
        "top-at-8px",
        "top-past-the-frame",
        "top-scrolls",
        "note-in-corner",
        "note-at-the-end",
        "note-in-the-form",
        "note-in-a-drawing",
        "note-in-a-heading",
        "note-in-a-label",
        "note-in-a-live-region",
        "note-in-the-description",
        "note-in-details",
        "note-in-the-innermost",
        "note-after-main",
        "note-first-in-main",
        "note-in-a-hidden-view",
        "note-not-top-layer",
        "note-not-kept",
        "note-drawn-where-it-was",
        "note-anew-at-once",
        "note-anew-over-a-later-one",
        "note-anew-with-focus",
        "note-anew-focus-unheeded",
        "note-focus-not-followed",
        "status-not-said",
        "status-said-behind-dialog",
        "no-live-region",
        "focus-to-closed-popover",
        "hidden-before-ignored",
        "seen-wait-while-hidden",
        "seen-wait-long",
        "keyed-open-bypassed",
        "click-time-ignored",
        "browser-answer-ignored",
        "toast-by-box",
        "toast-without-part",
        "link-error-in-corner",
        "copy-error-in-corner",
        "mirror-not-asked",
        "mirror-not-asked-storage",
        "mirror-not-asked-after-403",
        "list-loses-the-focus",
        "list-focus-to-the-first",
        "list-takes-the-focus",
    ],
)
def test_a_page_that_would_misuse_a_frame_decision_is_refused(
    tmp_path: Path, path: str, old: str, new: str, problem: str
) -> None:
    web = tmp_path / "web"
    shutil.copytree(WEB, web)
    target = web / path
    text = target.read_text("utf-8")
    assert text.count(old) == 1, f"{path} no longer has {old!r}: update this test with the page"
    target.write_text(text.replace(old, new), "utf-8")
    done = run_checks(web, CALLS)
    assert done.returncode == 1, done.stdout + done.stderr
    assert problem in done.stdout, done.stdout
