"""The accuracy page publishes the latest scoreboard (owner, 2026-12-05)."""

from __future__ import annotations

import html

import app.main as web
from browser_client import BrowserClient


def test_every_scoreboard_row_is_on_the_page_with_how_it_was_measured():
    page = html.unescape(BrowserClient(web.app).get("/accuracy").text)
    assert "Latest results, against what people marked" in page and web.ACCURACY_RUN in page
    for row in web.ACCURACY_SCOREBOARD:
        assert row["name"] in page and f"<strong>{row['value']}</strong>" in page
        assert row["detail"] in page and row["how"] in page
    # Below target is said as plainly as a pass, and guard is not given a number.
    assert page.count("below the 95% target") == sum(not row["passes"] for row in web.ACCURACY_SCOREBOARD)
    assert "<h3>Guard</h3><p class=\"measured-value\"><strong>Not measured</strong>" in page
    # The earlier checks stay.
    assert "11 of 16" in page and "Earlier checks" in page and page.count("<h1") == 1


def test_the_figures_are_the_scoreboard_run_as_printed():
    rows = {row["name"]: row for row in web.ACCURACY_SCOREBOARD}
    assert "255 of 268" in rows["Who is who"]["detail"] and "never swapped" in rows["Who is who"]["detail"]
    assert "257 of 268" in rows["Movement"]["detail"] and "123 of 127" in rows["Movement"]["detail"]
    assert "646 of 674" in rows["Time on the ground (MMA)"]["detail"]
    assert "not yet checked by a person" in rows["Time on the ground (MMA)"]["how"]
    assert rows["Strikes"]["passes"] is False and "54 strikes" in rows["Strikes"]["how"]
