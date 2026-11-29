"""The report page's header and jump bar (2026-11-29)."""

from pathlib import Path

TEMPLATE = (Path(__file__).resolve().parents[1] / "app" / "templates" / "result.html").read_text(encoding="utf-8")


def test_the_header_leads_with_who_fought_and_keeps_the_one_h1():
    assert TEMPLATE.count("<h1") == 1 and '<h1 class="result-title">Fight report</h1>' in TEMPLATE
    assert 'class="result-matchup"' in TEMPLATE and "{{ names.A }}</span><i>vs</i>" in TEMPLATE
    assert "report-corner.css" in TEMPLATE


def test_the_jump_bar_drops_links_to_parts_the_report_does_not_have():
    assert "data-report-jump" in TEMPLATE
    for target in ("#fix-first", "#statSheet", "#scout", "#reportAll"):
        assert f'href="{target}"' in TEMPLATE
    assert "if (!document.getElementById(link.getAttribute(\"href\").slice(1))) link.remove();" in TEMPLATE


def test_fight_camp_has_the_same_jump_bar_and_its_standing_in_the_header():
    camp = (Path(__file__).resolve().parents[1] / "app" / "templates" / "camp.html").read_text(encoding="utf-8")
    assert 'class="page-jump camp-jump"' in camp and "data-camp-jump" in camp
    for target in ("#today", "#missions", "#recurring", "#progress"):
        assert f'href="{target}"' in camp
    assert 'class="camp-chips"' in camp and "standing.week_sessions" in camp and "camp-corner.css" in camp
    shared = (Path(__file__).resolve().parents[1] / "app" / "static" / "corner.css").read_text(encoding="utf-8")
    assert ".page-jump {" in shared
