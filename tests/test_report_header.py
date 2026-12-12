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


def test_the_jump_bar_follows_the_page_order():
    """Owner, 2026-12-12: the buttons jumped down, up, down, up."""
    bar = TEMPLATE[TEMPLATE.index("data-report-jump>"):TEMPLATE.index("</nav>", TEMPLATE.index("data-report-jump>"))]
    order = [bar.index(f'href="#{part}"') for part in
             ("fightSummary", "statSheet", "fix-first", "did-well", "quickCheck", "scout", "reportAll")]
    assert order == sorted(order)
    # And on the page: the stat sheet, then "Fix this first", then quick check, then scout.
    assert (TEMPLATE.index('{% include "_stat_sheet.html" %}') < TEMPLATE.rindex("{{ fix_html }}")
            < TEMPLATE.index('id="quickCheck"') < TEMPLATE.index('id="scout"') < TEMPLATE.index('id="reportAll"'))
    assert "compareDocumentPosition" in TEMPLATE


def test_fight_camp_is_two_tabs_with_the_numbers_on_top():
    """Owner, 2026-11-30: "to see my stats I need to scroll way down", and the
    Coach tab was pointless - one person owns the workspace. The numbers sit
    under the name; Training and Progress are tabs."""
    camp = (Path(__file__).resolve().parents[1] / "app" / "templates" / "camp.html").read_text(encoding="utf-8")
    assert "data-camp-tabs" in camp and "data-camp-jump" not in camp and 'data-tab="coach"' not in camp
    for tab in ("training", "progress"):
        assert f'href="#panel-{tab}" data-tab="{tab}"' in camp
        assert f'data-panel="{tab}" id="panel-{tab}"' in camp
    # The numbers before the tabs; each section inside its tab.
    assert camp.index('class="camp-glance"') < camp.index("data-camp-tabs")
    training, progress = (camp.index(f'data-panel="{t}"') for t in ("training", "progress"))
    assert training < camp.index('id="missions"') < camp.index('id="coach-drills"') < camp.index('id="training-profile"') < progress
    assert progress < camp.index('<div id="progress" class="camp-progress">') < camp.index('id="fight-by-fight"')
    assert 'class="camp-chips"' in camp and "standing.week_sessions" in camp and "camp-corner.css" in camp
    shared = (Path(__file__).resolve().parents[1] / "app" / "static" / "corner.css").read_text(encoding="utf-8")
    assert ".page-jump {" in shared
