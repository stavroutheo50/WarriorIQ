"""Muay Thai and MMA guide pages (owner's brief, 2026-11-14): only what the analysis does."""

from __future__ import annotations

import app.main as web
from browser_client import BrowserClient
from core.sport_policy import sport_unobserved


def test_the_new_guides_are_public_indexed_and_in_the_sitemap():
    client = BrowserClient(web.app)
    for path in ("/muay-thai-fight-analysis", "/mma-fight-analysis"):
        page = client.get(path)
        assert page.status_code == 200 and "<h1" in page.text
        assert path in web.PUBLIC_INDEX_ROUTES


def test_each_guide_names_what_its_sport_does_not_observe():
    for slug, sport in (("muay-thai-fight-analysis", "muay_thai"), ("mma-fight-analysis", "mma")):
        guide = web.SEARCH_GUIDES[slug]
        text = " ".join([guide["intro"], *(section["body"] for section in guide["sections"])]).lower()
        for item in sport_unobserved(sport):
            words = [word for word in item.lower().replace(",", " ").split() if len(word) > 4]
            assert any(word in text for word in words), (slug, item)


def test_the_boxing_taekwondo_and_sparring_guides_exist_and_are_honest():
    # Owner, 2026-11-26: the competitor teardown found no WarriorIQ page for
    # boxing, taekwondo or "AI sparring analysis" searches.
    client = BrowserClient(web.app)
    for path in ("/boxing-fight-analysis", "/taekwondo-fight-analysis", "/ai-sparring-analysis"):
        page = client.get(path)
        assert page.status_code == 200 and "<h1" in page.text, path
        assert path in web.PUBLIC_INDEX_ROUTES
        assert path in client.get("/").text            # linked from the home page's guides
        assert path in client.get("/llms.txt").text    # and described for AI assistants
    guide = web.SEARCH_GUIDES["taekwondo-fight-analysis"]
    text = " ".join([guide["intro"], *(section["body"] for section in guide["sections"])]).lower()
    for item in sport_unobserved("taekwondo"):
        words = [word for word in item.lower().replace(",", " ").split() if len(word) > 4]
        assert any(word in text for word in words), item
    sparring = web.SEARCH_GUIDES["ai-sparring-analysis"]
    assert f"{web.SETTINGS.saved_video_retention_days} days" in sparring["sections"][3]["body"]


def test_one_page_per_drill_with_the_reports_own_steps():
    # Owner, 2026-11-29: a page per drill, from core/drills.py so a page and a report agree.
    from core.drills import DRILL_STEPS

    client = BrowserClient(web.app)
    # A page for every pose drill; the movement-finding drills added on
    # 2026-11-30 have steps on the report but no guide page yet.
    from core.coaching import POSE_DIMENSIONS

    assert {row[3] for row in POSE_DIMENSIONS} <= {spec[0] for spec in web.DRILL_PAGES.values()} <= set(DRILL_STEPS)
    for slug, spec in web.DRILL_PAGES.items():
        page = client.get(f"/{slug}")
        assert page.status_code == 200, slug
        assert f"/{slug}" in web.PUBLIC_INDEX_ROUTES
        first_step = DRILL_STEPS[spec[0]]["steps"][0][1]
        assert first_step.split(".")[0].replace("'", "&#39;") in page.text, slug
        assert f"/{slug}" in client.get("/llms.txt").text
    guard = web.SEARCH_GUIDES["keep-your-guard-up-drill"]["faqs"][0]["answer"]
    assert "taekwondo" in guard and "never gives the guard drill there" in guard
