"""Visible to search engines and AI assistants (owner, 2026-12-03)."""

from __future__ import annotations

import json
import re

import pytest

import app.main as web
from browser_client import BrowserClient


@pytest.fixture(autouse=True)
def _live_address():
    """Canonical links, the sitemap and site-wide data need the public address, as on warrioriq.eu."""
    original = web.SETTINGS.public_base_url
    object.__setattr__(web.SETTINGS, "public_base_url", "https://warrioriq.eu")
    try:
        yield
    finally:
        object.__setattr__(web.SETTINGS, "public_base_url", original)

NEW_GUIDES = ("/how-to-analyse-a-fight-video", "/how-fights-are-scored")


def _structured(page: str) -> list[dict]:
    items = []
    for block in re.findall(r'application/ld\+json">(.*?)</script>', page, re.S):
        data = json.loads(block)                       # every block must be valid JSON
        items += data.get("@graph") or [data]
    return items


def test_the_new_guides_are_public_linked_and_described():
    client = BrowserClient(web.app)
    home, sitemap, llms = client.get("/").text, client.get("/sitemap.xml").text, client.get("/llms.txt").text
    for path in NEW_GUIDES:
        page = client.get(path)
        assert page.status_code == 200 and "<h1" in page.text, path
        assert path in web.PUBLIC_INDEX_ROUTES and path in sitemap and path in llms and path in home
        assert len(" ".join(s["body"] for s in web.SEARCH_GUIDES[path.strip("/")]["sections"]).split()) > 200


def test_every_guide_answers_the_common_questions_from_the_live_settings():
    client = BrowserClient(web.app)
    common = web.common_guide_faqs()
    assert f"{web.SETTINGS.saved_video_retention_days} days" in common[1]["answer"]
    assert "Starter plan" in common[0]["answer"]
    for slug in web.SEARCH_GUIDES:
        page = client.get(f"/{slug}").text
        types = {item["@type"] for item in _structured(page)}
        assert {"Article", "BreadcrumbList", "FAQPage", "Organization", "SoftwareApplication"} <= types, slug
        faq = next(item for item in _structured(page) if item["@type"] == "FAQPage")
        names = [q["name"] for q in faq["mainEntity"]]
        assert "How much does WarriorIQ cost?" in names and len(names) == len(set(names)), slug


def test_the_home_page_has_faq_data_matching_its_questions():
    page = BrowserClient(web.app).get("/").text
    faq = next(item for item in _structured(page) if item["@type"] == "FAQPage")
    for question in faq["mainEntity"]:
        assert f"<summary>{question['name']}</summary>" in page
    app = next(item for item in _structured(page) if item["@type"] == "SoftwareApplication")
    assert app["offers"]["price"] == "0"


def test_the_movement_drills_have_pages_from_the_reports_own_steps_and_lines():
    from core.coaching import CIRCLING_LINE, PACE_FADE_LINE
    from core.drills import DRILL_STEPS, LEVEL_ROUNDS

    client = BrowserClient(web.app)
    llms = client.get("/llms.txt").text
    for slug, spec in web.MOVEMENT_DRILL_PAGES.items():
        page = client.get(f"/{slug}")
        assert page.status_code == 200 and f"/{slug}" in web.PUBLIC_INDEX_ROUTES and f"/{slug}" in llms
        first_step = DRILL_STEPS[spec[0]]["steps"][0][1]
        assert first_step.split(".")[0].replace("'", "&#39;") in page.text, slug
        assert LEVEL_ROUNDS[spec[0]]["Sharpen"].split(":")[0] in page.text
    assert f"{abs(PACE_FADE_LINE)}%" in web.SEARCH_GUIDES["fight-pace-drill"]["intro"]
    assert f"{CIRCLING_LINE * 100:.0f}%" in web.SEARCH_GUIDES["cut-angles-drill"]["intro"]
