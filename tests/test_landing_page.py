"""The GitHub Pages landing page, docs/index.html, at the public site's root."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "index.html"
REPO = "https://github.com/mqf20/hazard-table"


def _links(html: str) -> list[str]:
    return re.findall(r'(?:href|src)="([^"]+)"', html)


def test_the_landing_page_ships():
    allowlist = (ROOT / "public-release" / "allowlist.txt").read_text().splitlines()
    assert "docs/index.html" in allowlist


def test_the_landing_page_links_to_the_slides_the_summary_and_the_repo():
    links = _links(PAGE.read_text())
    assert "slides/" in links
    assert f"{REPO}/blob/main/docs/report-summary/README.md" in links
    assert REPO in links


def test_every_local_link_on_the_landing_page_exists():
    # Pages serves docs/ as the site's root, so local links resolve from there.
    local = [link for link in _links(PAGE.read_text()) if "://" not in link]
    assert local
    for link in local:
        target = PAGE.parent / link
        if link.endswith("/"):
            target = target / "index.html"
        assert target.exists(), link


def test_the_landing_page_loops_both_defer_to_trusted_clips():
    html = PAGE.read_text()
    video = re.search(r"<video[^>]*>", html)
    assert video
    for attribute in ("autoplay", "muted", "loop", "playsinline"):
        assert attribute in video.group(0)
    assert 'src="media/demo_defer.mp4"' in video.group(0)
