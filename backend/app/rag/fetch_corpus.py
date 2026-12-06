"""Download the Wikivoyage articles (CC BY-SA) for the 10 supported destinations.

Uses the MediaWiki plain-text extract API so templates (district lists, marker
listings, "see also" notes) are rendered into readable text with section
headings preserved. Produces a static JSON corpus bundled with the image.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

import httpx

API = "https://en.wikivoyage.org/w/api.php"
USER_AGENT = (
    "HolidayPlanningService/1.0 (educational project; "
    "contact: student@example.com)"
)

DESTINATIONS = [
    "Paris",
    "Rome",
    "Barcelona",
    "London",
    "New York City",
    "Tokyo",
    "Bangkok",
    "Dubai",
    "Sydney",
    "Cairo",
]

HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.MULTILINE)


def split_sections(text: str) -> list[dict]:
    matches = list(HEADING_RE.finditer(text))
    sections: list[dict] = []

    lead = text[: matches[0].start()] if matches else text
    if lead.strip():
        sections.append({"heading": "", "text": lead.strip()})

    for idx, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append({"heading": heading, "text": body})
    return sections


def fetch_article(title: str, client: httpx.Client) -> dict:
    resp = client.get(
        API,
        params={
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "titles": title,
            "format": "json",
            "formatversion": "2",
        },
        headers={"User-Agent": USER_AGENT},
        timeout=60,
    )
    resp.raise_for_status()
    pages = resp.json()["query"]["pages"]
    extract = pages[0].get("extract", "")
    return {
        "destination": title,
        "url": f"https://en.wikivoyage.org/wiki/{title.replace(' ', '_')}",
        "sections": split_sections(extract),
    }


def main() -> None:
    out_path = os.path.join(os.path.dirname(__file__), "data", "corpus.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    corpus = []
    with httpx.Client(follow_redirects=True) as client:
        for title in DESTINATIONS:
            print(f"fetching {title} ...", file=sys.stderr)
            corpus.append(fetch_article(title, client))
            time.sleep(0.3)

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(corpus, fh, ensure_ascii=False, indent=2)
    print(f"wrote {out_path} ({len(corpus)} destinations)", file=sys.stderr)


if __name__ == "__main__":
    main()
