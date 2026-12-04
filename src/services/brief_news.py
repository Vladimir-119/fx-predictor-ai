"""Поиск новостей: датированные заголовки и выдержки, без обхода paywall."""

from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from html import unescape
from typing import Annotated
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree

import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.services.brief_models import Publication
from src.services.rates import EcbTreeBuilder

NEWS_ENDPOINT = "https://www.bing.com/news/search"


class NewsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=140)]
    days: int = Field(default=7, ge=1, le=30)


def parse_news(content: bytes, earliest: date, today: date) -> list[tuple[Publication, str]]:
    root = ElementTree.fromstring(content, parser=ElementTree.XMLParser(target=EcbTreeBuilder()))
    results = []
    seen = set()
    for item in root.findall("./channel/item"):
        fields = {child.tag.rsplit("}", 1)[-1]: child.text or "" for child in item}
        link = fields.get("link", "").strip()
        parts = urlsplit(link)
        # Decode the search engine redirect; never fetch a model-supplied URL.
        if parts.hostname == "www.bing.com":
            link = parse_qs(parts.query).get("url", [""])[0]
        try:
            day = parsedate_to_datetime(fields.get("pubDate", "")).date()
            publication = Publication(
                kind="news",
                publisher=fields.get("Source", ""),
                title=fields.get("title", "").strip(),
                date=day,
                url=link,
            )
        except (TypeError, ValueError):
            continue
        if not earliest <= day <= today or link in seen:
            continue
        seen.add(link)
        # RSS excerpts are evidence of reporting, not a full article or proof of causation.
        snippet = " ".join(unescape(fields.get("description", "")).split())[:700]
        results.append((publication, snippet))
        if len(results) == 4:
            break
    return results


async def search_market_news(
    client: httpx.AsyncClient, query: NewsQuery
) -> list[tuple[Publication, str]]:
    response = await client.get(
        NEWS_ENDPOINT,
        params={"q": query.query, "format": "rss", "mkt": "en-US", "sortby": "date"},
        timeout=8,
    )
    response.raise_for_status()
    today = datetime.now(UTC).date()
    return parse_news(response.content, today - timedelta(days=query.days), today)
