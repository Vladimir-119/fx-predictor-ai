"""Чтение официальных источников пяти центральных банков."""

import asyncio
import re
from datetime import UTC, date, datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from io import BytesIO
from typing import Literal
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import asyncpg
import httpx
from pydantic import BaseModel
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.schemas import DisplayRate
from src.services import rates
from src.services.brief_models import Bank, Publication, Quote

FEEDS = (
    ("ECB", "https://www.ecb.europa.eu/rss/press.html", "www.ecb.europa.eu"),
    ("Fed", "https://www.federalreserve.gov/feeds/press_monetary.xml", "www.federalreserve.gov"),
)
POLICY_PAGES = (
    (
        "ECB",
        "https://www.ecb.europa.eu/press/press_conference/html/index.en.html",
        re.compile(r"/(20\d{2})/html/ecb\.mp\d{2}(\d{4})~[a-f0-9]+\.en\.html$"),
        "Monetary policy decisions",
    ),
    (
        "Fed",
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
        re.compile(r"/newsevents/pressreleases/monetary(20\d{2})(\d{4})a\.htm$"),
        "Federal Reserve issues FOMC statement",
    ),
)
BOE_INDEX = "https://www.bankofengland.co.uk/news/latest-and-upcoming"
BOE_MINUTES_PATH = re.compile(r"/monetary-policy-summary-and-minutes/20\d{2}/([a-z]+-20\d{2})/?$")
BOJ_CALENDAR = "https://www.boj.or.jp/en/mopo/mpmsche_minu/"
BOJ_DECISION_PATH = re.compile(r"/mpmdeci/mpr_(20\d{2})/k\d{2}(\d{4})[a-z]\.pdf$")
LPR_INDEX = "https://www.pbc.gov.cn/zhengcehuobisi/125207/125213/125440/index.html"
LPR_NOTICE_PATH = re.compile(r"/125440/3876551/(20\d{2})(\d{4})\d+/index\.html$")
LPR_VALUES = re.compile(
    r"1\s*年期\s*LPR\s*为\s*(\d+(?:\.\d+)?)\s*%.*?"
    r"5\s*年期以上\s*LPR\s*为\s*(\d+(?:\.\d+)?)\s*%",
    re.DOTALL,
)
PUBLICATION_HEADERS = {
    "User-Agent": "fx-predictor-ai/0.5 Market Brief",
    "Accept": "text/html, application/json, application/xml, application/rss+xml, application/pdf",
}
MAX_POLICY_PDF_BYTES = 2 * 1024 * 1024
Topic = Literal["rates", "inflation", "growth", "fx_markets", "monetary_policy"]
QUOTES = ("EUR", "JPY", "GBP", "CNY")
ECB_REFERENCE_RATES = (
    "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/"
    "euro_reference_exchange_rates/html/index.en.html"
)
TOPIC_FOCUS: dict[Topic, str] = {
    "rates": "The latest interest-rate decisions and reported benchmarks",
    "inflation": "Recent inflation developments, outlook and central-bank targets",
    "growth": "Recent economic activity, growth and employment outlook",
    "fx_markets": "Recent exchange-rate or financial-market developments and reported drivers",
    "monetary_policy": "Recent monetary policy decisions, measures and stated rationale",
}


class MarketSnapshot(BaseModel):
    source: Publication
    previous_date: date | None
    today: date
    stale: bool
    quotes: list[DisplayRate]


class Paragraphs(HTMLParser):
    """Собрать текст абзацев без HTML-разметки."""

    def __init__(self) -> None:
        super().__init__()
        self.paragraphs: list[str] = []
        self.parts: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "p":
            self.parts = []

    def handle_data(self, data: str) -> None:
        if self.parts is not None:
            self.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "p" and self.parts is not None:
            text = " ".join("".join(self.parts).split())
            if len(text) >= 70:
                self.paragraphs.append(text)
            self.parts = None


class DecisionLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a" and (href := dict(attrs).get("href")):
            self.links.append(href)


async def official_links(client: httpx.AsyncClient, page: str) -> list[str]:
    response = await client.get(page)
    response.raise_for_status()
    parser = DecisionLinks()
    parser.feed(response.text)
    links = []
    for link in parser.links:
        url = urljoin(page, link)
        parts = urlsplit(url)
        if parts.scheme == "https" and parts.netloc == urlsplit(page).netloc:
            links.append(url)
    return list(dict.fromkeys(links))


async def latest_policy_decision(
    client: httpx.AsyncClient,
    publisher: Bank,
    page: str,
    pattern: re.Pattern[str],
    title: str,
) -> Publication:
    return (await policy_decisions(client, publisher, page, pattern, title, limit=1))[0]


async def policy_decisions(
    client: httpx.AsyncClient,
    publisher: Bank,
    page: str,
    pattern: re.Pattern[str],
    title: str,
    *,
    limit: int,
) -> list[Publication]:
    candidates = []
    today = datetime.now(UTC).date()
    for url in await official_links(client, page):
        if match := pattern.search(urlsplit(url).path):
            published = date.fromisoformat("".join(match.groups()))
            if published <= today:
                candidates.append(
                    Publication(publisher=publisher, title=title, date=published, url=url)
                )
    if not candidates:
        raise ValueError(f"{publisher} lists no published policy decision")
    return sorted(candidates, key=lambda publication: publication.date, reverse=True)[:limit]


def parse_date(value: str) -> date:
    if re.match(r"^\d{4}-\d{2}-\d{2}", value):
        return date.fromisoformat(value[:10])
    return parsedate_to_datetime(value).date()


async def select_publications(
    client: httpx.AsyncClient, question: str, publisher: Literal["ECB", "Fed"], feed: str, host: str
) -> list[Publication]:
    response = await client.get(feed)
    response.raise_for_status()
    root = ElementTree.fromstring(
        response.content, parser=ElementTree.XMLParser(target=rates.EcbTreeBuilder())
    )
    terms = set(re.findall(r"[^\W\d_]{4,}", question.lower()))
    candidates = []
    seen = set()
    for item in root.iter():
        if item.tag.rsplit("}", 1)[-1] != "item":
            continue
        fields = {child.tag.rsplit("}", 1)[-1]: child.text or "" for child in item}
        title = fields.get("title", "").strip()
        link = urljoin(feed, fields.get("link", "")).replace("http://", "https://", 1)
        published = fields.get("pubDate") or fields.get("date")
        if not title or not fields.get("link") or not published or link in seen:
            continue
        if urlsplit(link).netloc != host:
            continue
        try:
            day = parse_date(published.strip())
        except ValueError:
            continue
        if day > datetime.now(UTC).date():
            continue
        seen.add(link)
        content = f"{title} {fields.get('description', '')}".lower()
        score = sum(term in content for term in terms)
        candidates.append(
            (score, Publication(publisher=publisher, title=title, date=day, url=link))
        )
    candidates.sort(key=lambda result: (result[0], result[1].date), reverse=True)
    if not candidates:
        raise ValueError(f"{publisher} feed contains no dated publications")
    return [publication for _, publication in candidates[:2]]


async def article_text(client: httpx.AsyncClient, publication: Publication) -> str:
    response = await client.get(publication.url)
    response.raise_for_status()
    return html_passages(response.text)


def html_passages(html: str) -> str:
    parser = Paragraphs()
    parser.feed(html)
    return "\n".join(parser.paragraphs)[:3500]


async def boe_material(client: httpx.AsyncClient) -> tuple[Publication, str]:
    today = datetime.now(UTC).date()
    candidates = []
    for url in await official_links(client, BOE_INDEX):
        if match := BOE_MINUTES_PATH.fullmatch(urlsplit(url).path):
            month = datetime.strptime(match[1], "%B-%Y").date()
            if month <= today:
                candidates.append((month, url))
    for _, url in sorted(candidates, reverse=True):
        response = await client.get(url)
        response.raise_for_status()
        published = re.search(r"Published on\s+(\d{1,2} [A-Za-z]+ \d{4})", response.text)
        if published:
            day = datetime.strptime(published[1], "%d %B %Y").date()
            if day <= today:
                publication = Publication(
                    publisher="BoE", title="Monetary Policy Summary and Minutes", date=day, url=url
                )
                return publication, html_passages(response.text)
    raise ValueError("Bank of England lists no published decision")


def pdf_passages(content: bytes) -> str:
    reader = PdfReader(BytesIO(content))
    text = "\n".join((page.extract_text() or "") for page in reader.pages[:2])
    paragraphs = re.split(r"\n\s*\n|\n(?=\s*(?:\d+\.|\(\d+\))\s)", text)
    return "\n".join(" ".join(paragraph.split()) for paragraph in paragraphs)[:3500]


async def boj_text(client: httpx.AsyncClient, publication: Publication) -> str:
    content = bytearray()
    async with client.stream("GET", publication.url) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            if len(content) + len(chunk) > MAX_POLICY_PDF_BYTES:
                raise ValueError("Bank of Japan policy PDF exceeds the size limit")
            content.extend(chunk)
    try:
        return await asyncio.to_thread(pdf_passages, bytes(content))
    except PdfReadError as exc:
        raise ValueError("Bank of Japan policy PDF could not be read") from exc


async def lpr_material(client: httpx.AsyncClient) -> tuple[Publication, str]:
    publication = await latest_policy_decision(
        client, "PBoC", LPR_INDEX, LPR_NOTICE_PATH, "Loan Prime Rate published by NIFC"
    )
    response = await client.get(publication.url)
    response.raise_for_status()
    text = unescape(re.sub(r"<[^>]*>", "", response.text))
    values = LPR_VALUES.search(text)
    if not values:
        raise ValueError("The PBoC release did not contain both LPR tenors")
    one_year, five_year = (Decimal(value) for value in values.groups())
    if not all(0 <= rate <= 100 for rate in (one_year, five_year)):
        raise ValueError("The PBoC release contained invalid LPR values")
    return (
        publication,
        f"China's loan prime rate (LPR), published by NIFC on {publication.date}, was "
        f"{one_year:.2f}% for one year and {five_year:.2f}% for over five years.",
    )


async def bank_material(
    client: httpx.AsyncClient, bank: Bank, topic: Topic, *, historical: bool = False
) -> list[tuple[Publication, str]]:
    if bank == "BoE":
        return [await boe_material(client)]
    if bank == "BoJ":
        publications = await policy_decisions(
            client,
            bank,
            BOJ_CALENDAR,
            BOJ_DECISION_PATH,
            "Statement on Monetary Policy",
            limit=2 if historical else 1,
        )
        texts = await asyncio.gather(
            *(boj_text(client, publication) for publication in publications)
        )
        return list(zip(publications, texts, strict=True))
    if bank == "PBoC":
        if topic not in {"rates", "monetary_policy"}:
            raise ValueError("The China source covers LPR")
        return [await lpr_material(client)]
    if topic in {"rates", "monetary_policy"}:
        page = next(page for page in POLICY_PAGES if page[0] == bank)
        publications = [await latest_policy_decision(client, *page)]
    else:
        feed = next(feed for feed in FEEDS if feed[0] == bank)
        publications = await select_publications(client, TOPIC_FOCUS[topic], *feed)
    texts = await asyncio.gather(
        *(article_text(client, publication) for publication in publications)
    )
    return list(zip(publications, texts, strict=True))


async def market_snapshot(pool: asyncpg.Pool | None, quotes: list[Quote]) -> MarketSnapshot | None:
    if pool is None:
        return None
    now = datetime.now(UTC)
    try:
        published = await rates.latest_rates(pool, now)
    except (asyncpg.PostgresError, OSError, TimeoutError, ValueError):
        return None
    selected = [rate for rate in published.rates if rate.quote in (quotes or QUOTES)]
    if not selected:
        return None
    return MarketSnapshot(
        source=Publication(
            publisher="ECB",
            title="ECB euro foreign exchange reference rates",
            date=published.rate_date,
            url=ECB_REFERENCE_RATES,
        ),
        today=now.astimezone(ZoneInfo("Europe/Berlin")).date(),
        previous_date=published.previous_date,
        stale=published.stale,
        quotes=selected,
    )
