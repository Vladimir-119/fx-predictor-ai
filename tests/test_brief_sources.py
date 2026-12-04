"""Официальные источники: даты, домены, PDF-ограничения и отказ при отсутствии данных."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from src.schemas import DisplayRate, RatesResponse
from src.services import brief_news, brief_tools
from src.services import brief_sources as sources

TEXT = (
    "The central bank kept its interest rates unchanged and continues to monitor "
    "inflation and economic growth."
)


def respond(request):
    url = str(request.url)
    if url == sources.POLICY_PAGES[0][1]:
        return httpx.Response(
            200,
            text="""<a href="/press/pr/date/2026/html/ecb.mp261029~abcdef.en.html">Decision</a>
            <a href="/press/pr/date/2099/html/ecb.mp990101~abcdef.en.html">Future</a>""",
        )
    if url == sources.BOE_INDEX:
        return httpx.Response(
            200,
            text="""<a href="/monetary-policy-summary-and-minutes/2026/november-2026">Decision</a>
            <a href="/monetary-policy-summary-and-minutes/2099/january-2099">Future</a>""",
        )
    if "bankofengland" in url:
        return httpx.Response(200, text=f"Published on 05 November 2026<p>{TEXT}</p>")
    if url == sources.BOJ_CALENDAR:
        return httpx.Response(
            200,
            text="""<a href="/en/mopo/mpmdeci/mpr_2026/k261030a.pdf">Latest</a>
            <a href="/en/mopo/mpmdeci/mpr_2026/k260918a.pdf">Previous</a>
            <a href="/en/mopo/mpmdeci/mpr_2099/k990101a.pdf">Future</a>""",
        )
    if url.endswith(".pdf"):
        return httpx.Response(200, content=b"test pdf bytes")
    if "feeds/press_monetary" in url:
        return httpx.Response(
            200,
            text="""<rss><channel>
            <item><title>Inflation outlook</title><link>https://www.federalreserve.gov/inflation</link>
            <pubDate>Fri, 20 Nov 2026 10:00:00 GMT</pubDate></item>
            <item><title>Bad date</title><link>https://www.federalreserve.gov/bad</link><pubDate>bad</pubDate></item>
            <item><title>External</title><link>https://evil.org/</link><pubDate>2026-11-20</pubDate></item>
            <item><title>Future</title><link>https://www.federalreserve.gov/future</link><pubDate>2099-01-01</pubDate></item>
            <item><title>Missing</title></item></channel></rss>""",
        )
    return httpx.Response(200, text=f"<div>Navigation</div><p>Short</p><p>{TEXT}</p>")


@pytest.mark.parametrize(
    "bank,topic,historical",
    [
        ("ECB", "rates", False),
        ("Fed", "inflation", False),
        ("BoE", "rates", False),
        ("BoJ", "rates", True),
    ],
)
async def test_official_adapters_return_publications_not_future_links(
    bank, topic, historical, monkeypatch
):
    monkeypatch.setattr(
        sources,
        "PdfReader",
        lambda content: SimpleNamespace(pages=[SimpleNamespace(extract_text=lambda: TEXT)]),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        documents = await sources.bank_material(client, bank, topic, historical=historical)
    assert documents and all(publication.publisher == bank for publication, _ in documents)
    assert all(text == TEXT for _, text in documents)
    assert all(publication.date.year == 2026 for publication, _ in documents)
    if bank == "BoJ":
        assert [publication.date for publication, _ in documents] == [
            date(2026, 10, 30),
            date(2026, 9, 18),
        ]


@pytest.mark.parametrize(
    "bank,topic", [("BoE", "rates"), ("Fed", "inflation"), ("ECB", "rates"), ("PBoC", "growth")]
)
async def test_missing_official_evidence_is_an_error(bank, topic):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, text="<rss><channel/></rss>")
        )
    ) as client:
        with pytest.raises(ValueError):
            await sources.bank_material(client, bank, topic)


async def test_boj_stream_size_and_invalid_pdf_are_rejected(monkeypatch):
    publication = sources.Publication(
        publisher="BoJ",
        title="Policy",
        date=date(2026, 10, 30),
        url="https://www.boj.or.jp/policy.pdf",
    )
    monkeypatch.setattr(sources, "MAX_POLICY_PDF_BYTES", 10)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"a" * 11))
    ) as client:
        with pytest.raises(ValueError, match="size limit"):
            await sources.boj_text(client, publication)
    monkeypatch.setattr(sources, "MAX_POLICY_PDF_BYTES", 100)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"not a PDF"))
    ) as client:
        with pytest.raises(ValueError, match="could not be read"):
            await sources.boj_text(client, publication)


async def test_rates_tool_returns_explicit_units_and_observation_date(monkeypatch):
    published = RatesResponse(
        rate_date=date(2026, 10, 7),
        previous_date=date(2026, 10, 6),
        stale=False,
        rates=[DisplayRate(quote="EUR", value=0.8, change_pct=1)],
    )
    monkeypatch.setattr(sources.rates, "latest_rates", AsyncMock(return_value=published))
    async with httpx.AsyncClient() as client:
        context = brief_tools.ToolContext(client, object())
        result = await context.execute("get_exchange_rates", '{"quotes":["EUR"]}')
    quote = result["rates"]["quotes"][0]
    assert quote["pair"] == "USD/EUR" and quote["unit"] == "EUR per 1 USD"
    assert quote["value"] == 0.8 and result["rates"]["observation_date"] == "2026-10-07"
    assert "today" not in result["rates"]
    assert await sources.market_snapshot(object(), ["JPY"]) is None
    monkeypatch.setattr(sources.rates, "latest_rates", AsyncMock(side_effect=OSError))
    assert await sources.market_snapshot(object(), []) is None


async def test_news_tool_has_bounded_search_and_source_metadata(monkeypatch):
    def news(request):
        assert request.url.params["q"] == "USD JPY"
        return httpx.Response(
            200,
            text="""<rss xmlns:n="urn:news"><channel><item>
            <title>Yen changes</title><n:Source>Reuters</n:Source><link>https://www.reuters.com/yen</link>
            <pubDate>bad</pubDate></item></channel></rss>""",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(news)) as client:
        assert (
            await brief_news.search_market_news(client, brief_news.NewsQuery(query="USD JPY")) == []
        )
        context = brief_tools.ToolContext(client, None)
        assert await context.execute("search_market_news", '{"query":"USD JPY"}') == {
            "documents": []
        }
