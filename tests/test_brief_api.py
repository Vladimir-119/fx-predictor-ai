"""Официальные источники, бюджет шлюза и отдельное сохранение Market Brief."""

from datetime import date
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from src.services import brief, brief_budget, brief_sources


async def test_policy_lookup_chooses_latest_official_statement():
    html = """
        <a href="/newsevents/pressreleases/monetary20251029a.htm">Previous</a>
        <a href="/newsevents/pressreleases/monetary20251210b.htm">Implementation note</a>
        <a href="https://example.org/newsevents/pressreleases/monetary20251211a.htm">External</a>
        <a href="/newsevents/pressreleases/monetary20251210a.htm">Latest</a>
    """
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=html))
    async with httpx.AsyncClient(transport=transport) as client:
        result = await brief_sources.latest_policy_decision(client, *brief_sources.POLICY_PAGES[1])
    assert result.date == date(2025, 12, 10)
    assert result.url.endswith("monetary20251210a.htm")


def test_gateway_budget_counts_concurrency_requests_and_tokens(monkeypatch):
    now = 0.0
    monkeypatch.setattr(brief_budget, "monotonic", lambda: now)
    limiter = brief_budget.GatewayBudget()
    with limiter.reserve(45_000), limiter.reserve(45_000):
        with pytest.raises(brief_budget.BriefBusyError), limiter.reserve(1):
            pytest.fail("A third concurrent request was accepted")
    now = 2.0
    with pytest.raises(brief_budget.BriefBusyError), limiter.reserve(10_001):
        pytest.fail("The token limit was exceeded")
    now = 61.0
    for _ in range(10):
        with limiter.reserve(100), limiter.reserve(100):
            pass
        now += 1
    with pytest.raises(brief_budget.BriefBusyError), limiter.reserve(100):
        pytest.fail("The per-minute request limit was exceeded")


async def test_china_rates_are_labeled_as_lpr():
    notice = "/zhengcehuobisi/125207/125213/125440/3876551/2026112008255480718/index.html"

    def respond(request):
        if str(request.url) == brief_sources.LPR_INDEX:
            return httpx.Response(200, text=f'<a href="{notice}">LPR notice</a>')
        assert request.url.path == notice
        return httpx.Response(200, text="<p>1年期LPR为3.0%，5年期以上LPR为3.5%。</p>")

    transport = httpx.MockTransport(respond)
    async with httpx.AsyncClient(transport=transport) as client:
        publication, text = await brief_sources.lpr_material(client)
    assert publication.publisher == "PBoC"
    assert publication.date == date(2026, 11, 20)
    assert publication.url == f"https://www.pbc.gov.cn{notice}"
    assert "loan prime rate (LPR)" in text
    assert "3.50% for over five years" in text


async def test_brief_generation_and_save_are_separate(client, application, monkeypatch, pool):
    api = "/api/v1/market-brief"
    question = {"question": "What did the ECB say about rates?"}
    assert (await client.post(api, json=question)).status_code == 503

    draft = brief.Brief(
        id=uuid4(),
        **question,
        summary="The ECB released a policy decision. [1]",
        sources=[
            brief.Publication(
                publisher="ECB",
                title="Monetary policy decisions",
                url="https://www.ecb.europa.eu/example",
                date=date(2026, 10, 1),
            )
        ],
    )
    settings = application.state.settings
    application.state.settings = settings.model_copy(
        update={"brief_llm_api_key": type(settings.brief_llm_api_key)("test-key")}
    )
    monkeypatch.setattr(brief, "generate", AsyncMock(return_value=draft))
    generated = await client.post(api, json=question)
    assert generated.status_code == 200
    pool.execute.assert_not_awaited()
    saved = await client.post(f"{api}/saved", json=generated.json())
    assert saved.status_code == 201
    assert saved.json() == {"id": str(draft.id)}
    pool.execute.assert_awaited_once()
