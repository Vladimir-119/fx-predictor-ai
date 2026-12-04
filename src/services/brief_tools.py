"""Разрешённые инструменты агента; аргументы и исходящие адреса ограничены сервером."""

import asyncio
import json
from xml.etree import ElementTree

import asyncpg
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.services import brief_news, brief_sources
from src.services.brief_models import Bank, Publication, Quote, ToolActivity


class RateQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    quotes: list[Quote] = Field(default_factory=list, max_length=4)


class BankQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    bank: Bank
    topic: brief_sources.Topic
    historical: bool = False


TOOL_MODELS = {
    "get_exchange_rates": RateQuery,
    "search_central_bank_publications": BankQuery,
    "search_market_news": brief_news.NewsQuery,
}
TOOL_DESCRIPTIONS = {
    "get_exchange_rates": (
        "Read the terminal's latest ECB reference rates, previous publication date and changes. "
        "Values are quote-currency units per 1 USD, daily reference observations, NOT live prices. "
        "An empty quotes list returns EUR, JPY, GBP and CNY."
    ),
    "search_central_bank_publications": (
        "Read dated official publications from ECB, Fed, BoE, BoJ or PBoC. "
        "rates/monetary_policy returns policy decisions; other topics use recent RSS for ECB/Fed. "
        "BoE/BoJ cover policy decisions; PBoC covers loan prime rates (LPR), not a policy-rate "
        "equivalent. historical=true also retrieves the previous BoJ decision to compare levels."
    ),
    "search_market_news": (
        "Search public financial news using short public keyword terms, preferably English. "
        "Returns recent dated headlines and RSS excerpts from supported financial publishers. "
        "Use for why a currency moved, reported market drivers and policy effects. "
        "These are search excerpts, NOT full articles. No personal data or secrets in queries."
    ),
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": TOOL_DESCRIPTIONS[name],
            "parameters": model.model_json_schema(),
        },
    }
    for name, model in TOOL_MODELS.items()
]


class ToolContext:
    def __init__(self, client: httpx.AsyncClient, pool: asyncpg.Pool | None) -> None:
        self.client = client
        self.pool = pool
        self.sources: list[Publication] = []
        self.activity: list[ToolActivity] = []
        self.cache: dict[tuple[str, str], asyncio.Task[dict]] = {}

    def evidence(self, material: list[tuple[Publication, str]]) -> list[dict]:
        documents = []
        for source, text in material:
            if source not in self.sources:
                if len(self.sources) >= 8:
                    break
                self.sources.append(source)
            documents.append(
                {
                    "ref": self.sources.index(source) + 1,
                    **source.model_dump(mode="json"),
                    "excerpt": text[:2800],
                    "coverage": "search_excerpt"
                    if source.kind == "news"
                    else "publication_excerpt",
                }
            )
        return documents

    async def execute(self, name: str, arguments: str) -> dict:
        query = ""
        try:
            model = TOOL_MODELS[name].model_validate_json(arguments)
            query = json.dumps(model.model_dump(), ensure_ascii=False)
        except (KeyError, ValueError, ValidationError):
            self.activity.append(ToolActivity(tool=name[:80], query="", status="invalid"))
            return {"error": "Unknown tool or invalid arguments. Use the supplied tool schema."}
        cache_key = (name, query)
        if cache_key not in self.cache:
            self.cache[cache_key] = asyncio.create_task(self.execute_validated(name, model, query))
        return await self.cache[cache_key]

    async def execute_validated(
        self, name: str, model: RateQuery | BankQuery | brief_news.NewsQuery, query: str
    ) -> dict:
        try:
            result = await self.run(model)
        except (httpx.HTTPError, ElementTree.ParseError, ValueError, OSError, TimeoutError):
            result = {"error": "Source unavailable. Do not infer missing data; try another source."}
        status = (
            "unavailable" if "error" in result else "ok" if result.get("documents") else "empty"
        )
        self.activity.append(
            ToolActivity(
                tool=name, query=query, status=status, sources=len(result.get("documents", []))
            )
        )
        return result

    async def run(self, query: RateQuery | BankQuery | brief_news.NewsQuery) -> dict:
        if isinstance(query, RateQuery):
            snapshot = await brief_sources.market_snapshot(self.pool, query.quotes)
            if snapshot is None:
                return {"error": "No reference rates are available in the terminal database."}
            data = snapshot.model_dump(mode="json", exclude={"source", "today"})
            data["observation_date"] = snapshot.source.date.isoformat()
            data["quotes"] = [
                {
                    "pair": f"USD/{rate.quote}",
                    "base_amount": 1,
                    "unit": f"{rate.quote} per 1 USD",
                    **rate.model_dump(mode="json"),
                }
                for rate in snapshot.quotes
            ]
            return {
                "documents": self.evidence([(snapshot.source, "ECB daily reference rates")]),
                "rates": data,
            }
        if isinstance(query, BankQuery):
            material = await brief_sources.bank_material(
                self.client, query.bank, query.topic, historical=query.historical
            )
        else:
            material = await brief_news.search_market_news(self.client, query)
        return {"documents": self.evidence(material)}
