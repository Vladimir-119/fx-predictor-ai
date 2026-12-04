"""Контракты ответов агента и проверяемых сервером источников."""

from datetime import date
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Bank = Literal["ECB", "Fed", "BoE", "BoJ", "PBoC"]
Quote = Literal["EUR", "JPY", "GBP", "CNY"]
BANK_HOSTS = {
    "ECB": "www.ecb.europa.eu",
    "Fed": "www.federalreserve.gov",
    "BoE": "www.bankofengland.co.uk",
    "BoJ": "www.boj.or.jp",
    "PBoC": "www.pbc.gov.cn",
}
NEWS_HOSTS = {
    "apnews.com",
    "bbc.com",
    "bloomberg.com",
    "cnbc.com",
    "ft.com",
    "fxstreet.com",
    "marketwatch.com",
    "nikkei.com",
    "reuters.com",
    "wsj.com",
    "finance.yahoo.com",
}
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


def allowed_news_host(host: str) -> bool:
    return any(host == domain or host.endswith(f".{domain}") for domain in NEWS_HOSTS)


class Publication(BaseModel):
    kind: Literal["official", "news"] = "official"
    publisher: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=1, max_length=500)
    date: date
    url: str = Field(max_length=1500)

    @model_validator(mode="after")
    def trusted_url(self) -> Self:
        parts = urlsplit(self.url)
        allowed = (
            parts.netloc == BANK_HOSTS.get(self.publisher)
            if self.kind == "official"
            else allowed_news_host(parts.netloc)
        )
        if parts.scheme != "https" or not allowed:
            raise ValueError("An HTTPS URL from a supported publisher is required")
        return self


class BriefQuestion(BaseModel):
    question: Question


class BriefSection(BaseModel):
    title: str
    lines: list[str]


class ToolActivity(BaseModel):
    tool: str
    query: str
    status: Literal["ok", "empty", "unavailable", "invalid"]
    sources: int = 0


class Brief(BriefQuestion):
    id: UUID
    status: Literal["answer", "clarification", "out_of_scope"] = "answer"
    summary: str = Field(min_length=1, max_length=10000)
    sources: list[Publication] = Field(default_factory=list, max_length=8)
    lead: str | None = None
    sections: list[BriefSection] = Field(default_factory=list)
    activity: list[ToolActivity] = Field(default_factory=list, max_length=6)


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=900)
    refs: list[int] = Field(default_factory=list, max_length=8)


class AnswerSection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str = Field(min_length=1, max_length=100)
    claims: list[Claim] = Field(min_length=1, max_length=4)


class AgentAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["answer", "clarification", "out_of_scope"]
    lead: Claim
    sections: list[AnswerSection] = Field(default_factory=list, max_length=3)
