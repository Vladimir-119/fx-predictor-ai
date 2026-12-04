"""HTTP API для подготовки и отдельного сохранения Market Brief."""

import json
from uuid import UUID
from xml.etree import ElementTree

import httpx
from asyncpg import PostgresError
from fastapi import APIRouter, HTTPException, Request

from src.services import brief
from src.services.brief_budget import BriefBusyError

router = APIRouter(prefix="/api/v1/market-brief", tags=["Market Brief"])


@router.post("", response_model=brief.Brief)
async def generate(body: brief.BriefQuestion, request: Request) -> brief.Brief:
    settings = request.app.state.settings
    if not settings.brief_llm_api_key.get_secret_value():
        raise HTTPException(503, "Market Brief requires BRIEF_LLM_API_KEY on the server.")
    try:
        return await brief.generate(body.question, settings, request.app.state.db_pool)
    except BriefBusyError as exc:
        raise HTTPException(
            429,
            "Market Brief is busy. Please try again shortly.",
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc
    except brief.BriefConfigurationError as exc:
        raise HTTPException(503, "Market Brief server instructions are unavailable.") from exc
    except TimeoutError as exc:
        raise HTTPException(504, "Research timed out. Please try a narrower question.") from exc
    except (
        httpx.HTTPError,
        ElementTree.ParseError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
    ) as exc:
        raise HTTPException(502, "Could not complete the market brief. Please try again.") from exc


@router.post("/saved", status_code=201)
async def save(body: brief.Brief, request: Request) -> dict[str, UUID]:
    if body.status != "answer":
        raise HTTPException(422, "Only completed answers can be saved.")
    try:
        await request.app.state.db_pool.execute(
            """INSERT INTO market_briefs (id, question, summary, sources)
            VALUES ($1, $2, $3, $4::jsonb) ON CONFLICT (id) DO NOTHING""",
            body.id,
            body.question,
            body.summary,
            json.dumps([source.model_dump(mode="json") for source in body.sources]),
        )
    except (PostgresError, OSError, TimeoutError) as exc:
        raise HTTPException(503, "Could not save the brief to PostgreSQL.") from exc
    return {"id": body.id}
