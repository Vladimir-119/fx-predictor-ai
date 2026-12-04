"""Ограниченный цикл LLM → инструменты → проверяемый ответ."""

import asyncio
import json
import re
from datetime import UTC, datetime
from uuid import uuid4

import asyncpg
import httpx

from src.config import Settings
from src.services.brief_budget import BriefBusyError, gateway_budget
from src.services.brief_models import (
    AgentAnswer,
    Brief,
    BriefQuestion,
    BriefSection,
    Claim,
    Publication,
)
from src.services.brief_sources import PUBLICATION_HEADERS
from src.services.brief_tools import TOOLS, ToolContext

__all__ = ["Brief", "BriefQuestion", "Publication", "generate"]
MAX_ROUNDS = 4
MAX_TOOL_CALLS = 6
MAX_OUTPUT_TOKENS = 1800


class BriefConfigurationError(RuntimeError):
    pass


def load_prompt(settings: Settings) -> str:
    try:
        prompt = (settings.brief_prompts_dir / "market_brief.md").read_text(encoding="utf-8")
    except OSError as exc:
        raise BriefConfigurationError("The server prompt file is unavailable") from exc
    if not prompt.strip() or len(prompt.encode()) > 24_000:
        raise BriefConfigurationError("The server prompt file is empty or too large")
    return prompt


async def gateway_message(
    client: httpx.AsyncClient, settings: Settings, messages: list[dict], *, final: bool
) -> dict:
    payload = {
        "model": settings.brief_llm_model,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "messages": messages,
        "temperature": 0.3,
    }
    if final:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "market_brief",
                "strict": True,
                "schema": AgentAnswer.model_json_schema(),
            },
        }
    else:
        payload.update(tools=TOOLS, tool_choice="auto")
    reservation = len(json.dumps(payload, ensure_ascii=False).encode()) + MAX_OUTPUT_TOKENS + 64
    with gateway_budget.reserve(reservation) as budget_entry:
        response = await client.post(
            f"{settings.brief_llm_base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.brief_llm_api_key.get_secret_value()}",
                "Accept": "application/json",
            },
            json=payload,
            timeout=20,
        )
        if response.status_code == 429:
            retry = response.headers.get("Retry-After", "")
            raise BriefBusyError(max(1, min(60, int(retry))) if retry.isdecimal() else 5)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {}).get("total_tokens")
        if isinstance(usage, int) and not isinstance(usage, bool):
            gateway_budget.reconcile(budget_entry, usage)
    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("The gateway response exceeded the output budget")
    return choice["message"]


def cited(claim: Claim, source_count: int) -> str:
    if any(ref < 1 or ref > source_count for ref in claim.refs):
        raise ValueError("The answer cites an unknown source")
    if re.search(r"https?://|\[\d+\]", claim.text):
        raise ValueError("Citations must use the structured refs field")
    return claim.text + "".join(f" [{ref}]" for ref in dict.fromkeys(claim.refs))


def render_answer(question: str, content: str, context: ToolContext) -> Brief:
    content = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", content, flags=re.DOTALL)
    answer = AgentAnswer.model_validate_json(fenced[1] if fenced else content)
    lead = cited(answer.lead, len(context.sources))
    sections = [
        BriefSection(
            title=section.title,
            lines=[cited(claim, len(context.sources)) for claim in section.claims],
        )
        for section in answer.sections
    ]
    summary = "\n\n".join(
        [lead, *(section.title + "\n" + "\n".join(section.lines) for section in sections)]
    )
    return Brief(
        id=uuid4(),
        question=question,
        status=answer.status,
        summary=summary,
        lead=lead,
        sections=sections,
        sources=context.sources,
        activity=context.activity,
    )


async def agent_loop(
    question: str, settings: Settings, client: httpx.AsyncClient, pool: asyncpg.Pool | None
) -> Brief:
    context = ToolContext(client, pool)
    prompt = load_prompt(settings)
    today = datetime.now(UTC).isoformat()
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": question},
    ]
    calls_used = 0
    force_final = False
    for step in range(MAX_ROUNDS):
        final = force_final or step == MAX_ROUNDS - 1 or calls_used >= MAX_TOOL_CALLS
        messages[0]["content"] = (
            prompt
            + "\n\n"
            + json.dumps(
                {
                    "today_utc": today,
                    "research_complete": final,
                    "tool_calls_remaining": MAX_TOOL_CALLS - calls_used,
                    "model_turns_remaining": MAX_ROUNDS - step,
                }
            )
        )
        message = await gateway_message(client, settings, messages, final=final)
        calls = message.get("tool_calls") or []
        if not calls:
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("The gateway returned neither tools nor an answer")
            try:
                return render_answer(question, content, context)
            except ValueError:
                if final:
                    raise
                # Regenerate under the gateway's JSON Schema grammar; never repair model text.
                force_final = True
                continue
        if final or len(calls) > MAX_TOOL_CALLS - calls_used:
            raise ValueError("The gateway exceeded the tool-call budget")
        ids = set()
        for call in calls:
            if (
                call.get("type") != "function"
                or not isinstance(call.get("id"), str)
                or call["id"] in ids
                or not isinstance(call["function"]["name"], str)
                or not isinstance(call["function"]["arguments"], str)
            ):
                raise ValueError("The gateway returned an invalid tool call")
            ids.add(call["id"])
        messages.append(
            {"role": "assistant", "content": message.get("content"), "tool_calls": calls}
        )
        results = await asyncio.gather(
            *(
                context.execute(call["function"]["name"], call["function"]["arguments"])
                for call in calls
            )
        )
        for call, result in zip(calls, results, strict=True):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        calls_used += len(calls)
    raise ValueError("The gateway did not finish within the research budget")


async def generate(question: str, settings: Settings, pool: asyncpg.Pool | None = None) -> Brief:
    async with (
        asyncio.timeout(52),
        httpx.AsyncClient(timeout=8, headers=PUBLICATION_HEADERS) as client,
    ):
        return await agent_loop(question, settings, client, pool)
