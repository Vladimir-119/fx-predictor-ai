"""Локальный бюджет шлюза для единственного процесса API."""

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil
from time import monotonic


class BriefBusyError(RuntimeError):
    def __init__(self, retry_after: int) -> None:
        self.retry_after = retry_after
        super().__init__("The Market Brief gateway is busy")


@dataclass
class BudgetEntry:
    started: float
    tokens: int


class GatewayBudget:
    def __init__(self) -> None:
        self.starts: deque[BudgetEntry] = deque()
        self.tokens = 0
        self.in_flight = 0

    @contextmanager
    def reserve(self, tokens: int) -> Iterator[BudgetEntry]:
        now = monotonic()
        while self.starts and self.starts[0].started <= now - 60:
            self.tokens -= self.starts.popleft().tokens
        if self.in_flight >= 2:
            raise BriefBusyError(2)
        if len(self.starts) >= 20 or self.tokens + tokens > 100_000:
            expires = self.starts[0].started + 60 if self.starts else now + 60
            raise BriefBusyError(max(1, ceil(expires - now)))
        if len(self.starts) >= 2 and self.starts[-2].started > now - 1:
            raise BriefBusyError(1)

        entry = BudgetEntry(now, tokens)
        self.starts.append(entry)
        self.tokens += tokens
        self.in_flight += 1
        try:
            yield entry
        finally:
            self.in_flight -= 1

    def reconcile(self, entry: BudgetEntry, actual_tokens: int) -> None:
        if entry in self.starts and 0 <= actual_tokens <= entry.tokens:
            self.tokens -= entry.tokens - actual_tokens
            entry.tokens = actual_tokens


gateway_budget = GatewayBudget()
