"""Sequential cohort budget. Journal reservations before dispatch, including SDK retries."""

import json
import math
import os
import time
from collections import Counter
from email.utils import parsedate_to_datetime
from urllib.error import URLError

from .design import number


class BudgetExceeded(RuntimeError):
    pass


def charges(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event.get("reserved_usd") is not None:
            if event["id"] != len(rows):
                raise ValueError("invalid call sequence")
            number(event["reserved_usd"])
            rows.append(event)
        else:
            if not rows or event["id"] != len(rows) - 1 or "latency_s" in rows[-1]:
                raise ValueError("orphan call completion")
            number(event["latency_s"], zero=True)
            if event["usd"] is not None:
                number(event["usd"], zero=True)
            rows[-1].update(event)
    return rows


def billed(row):
    return row["reserved_usd"] if row.get("usd") is None else row["usd"]


def failure_info(exc):
    """Classify transport errors without storing provider bodies or credentials."""
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if type(status) is not int:
        status = None
    retryable = (
        (status == 429 or 500 <= status <= 599)
        if status
        else (
            isinstance(exc, (ConnectionError, TimeoutError, URLError))
            or (
                type(exc).__module__ == "requests.exceptions"
                and type(exc).__name__ in ("Timeout", "ConnectionError", "ReadTimeout", "ConnectTimeout")
            )
            or isinstance(exc.__cause__, (ConnectionError, TimeoutError))
            or getattr(exc, "retryable", False) is True
        )
    )
    headers = getattr(exc, "headers", None) or getattr(response, "headers", None) or {}
    hint = getattr(exc, "retry_after_s", None)
    if hint is None:
        hint = headers.get("Retry-After", headers.get("retry-after"))
    if hint is not None:
        try:
            delay = float(hint)
        except (TypeError, ValueError):
            try:
                delay = parsedate_to_datetime(hint).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                delay = 0
        if not math.isfinite(delay):
            retryable = False
            delay = 0
    else:
        delay = 0
    return status, retryable, max(0, delay)


class Budget:
    def __init__(self, plan):
        self.plan = plan
        self.calls = Counter()
        self.next_dispatch = {}
        self.overrun = False
        self.usd = Counter()

    def add(self, name, rows):
        self.overrun |= any(billed(r) > r["reserved_usd"] for r in rows)
        self.calls[name] += len(rows)
        self.usd[name] += math.fsum(billed(r) for r in rows)

    def meter(self, name, path):
        model = self.plan["models"][name]
        options = model["options"]
        index = 0

        def append(row):
            with path.open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

        def dispatch(fn, args, kwargs, retry, delay):
            nonlocal index
            if self.overrun:
                raise BudgetExceeded("reservation exceeded earlier, recalibrate before dispatch")
            reserve = options["reserve_usd"]
            for config, n, spent in (
                (options, self.calls[name], self.usd[name]),
                (self.plan["settings"], self.calls.total(), self.usd.total()),
            ):
                if n >= config["max_calls"] or spent + reserve > config["max_usd"] + 1e-12:
                    raise BudgetExceeded("call or spend limit reached before dispatch")
            wait = max(delay, self.next_dispatch.get(name, 0) - time.monotonic())
            if wait > 0:
                time.sleep(wait)
            self.next_dispatch[name] = time.monotonic() + options.get("min_interval_s", 0)
            row = {"id": index, "reserved_usd": reserve}
            if retry:
                row.update(retry=retry, backoff_s=delay)
            if wait > 0:
                row["pacing_s"] = wait
            append(row)
            self.add(name, [row])
            index += 1
            started = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:
                status, _, _ = failure_info(exc)
                append(
                    dict(
                        id=row["id"],
                        latency_s=time.perf_counter() - started,
                        error=type(exc).__name__,
                        status=status,
                        usd=None,
                    )
                )
                raise
            elapsed = time.perf_counter() - started
            usage = (result.get("usage") or {}) if isinstance(result, dict) else {}
            inp = usage.get("input_tokens", usage.get("prompt_tokens"))
            out = usage.get("output_tokens", usage.get("completion_tokens"))
            details = usage.get("input_tokens_details") or {}
            cached = number(details.get("cached_tokens") or 0, integer=True, zero=True)
            writes = number(details.get("cache_write_tokens") or 0, integer=True, zero=True)
            long_writes = number(
                (details.get("cache_write_tokens_details") or {}).get("ttl_12h_tokens") or 0, integer=True, zero=True
            )
            cost = usage.get("cost")
            if model["adapter"] in ("yam-act", "praxis"):
                cost = options["gpu_usd_hour"] * elapsed / 3600
            elif model["adapter"] == "dream":
                cost = options["usd_per_call"]
            elif cost is None and inp is not None and out is not None:
                a, b = model["usd_per_million"]
                cost = (number(inp, integer=True, zero=True) * a + number(out, integer=True, zero=True) * b) / 1e6
                if model.get("cache_rates"):
                    if cached + writes > inp or long_writes > writes:
                        raise ValueError("invalid cache usage")
                    rates = model["cache_rates"]
                    cost += (
                        cached * (rates["read"] - a)
                        + (writes - long_writes) * (rates["30m"] - a)
                        + long_writes * (rates["12h"] - a)
                    ) / 1e6
            if cost is not None:
                number(cost, zero=True)
                self.usd[name] += cost - reserve
            append(
                dict(
                    id=row["id"],
                    latency_s=elapsed,
                    usd=cost,
                    input_tokens=inp,
                    cached_tokens=cached,
                    cache_write_tokens=writes,
                    output_tokens=out,
                    tokens=usage.get("total_tokens", inp + out if inp is not None and out is not None else None),
                )
            )
            if cost is not None and cost > reserve:
                self.overrun = True
                raise BudgetExceeded("actual cost exceeded configured reservation, stop and recalibrate")
            return result

        def invoke(fn, *args, **kwargs):
            # No simulator steps or new observations between delivery attempts.
            rules = self.plan.get("rules", {})
            remaining = rules.get("retry_wait_s", 0)
            retry = delay = 0
            while True:
                try:
                    return dispatch(fn, args, kwargs, retry, delay)
                except Exception as exc:
                    _, transient, hint = failure_info(exc)
                    delay = max(2**retry, hint, self.next_dispatch.get(name, 0) - time.monotonic())
                    if not transient or retry >= rules.get("retries", 0) or delay > remaining:
                        raise
                    remaining -= delay
                    retry += 1

        return invoke
