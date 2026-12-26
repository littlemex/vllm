# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-or-recompute gate for secondary tiers.

A hit in a secondary tier is worth loading only while the request waiting
for it waits less than recomputing what it would load takes. Both change
with load (a shared filesystem slows down as more engines read from it; the
GPU's prefill rate depends on the batch), so neither is configured. The gate
measures them per tier, from the requests' side:

- Wait: from the moment the gate lets a request load from the tier until
  every chunk the request promotes from that tier is readable in the
  primary tier. This includes waiting for primary room, the step before
  promotions are submitted, and the time the jobs spend queued behind other
  requests' jobs inside the tier. It excludes the wait for GPU admission
  afterwards, which a recomputing request pays too. A wait that ends
  without the chunks (a failed promotion, a plan that could not be kept, a
  request that finished while waiting) is counted with nothing loaded.
- Recompute: the tokens from the request's first chunk promoted from the
  tier to the end of what it loads (a skip cuts the prefix there), over the
  engine's token throughput (tokens scheduled over time, busy steps only).

A promotion job's own wall time divided by its chunks is not used: a tier
that reads a job's chunks in parallel divides the wall time by the chunk
count, and the time before and around the job is not in it at all. Jobs are
still counted and logged (chunks per job, wall time), for comparison.

Requests still waiting count too: when their mean age already exceeds the
mean finished wait (a queue that is growing), the mean age is used, so the
gate reacts before the slow requests finish.

All are time-decayed. The only tuning knob is `margin`: a tier is skipped
while `mean wait * margin > mean recompute`. A skipped tier yields no new
samples, so one request per `probe_interval_s` is let through to keep its
estimate current. Decisions are sticky per request so a request's prefix is
not cut differently on repeated lookups.

The module has no dependency on the tiering manager; the manager feeds it
through `on_step`, `on_plan`, `on_ready`, `on_abandoned`,
`on_load_submitted`, `on_load_finished` and asks `should_load`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from vllm.logger import init_logger

logger = init_logger(__name__)


class DecayingMean:
    """Mean whose samples lose half their weight every `half_life_s`."""

    __slots__ = ("_half_life_s", "_value", "_weight", "_last", "count")

    def __init__(self, half_life_s: float):
        if half_life_s <= 0:
            raise ValueError(f"half_life_s must be > 0, got {half_life_s}")
        self._half_life_s = half_life_s
        self._value = 0.0
        self._weight = 0.0
        self._last: float | None = None
        self.count = 0

    def add(self, value: float, now: float, weight: float = 1.0) -> None:
        if self._last is not None and now > self._last:
            self._weight *= math.exp2(-(now - self._last) / self._half_life_s)
        self._last = now if self._last is None else max(self._last, now)
        total = self._weight + weight
        self._value = (self._value * self._weight + value * weight) / total
        self._weight = total
        self.count += 1

    @property
    def value(self) -> float | None:
        return self._value if self.count else None


@dataclass
class _Wait:
    """One request's wait on one tier."""

    start: float
    # Set once the request committed promotions from the tier; until then
    # the decision may never turn into a load and the wait is not counted.
    live: bool = False
    tokens_past_cut: int = 0
    # Set while the request has no plan (dropped, or refused and maybe
    # retried smaller). A new plan resumes the wait; otherwise it ends as
    # abandoned at this time, not when the request finishes.
    paused_at: float | None = None


@dataclass
class _TierState:
    half_life_s: float
    # Finished waits: wait time and tokens past the cut of the same requests.
    wait_s: DecayingMean = field(init=False)
    tokens_per_request: DecayingMean = field(init=False)
    # Per job, logged only.
    chunks_per_job: DecayingMean = field(init=False)
    job_s_per_chunk: DecayingMean = field(init=False)
    # Live open waits: count and sum of start times, so their mean age is
    # O(1).
    open_count: int = 0
    open_start_sum: float = 0.0
    jobs_in_flight: int = 0
    abandoned: int = 0
    verdict: bool | None = None  # last logged decision (True = load)
    last_probe: float = -math.inf
    loads: int = 0
    skips: int = 0
    probes: int = 0
    # Since the last stats summary.
    window_requests: int = 0
    window_max_wait_s: float = 0.0
    window_jobs: int = 0
    window_max_chunks_per_job: int = 0

    def __post_init__(self) -> None:
        for name in (
            "wait_s",
            "tokens_per_request",
            "chunks_per_job",
            "job_s_per_chunk",
        ):
            setattr(self, name, DecayingMean(self.half_life_s))

    def open_age_s(self, now: float) -> float | None:
        if self.open_count <= 0:
            return None
        return now - self.open_start_sum / self.open_count


@dataclass
class LoadGateConfig:
    """Settings of the gate (`kv_connector_extra_config["load_gate"]`)."""

    enabled: bool = False
    # Skip a tier while measured load time * margin > recompute time.
    margin: float = 1.0
    # Log and count decisions but always load.
    shadow: bool = False
    half_life_s: float = 30.0
    min_load_samples: int = 3
    min_step_samples: int = 20
    probe_interval_s: float = 10.0
    # Steps with fewer scheduled tokens, or further apart, are treated as
    # idle and not used to measure the recompute rate.
    min_step_tokens: int = 256
    max_step_gap_s: float = 2.0
    # Log the measured speeds and the decision counts at most this often
    # (0 disables the summary; verdict changes are always logged).
    stats_log_interval_s: float = 60.0
    # Also log one line per finished promotion job and per finished wait.
    log_each_load: bool = False

    @classmethod
    def from_dict(cls, d: dict | None) -> LoadGateConfig:
        if not d:
            return cls()
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown load_gate keys: {sorted(unknown)}")
        cfg = cls(**d)
        if cfg.margin <= 0:
            raise ValueError(f"load_gate.margin must be > 0, got {cfg.margin}")
        if cfg.probe_interval_s <= 0 or cfg.max_step_gap_s <= 0:
            raise ValueError("load_gate intervals must be > 0")
        if cfg.stats_log_interval_s < 0:
            raise ValueError("load_gate.stats_log_interval_s must be >= 0")
        return cfg


class LoadGate:
    def __init__(
        self,
        num_tiers: int,
        tokens_per_chunk: int,
        config: LoadGateConfig,
        tier_names: list[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if tokens_per_chunk <= 0:
            raise ValueError(f"tokens_per_chunk must be > 0, got {tokens_per_chunk}")
        self.config = config
        self.tokens_per_chunk = tokens_per_chunk
        self._clock = clock
        self._names = tier_names or [f"#{i}" for i in range(num_tiers)]
        self._tiers = [_TierState(config.half_life_s) for _ in range(num_tiers)]
        self._tokens_per_s = DecayingMean(config.half_life_s)
        self._last_step: float | None = None
        self._last_step_tokens = 0
        # req_id -> tier_idx -> decision, so repeated lookups agree.
        self._decisions: dict[str, dict[int, bool]] = {}
        # req_id -> tier_idx -> open wait.
        self._waits: dict[str, dict[int, _Wait]] = {}
        self._last_stats_log = clock()

    # ------------------------------------------------- recompute measurement

    def on_step(self, num_scheduled_tokens: int | None) -> None:
        """Called once per scheduler step with the tokens it scheduled."""
        now = self._clock()
        self._maybe_log_stats(now)
        prev, prev_tokens = self._last_step, self._last_step_tokens
        self._last_step = now
        self._last_step_tokens = num_scheduled_tokens or 0
        if prev is None or prev_tokens < self.config.min_step_tokens:
            return
        gap = now - prev
        if gap <= 0 or gap > self.config.max_step_gap_s:
            return
        # The tokens scheduled at the previous step ran during this gap.
        # Weighted by time, the mean is total tokens over total time.
        self._tokens_per_s.add(prev_tokens / gap, now, weight=gap)

    # ------------------------------------------------------ wait measurement

    def on_plan(self, tier_idx: int, req_id: str, tokens_past_cut: int) -> None:
        """The request committed promotions from the tier; `tokens_past_cut`
        is what it would recompute had it skipped the tier."""
        waits = self._waits.setdefault(req_id, {})
        wait = waits.get(tier_idx)
        if wait is None:
            # No decision is open (a later load of the same request): its
            # wait starts now.
            wait = waits[tier_idx] = _Wait(start=self._clock())
        # The latest plan is what the request loads.
        wait.tokens_past_cut = max(tokens_past_cut, 0)
        if wait.live and wait.paused_at is None:
            return
        wait.live = True
        wait.paused_at = None
        st = self._tiers[tier_idx]
        st.open_count += 1
        st.open_start_sum += wait.start

    def on_plan_dropped(self, req_id: str) -> None:
        """The request's plan was released or refused; it may plan again."""
        now = self._clock()
        for tier_idx, wait in self._waits.get(req_id, {}).items():
            if wait.live and wait.paused_at is None:
                wait.paused_at = now
                self._close(self._tiers[tier_idx], wait)

    def waiting_tiers(self, req_id: str) -> list[int]:
        """Tiers the request is waiting on with a plan."""
        waits = self._waits.get(req_id)
        if not waits:
            return []
        return [i for i, w in waits.items() if w.live and w.paused_at is None]

    def on_ready(self, tier_idx: int, req_id: str) -> None:
        """Every chunk the request promotes from the tier is readable."""
        wait = self._waits.get(req_id, {}).get(tier_idx)
        if wait is None or wait.paused_at is not None:
            return
        self._finish(tier_idx, req_id, loaded=True)

    def on_abandoned(self, tier_idx: int, req_id: str) -> None:
        """The request stopped waiting on the tier without its chunks."""
        self._finish(tier_idx, req_id, loaded=False)

    def _finish(self, tier_idx: int, req_id: str, loaded: bool) -> None:
        waits = self._waits.get(req_id)
        wait = waits.pop(tier_idx, None) if waits else None
        if waits is not None and not waits:
            del self._waits[req_id]
        if wait is None or not wait.live:
            return
        now = self._clock()
        st = self._tiers[tier_idx]
        if wait.paused_at is None:
            self._close(st, wait)
            end = now
        else:
            end = wait.paused_at
        waited = max(end - wait.start, 0.0)
        tokens = wait.tokens_past_cut if loaded else 0
        st.wait_s.add(waited, now)
        st.tokens_per_request.add(float(tokens), now)
        st.window_requests += 1
        st.window_max_wait_s = max(st.window_max_wait_s, waited)
        if not loaded:
            st.abandoned += 1
        if self.config.log_each_load:
            rate = self._tokens_per_s.value
            logger.info(
                "Load gate wait: tier %s req %s %s wait %.4f s, %d tokens past "
                "the cut, recompute %s",
                self._names[tier_idx],
                req_id,
                "ready" if loaded else "abandoned",
                waited,
                wait.tokens_past_cut,
                "n/a" if not rate else f"{wait.tokens_past_cut / rate:.4f} s",
            )

    @staticmethod
    def _close(st: _TierState, wait: _Wait) -> None:
        st.open_count -= 1
        st.open_start_sum -= wait.start
        if st.open_count <= 0:
            st.open_count = 0
            st.open_start_sum = 0.0

    # ------------------------------------------------------- job statistics

    def on_load_submitted(self, tier_idx: int, req_id: str, num_chunks: int) -> None:
        """Called when a promotion job is submitted to a tier."""
        del req_id, num_chunks
        self._tiers[tier_idx].jobs_in_flight += 1

    def on_load_finished(
        self,
        tier_idx: int,
        req_id: str,
        num_chunks: int,
        wall_s: float,
        success: bool,
        materialized: bool = True,
    ) -> None:
        """Called for every finished (or failed to submit) promotion job.

        Only counted and logged: `num_chunks` is what the job carried,
        `wall_s` its time from submission to completion. An unmaterialized
        job was cancelled before it read anything.
        """
        st = self._tiers[tier_idx]
        st.jobs_in_flight = max(st.jobs_in_flight - 1, 0)
        if not materialized or num_chunks <= 0 or wall_s < 0:
            return
        now = self._clock()
        st.chunks_per_job.add(float(num_chunks), now)
        st.job_s_per_chunk.add(wall_s / num_chunks, now, weight=num_chunks)
        st.window_jobs += 1
        st.window_max_chunks_per_job = max(st.window_max_chunks_per_job, num_chunks)
        if self.config.log_each_load:
            logger.info(
                "Load gate job: tier %s req %s chunks %d wall %.4f s "
                "(%.5f s/chunk)%s",
                self._names[tier_idx],
                req_id,
                num_chunks,
                wall_s,
                wall_s / num_chunks,
                "" if success else " failed",
            )

    # -------------------------------------------------------------- decision

    def recompute_s_per_token(self) -> float | None:
        rate = self._tokens_per_s.value
        if rate is None or self._tokens_per_s.count < self.config.min_step_samples:
            return None
        return 1.0 / rate if rate > 0 else None

    def recompute_s_per_chunk(self) -> float | None:
        per_token = self.recompute_s_per_token()
        return None if per_token is None else per_token * self.tokens_per_chunk

    def wait_s_per_request(self, tier_idx: int) -> float | None:
        """Expected wait of a request loading from the tier."""
        st = self._tiers[tier_idx]
        if st.wait_s.count < self.config.min_load_samples:
            return None
        finished = st.wait_s.value
        assert finished is not None
        open_age = st.open_age_s(self._clock())
        return finished if open_age is None else max(finished, open_age)

    def recompute_s_per_request(self, tier_idx: int) -> float | None:
        """Time to recompute what a request gets from the tier."""
        per_token = self.recompute_s_per_token()
        tokens = self._tiers[tier_idx].tokens_per_request.value
        if per_token is None or tokens is None:
            return None
        return tokens * per_token

    def should_load(self, tier_idx: int, req_id: str) -> bool:
        """Whether request `req_id` should load its hits from tier `tier_idx`."""
        if not self.config.enabled:
            return True
        per_req = self._decisions.setdefault(req_id, {})
        decided = per_req.get(tier_idx)
        if decided is not None:
            return decided
        decision = self._decide(tier_idx)
        per_req[tier_idx] = decision
        if decision:
            # The request starts waiting for this tier now.
            self._waits.setdefault(req_id, {}).setdefault(
                tier_idx, _Wait(start=self._clock())
            )
        return decision

    def _decide(self, tier_idx: int) -> bool:
        st = self._tiers[tier_idx]
        wait_s = self.wait_s_per_request(tier_idx)
        recompute_s = self.recompute_s_per_request(tier_idx)
        if wait_s is None or recompute_s is None:
            st.loads += 1
            return True  # not measured yet: behave as without the gate
        worth = wait_s * self.config.margin <= recompute_s
        self._log_verdict(tier_idx, worth, wait_s, recompute_s)
        if worth:
            st.loads += 1
            return True
        now = self._clock()
        if now - st.last_probe >= self.config.probe_interval_s:
            st.last_probe = now
            st.probes += 1
            return True
        st.skips += 1
        return self.config.shadow

    def _log_verdict(
        self, tier_idx: int, worth: bool, wait_s: float, recompute_s: float
    ) -> None:
        st = self._tiers[tier_idx]
        if st.verdict is worth:
            return
        st.verdict = worth
        logger.info(
            "Load gate%s: tier %s %s: wait %.4f s/request x margin %.2f %s "
            "recompute %.4f s/request (%.0f tokens/request at %.0f tokens/s; "
            "finished wait %.4f s, %d open waits aged %.4f s)",
            " (shadow)" if self.config.shadow else "",
            self._names[tier_idx],
            "LOAD" if worth else "RECOMPUTE",
            wait_s,
            self.config.margin,
            "<=" if worth else ">",
            recompute_s,
            st.tokens_per_request.value or 0.0,
            self._tokens_per_s.value or 0.0,
            st.wait_s.value or 0.0,
            st.open_count,
            st.open_age_s(self._clock()) or 0.0,
        )

    def _maybe_log_stats(self, now: float) -> None:
        interval = self.config.stats_log_interval_s
        if interval <= 0 or now - self._last_stats_log < interval:
            return
        self._last_stats_log = now
        if any(
            st.loads or st.skips or st.window_jobs or st.window_requests
            for st in self._tiers
        ):
            logger.info(
                "Load gate stats%s: %s",
                " (shadow)" if self.config.shadow else "",
                ", ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in self.stats.items()
                ),
            )
        for st in self._tiers:
            st.window_requests = 0
            st.window_max_wait_s = 0.0
            st.window_jobs = 0
            st.window_max_chunks_per_job = 0

    def forget(self, req_id: str) -> None:
        """The request finished: a wait still open is abandoned."""
        self._decisions.pop(req_id, None)
        for tier_idx in list(self._waits.get(req_id, {})):
            self.on_abandoned(tier_idx, req_id)
        self._waits.pop(req_id, None)

    @property
    def stats(self) -> dict[str, float]:
        """Current estimates and counters. `window_*` count since the last
        stats summary."""
        out: dict[str, float] = {}
        per_chunk = self.recompute_s_per_chunk()
        if per_chunk is not None:
            out["load_gate_recompute_s_per_chunk"] = per_chunk
        now = self._clock()
        for i, st in enumerate(self._tiers):
            p = f"load_gate_tier{i}_"
            for name, mean in (
                ("wait_s_per_request", st.wait_s),
                ("tokens_per_request", st.tokens_per_request),
                ("chunks_per_job", st.chunks_per_job),
                ("job_s_per_chunk", st.job_s_per_chunk),
            ):
                if mean.value is not None:
                    out[p + name] = mean.value
            per_request = self.recompute_s_per_request(i)
            if per_request is not None:
                out[p + "recompute_s_per_request"] = per_request
            out[p + "open_waits"] = st.open_count
            age = st.open_age_s(now)
            if age is not None:
                out[p + "open_wait_age_s"] = age
            out[p + "jobs_in_flight"] = st.jobs_in_flight
            out[p + "abandoned"] = st.abandoned
            out[p + "window_requests"] = st.window_requests
            out[p + "window_max_wait_s"] = st.window_max_wait_s
            out[p + "window_jobs"] = st.window_jobs
            out[p + "window_max_chunks_per_job"] = st.window_max_chunks_per_job
            out[p + "loads"] = st.loads
            out[p + "skips"] = st.skips
            out[p + "probes"] = st.probes
        return out
