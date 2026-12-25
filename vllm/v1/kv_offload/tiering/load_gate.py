# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-or-recompute gate for secondary tiers.

A hit in a secondary tier is worth loading only while loading it is faster
than recomputing it. Both speeds change with load (a shared filesystem slows
down as more engines read from it; the GPU's prefill rate depends on the
batch), so neither is configured. The gate measures them:

- Load cost per chunk, per tier: wall time from submitting a promotion job
  to its completion, divided by the chunks it carried. This includes the
  time the job waited in the tier's queue, which is what a request waits.
- Recompute cost per chunk: tokens per chunk divided by the engine's token
  throughput, measured as tokens scheduled per step over the time between
  consecutive steps, counting only busy steps.

Both are time-decayed moving averages. The only tuning knob is `margin`:
a tier is skipped while `load_s * margin > recompute_s`. A skipped tier
yields no new load samples, so one request per `probe_interval_s` is let
through to keep its estimate current. Decisions are sticky per request so a
request's prefix is not cut differently on repeated lookups.

The module has no dependency on the tiering manager; the manager feeds it
through `on_step`, `on_load_finished` and asks `should_load`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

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
class _TierState:
    load_s_per_chunk: DecayingMean
    verdict: bool | None = None  # last logged decision (True = load)
    last_probe: float = -math.inf
    loads: int = 0
    skips: int = 0
    probes: int = 0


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
        self._tokens_per_chunk = tokens_per_chunk
        self._clock = clock
        self._names = tier_names or [f"#{i}" for i in range(num_tiers)]
        self._tiers = [
            _TierState(DecayingMean(config.half_life_s)) for _ in range(num_tiers)
        ]
        self._tokens_per_s = DecayingMean(config.half_life_s)
        self._last_step: float | None = None
        self._last_step_tokens = 0
        # req_id -> tier_idx -> decision, so repeated lookups agree.
        self._decisions: dict[str, dict[int, bool]] = {}
        self._last_stats_log = clock()

    # ----------------------------------------------------------- measurement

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
        self._tokens_per_s.add(prev_tokens / gap, now, weight=prev_tokens)

    def on_load_finished(
        self, tier_idx: int, num_chunks: int, wall_s: float, success: bool
    ) -> None:
        """Called for every finished promotion job of a tier."""
        if num_chunks <= 0 or wall_s < 0:
            return
        # A failed job still cost its wait; count it so a failing tier is
        # not seen as fast.
        del success
        self._tiers[tier_idx].load_s_per_chunk.add(
            wall_s / num_chunks, self._clock(), weight=num_chunks
        )

    # -------------------------------------------------------------- decision

    def recompute_s_per_chunk(self) -> float | None:
        rate = self._tokens_per_s.value
        if rate is None or self._tokens_per_s.count < self.config.min_step_samples:
            return None
        return self._tokens_per_chunk / rate if rate > 0 else None

    def load_s_per_chunk(self, tier_idx: int) -> float | None:
        mean = self._tiers[tier_idx].load_s_per_chunk
        if mean.count < self.config.min_load_samples:
            return None
        return mean.value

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
        return decision

    def _decide(self, tier_idx: int) -> bool:
        st = self._tiers[tier_idx]
        load_s = self.load_s_per_chunk(tier_idx)
        recompute_s = self.recompute_s_per_chunk()
        if load_s is None or recompute_s is None:
            st.loads += 1
            return True  # not measured yet: behave as without the gate
        worth = load_s * self.config.margin <= recompute_s
        self._log_verdict(tier_idx, worth, load_s, recompute_s)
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
        self, tier_idx: int, worth: bool, load_s: float, recompute_s: float
    ) -> None:
        st = self._tiers[tier_idx]
        if st.verdict is worth:
            return
        st.verdict = worth
        rate = self._tokens_per_s.value or 0.0
        logger.info(
            "Load gate%s: tier %s %s: load %.4f s/chunk x margin %.2f %s "
            "recompute %.4f s/chunk (%d tokens/chunk at %.0f tokens/s)",
            " (shadow)" if self.config.shadow else "",
            self._names[tier_idx],
            "LOAD" if worth else "RECOMPUTE",
            load_s,
            self.config.margin,
            "<=" if worth else ">",
            recompute_s,
            self._tokens_per_chunk,
            rate,
        )

    def _maybe_log_stats(self, now: float) -> None:
        interval = self.config.stats_log_interval_s
        if interval <= 0 or now - self._last_stats_log < interval:
            return
        self._last_stats_log = now
        if not any(st.loads or st.skips for st in self._tiers):
            return
        logger.info(
            "Load gate stats%s: %s",
            " (shadow)" if self.config.shadow else "",
            ", ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in self.stats.items()
            ),
        )

    def forget(self, req_id: str) -> None:
        self._decisions.pop(req_id, None)

    @property
    def stats(self) -> dict[str, float]:
        out: dict[str, float] = {}
        recompute_s = self.recompute_s_per_chunk()
        if recompute_s is not None:
            out["load_gate_recompute_s_per_chunk"] = recompute_s
        for i, st in enumerate(self._tiers):
            load_s = st.load_s_per_chunk.value
            if load_s is not None:
                out[f"load_gate_tier{i}_load_s_per_chunk"] = load_s
            out[f"load_gate_tier{i}_loads"] = st.loads
            out[f"load_gate_tier{i}_skips"] = st.skips
            out[f"load_gate_tier{i}_probes"] = st.probes
        return out
