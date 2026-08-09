"""Behavioural checks on the cost cliff -- the highest cost a verdict survives.

Two of these exist because the feature found bugs rather than because the feature
needed covering. `test_squash_infinite_margin_scores_one` pins the regression that
made a strategy costing nothing to trade score *worst* on the cost check, and
`test_zero_cost_is_the_best_case` pins the same thing end to end through the
prosecution, which is where it actually did damage.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from falsify_quant.cost import DEFAULT_LADDER, CostCliff, Rung, cost_cliff
from falsify_quant.prosecute import Finding, _squash
from falsify_quant.spec import Bars, MarketSpec

SPEC = MarketSpec(name="test", asset_class="crypto", bars_per_year=365,
                  fee=0.0005, half_spread=0.0)


def trending_bars(n: int = 1200, seed: int = 0) -> Bars:
    """A series with real drift, so a trend rule has something honest to find."""
    rng = np.random.default_rng(seed)
    r = 0.0008 + 0.01 * rng.standard_normal(n)
    close = 100.0 * np.cumprod(1.0 + r)
    return Bars(close=close, ts=np.arange(n) * 86400.0 + 1_700_000_000)


def ma_strategy(bars, fast: float = 10, slow: float = 50):
    """Long above a moving-average crossover, flat below. Causal by construction."""
    c = np.asarray(bars.close, dtype=np.float64)
    def sma(w):
        w = int(w)
        out = np.full(len(c), np.nan)
        if len(c) >= w:
            cs = np.cumsum(np.insert(c, 0, 0.0))
            out[w - 1:] = (cs[w:] - cs[:-w]) / w
        return out
    f, s = sma(fast), sma(slow)
    w = np.where(np.isfinite(f) & np.isfinite(s) & (f > s), 1.0, 0.0)
    return w


GRID = {"fast": [5, 10, 20], "slow": [50, 100]}


# --------------------------------------------------------------------------- the bug


def test_squash_infinite_margin_scores_one():
    """An infinite cost margin is the best case, not the worst.

    `x / (x + m)` is nan at infinity, and `Finding` fails closed on a non-finite
    score, so free trading scored 0.0 on the check that exists to punish expensive
    trading. Latent while every preset charged something.
    """
    assert _squash(math.inf, 1.5) == 1.0
    assert Finding("costs", "t", _squash(math.inf, 1.5), "h").score == 1.0


def test_squash_still_monotone_and_bounded():
    xs = [0.0, 0.1, 1.5, 10.0, 1e9, math.inf]
    vals = [_squash(x, 1.5) for x in xs]
    # Finiteness is asserted first and separately. `sorted()` cannot catch a nan --
    # every comparison against it is False, so a nan sits wherever it was put and the
    # ordering check passes while the value is garbage. That is exactly how the
    # infinite-margin bug survived: it was never unordered, it was unrepresentable.
    assert all(math.isfinite(v) for v in vals), f"non-finite squash output: {vals}"
    assert vals == sorted(vals), "squash must not fold back on itself"
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert _squash(1.5, 1.5) == pytest.approx(0.5)


# ------------------------------------------------------------------------- the ladder


def test_zero_cost_is_the_best_case():
    """End to end: the cheapest rung must not score below a more expensive one."""
    cc = cost_cliff(ma_strategy, trending_bars(), SPEC, GRID,
                    ladder=(0.0, 50.0), n_permutations=8, seed=7)
    cheap = next(r for r in cc.rungs if r.cost_bps == 0.0)
    dear = next(r for r in cc.rungs if r.cost_bps == 50.0)
    assert cheap.score >= dear.score


def test_breakeven_is_between_the_bracketing_rungs():
    cc = cost_cliff(ma_strategy, trending_bars(), SPEC, GRID,
                    n_permutations=8, seed=7)
    if cc.breakeven_bps is not None and cc.bracket is not None:
        lo, hi = cc.bracket
        assert lo <= cc.breakeven_bps <= hi


def test_spec_cost_is_always_a_rung():
    """The cost actually charged must appear, or the report cannot say where you sit."""
    cc = cost_cliff(ma_strategy, trending_bars(), SPEC, GRID,
                    ladder=(1.0, 2.0), refine_steps=0, n_permutations=8, seed=7)
    charged = SPEC.cost_per_turnover * 1e4
    assert any(abs(r.cost_bps - charged) < 1e-9 for r in cc.rungs)
    assert cc.spec_cost_bps == pytest.approx(charged)


def test_ladder_is_sorted_and_deduplicated():
    cc = cost_cliff(ma_strategy, trending_bars(), SPEC, GRID,
                    ladder=(10.0, 1.0, 10.0, 1.0), refine_steps=0,
                    n_permutations=8, seed=7)
    costs = [r.cost_bps for r in cc.rungs]
    assert costs == sorted(costs)
    assert len(costs) == len(set(costs))


# ------------------------------------------------------------------- honest reporting


def test_a_strategy_that_fails_everywhere_reports_no_breakeven():
    """Failing at the cheapest cost means cost is not what is wrong, and the number
    must be absent rather than zero -- zero would read as a real measurement."""
    rng = np.random.default_rng(3)
    noise = Bars(close=100.0 * np.cumprod(1.0 + 0.01 * rng.standard_normal(800)),
                 ts=np.arange(800) * 86400.0 + 1_700_000_000)
    cc = cost_cliff(ma_strategy, noise, SPEC, GRID, threshold=99.9,
                    ladder=(1.0, 10.0), refine_steps=0, n_permutations=8, seed=1)
    assert cc.breakeven_bps is None
    assert "even at" in cc.note


def test_surviving_the_whole_ladder_says_so_rather_than_inventing_a_number():
    cc = cost_cliff(ma_strategy, trending_bars(), SPEC, GRID, threshold=0.0,
                    ladder=(1.0, 10.0), refine_steps=0, n_permutations=8, seed=1)
    assert cc.breakeven_bps == 10.0
    assert "above the range tested" in cc.note


def test_uncomputable_rung_fails_closed():
    """A rung that raises must never read as one that passed."""
    def explodes(bars, fast=10, slow=50):
        if explodes.calls > 0:
            raise RuntimeError("boom")
        explodes.calls += 1
        return ma_strategy(bars, fast, slow)
    explodes.calls = 0

    cc = cost_cliff(explodes, trending_bars(), SPEC, GRID,
                    ladder=(1.0, 10.0), refine_steps=0, n_permutations=8, seed=1)
    assert any(r.failed for r in cc.rungs)
    assert all(not r.passed for r in cc.rungs if r.failed)


def test_rung_passed_respects_its_own_threshold():
    assert Rung(5.0, 72.0, "PLAUSIBLE", threshold=60.0).passed
    assert not Rung(5.0, 72.0, "PLAUSIBLE", threshold=80.0).passed
    assert not Rung(5.0, 99.0, "SURVIVED", failed=True).passed


def test_headroom_is_none_when_there_is_no_breakeven():
    cc = CostCliff(None, None, 60.0, 6.5, 12.0, "NO EDGE FOUND", (), True, "n/a")
    assert cc.headroom is None
    assert cc.summary() == "n/a"


def test_headroom_divides_breakeven_by_what_you_pay():
    cc = CostCliff(60.0, (50.0, 100.0), 60.0, 20.0, 71.0, "PLAUSIBLE", (), True)
    assert cc.headroom == pytest.approx(3.0)
    assert "3.0x headroom" in cc.summary()


def test_out_of_reach_is_flagged_in_the_summary():
    cc = CostCliff(9.4, (5.0, 10.0), 60.0, 60.5, 1.7, "NO EDGE FOUND", (), True)
    assert cc.headroom < 1
    assert "out of reach" in cc.summary()


def test_default_ladder_spans_institutional_to_punitive():
    assert min(DEFAULT_LADDER) == 0.0
    assert max(DEFAULT_LADDER) >= 100.0
    assert list(DEFAULT_LADDER) == sorted(DEFAULT_LADDER)
