"""At what trading cost does the verdict stop holding?

A score answers "can this be told apart from noise". It does not answer the question
the person reading it actually has, which is whether they can reach the edge from
where they sit. Those differ by an order of magnitude: the same rule that survives at
a desk's 0.85 bp can be indistinguishable from nothing at the 60 bp a small retail
account pays, on identical data.

So this reports one number -- the highest cost per unit of turnover at which the
verdict still holds -- and the ladder it came from.

    survives up to 23 bps per turnover; you pay 60

That sentence settles a question the score alone leaves open.

TWO THINGS MAKE THIS HARDER THAN A ROOT-FIND, and both are handled rather than
assumed away:

**The score is not monotonic in cost.** Raising cost degrades the best cell in a grid
more than the shipped one, which shrinks the search premium and *lightens* the
overfitting penalty. Cells that score higher at higher cost are real and were
observed. A bisection assumes monotonicity and would silently return whichever side
of the fold it landed on, so the coarse pass here is a SCAN. Non-monotonicity is
reported, never smoothed.

**The prosecution is stochastic.** The permutation test draws synthetic histories, so
two runs at the same cost differ. Every rung therefore uses the SAME seed, which
makes the ladder a comparison of cost and nothing else -- the same discipline the
corpus study needs when it compares two runs.

The refinement step bisects only INSIDE the bracket the scan established, where
monotonicity is a far safer assumption than it is across the whole range.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Mapping, Sequence

import numpy as np

from .harness import Sweep, sweep
from .spec import Bars, MarketSpec, Strategy

__all__ = ["CostCliff", "Rung", "cost_cliff", "DEFAULT_LADDER"]

# Institutional through punitive, in basis points of turnover. Geometric because the
# interesting region spans two orders of magnitude: a futures desk pays under a bp
# and a small crypto account pays sixty.
DEFAULT_LADDER: tuple[float, ...] = (0.0, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0)

# The score at which a verdict stops being worth acting on. Matches the PLAUSIBLE
# band in score.py; passed explicitly rather than imported so that changing the
# bands cannot silently move this number.
PLAUSIBLE = 60.0


@dataclass(frozen=True)
class Rung:
    """One evaluation of the whole prosecution at one cost."""

    cost_bps: float
    score: float
    label: str
    threshold: float = PLAUSIBLE
    failed: bool = False  # the sweep could not be computed at all

    @property
    def passed(self) -> bool:
        return (not self.failed) and self.score >= self.threshold


@dataclass(frozen=True)
class CostCliff:
    """Where the verdict dies as trading gets more expensive."""

    breakeven_bps: float | None
    bracket: tuple[float, float] | None
    threshold: float
    spec_cost_bps: float
    score_at_spec: float
    label_at_spec: str
    rungs: tuple[Rung, ...]
    monotonic: bool
    note: str = ""

    @property
    def headroom(self) -> float | None:
        """Breakeven divided by what you actually pay. Below 1.0 means you cannot
        reach it from here."""
        if self.breakeven_bps is None or self.spec_cost_bps <= 0:
            return None
        return self.breakeven_bps / self.spec_cost_bps

    def summary(self) -> str:
        if self.breakeven_bps is None:
            return self.note or "no breakeven found"
        head = (f"survives up to {self.breakeven_bps:.1f} bps per turnover; "
                f"this spec charges {self.spec_cost_bps:.2f}")
        hr = self.headroom
        if hr is not None:
            head += f" ({hr:.1f}x headroom)" if hr >= 1 else f" ({hr:.2f}x -- out of reach)"
        if not self.monotonic:
            head += "\n  note: score is not monotonic in cost here; see the ladder"
        return head

    def table(self) -> str:
        out = [f"{'cost (bps)':>11}  {'score':>6}  verdict"]
        for r in self.rungs:
            mark = " <-- charged here" if abs(r.cost_bps - self.spec_cost_bps) < 1e-9 else ""
            lab = "could not compute" if r.failed else r.label
            out.append(f"{r.cost_bps:>11.2f}  {r.score:>6.1f}  {lab}{mark}")
        return "\n".join(out)


def _at_cost(spec: MarketSpec, bps: float) -> MarketSpec:
    """The same market, charging `bps` per unit of turnover and nothing else.

    Collapsed into `fee` with `half_spread` zeroed because the quantity under test is
    `cost_per_turnover`; splitting it between the two legs changes no arithmetic and
    would only invite the reader to think one leg was measured separately. `carry` is
    left alone -- it is per-bar financing on a held position, not a cost of trading.
    """
    return replace(spec, name=f"{spec.name} @ {bps:g}bp",
                   fee=bps / 1e4, half_spread=0.0)


def cost_cliff(
    strategy: Strategy,
    bars: Bars,
    spec: MarketSpec,
    grid: Mapping[str, Sequence[float]],
    *,
    params: Mapping[str, float] | None = None,
    threshold: float = PLAUSIBLE,
    ladder: Sequence[float] | None = None,
    refine_steps: int = 4,
    n_permutations: int = 100,
    seed: int = 0,
    valid: Callable[[Mapping[str, float]], bool] | None = None,
    progress: Callable[[str], None] | None = None,
) -> CostCliff:
    """Find the highest cost per turnover at which this strategy still clears `threshold`.

    `params` selects the variant to prosecute, exactly as `run_on_sweep` does; the
    grid maximum is used when it is not given. Every rung runs the full prosecution
    at the same `seed`, so the ladder varies cost and nothing else.

    Returns a `CostCliff` whose `breakeven_bps` is the largest cost that passed with
    every cheaper rung also passing. That contiguity requirement is what makes the
    number safe to quote when the score folds back on itself.
    """
    say = progress or (lambda _: None)
    from . import run_on_sweep  # local import: __init__ imports this module

    rungs_in = sorted({float(c) for c in (ladder if ladder is not None else DEFAULT_LADDER)})
    spec_cost = spec.cost_per_turnover * 1e4
    if not any(abs(c - spec_cost) < 1e-9 for c in rungs_in):
        rungs_in = sorted(rungs_in + [spec_cost])

    def evaluate(bps: float) -> Rung:
        try:
            sw: Sweep = sweep(strategy, bars, _at_cost(spec, bps), grid, valid=valid)
            idx = sw.index_of(params) if params else sw.best_index
            v = run_on_sweep(sw, idx, n_permutations=n_permutations, seed=seed)
            return Rung(bps, float(v.score), v.label, threshold=threshold)
        except Exception as exc:  # noqa: BLE001
            # Fail closed. In a tool built on scepticism an uncomputable rung must
            # never read as one that passed.
            say(f"  {bps:g}bp: could not compute ({type(exc).__name__})")
            return Rung(bps, 0.0, "could not compute", failed=True, threshold=threshold)

    rungs: list[Rung] = []
    for bps in rungs_in:
        r = evaluate(bps)
        rungs.append(r)
        say(f"  {bps:>8.2f} bp -> {r.score:5.1f} {r.label}")

    scored = [r for r in rungs if not r.failed]
    monotonic = all(
        b.score <= a.score + 1e-9 for a, b in zip(scored, scored[1:])
    )

    at_spec = next(r for r in rungs if abs(r.cost_bps - spec_cost) < 1e-9)

    # Largest cost that passed with every cheaper rung also passing.
    last_pass: Rung | None = None
    first_fail: Rung | None = None
    for r in rungs:
        if r.score >= threshold and not r.failed:
            last_pass = r
        else:
            first_fail = r
            break

    if last_pass is None:
        return CostCliff(
            None, None, threshold, spec_cost, at_spec.score, at_spec.label,
            tuple(rungs), monotonic,
            note=(f"does not reach {threshold:.0f} even at zero cost -- the verdict "
                  "is limited by something other than trading cost"),
        )
    if first_fail is None:
        return CostCliff(
            last_pass.cost_bps, None, threshold, spec_cost, at_spec.score,
            at_spec.label, tuple(rungs), monotonic,
            note=(f"still clears {threshold:.0f} at the top of the ladder "
                  f"({last_pass.cost_bps:g} bp); the breakeven is above the range tested"),
        )

    # Refine inside the bracket only. Across the full range the score can fold; over
    # one adjacent interval a monotone crossing is a reasonable assumption, and the
    # bracket is reported so the assumption is visible.
    lo, hi = last_pass.cost_bps, first_fail.cost_bps
    bracket = (lo, hi)
    for _ in range(max(0, int(refine_steps))):
        mid = 0.5 * (lo + hi)
        r = evaluate(mid)
        rungs.append(r)
        say(f"  refine {mid:>7.2f} bp -> {r.score:5.1f} {r.label}")
        if r.score >= threshold and not r.failed:
            lo = mid
        else:
            hi = mid

    note = ""
    if not monotonic:
        note = ("score rises with cost somewhere on this ladder. That is the search "
                "premium shrinking, not a strategy that benefits from fees -- the "
                "breakeven below uses the contiguous passing range only")

    return CostCliff(lo, bracket, threshold, spec_cost, at_spec.score, at_spec.label,
                     tuple(sorted(rungs, key=lambda r: r.cost_bps)), monotonic, note)
