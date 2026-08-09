# The published canon, prosecuted

*Generated 2026-08-09 from `corpus/study.db`, run `main`.*

Eighteen of the best-known published trading rules, each at the parameters its own source named, run against every instrument in a fixed universe and attacked with the same six tests. No optimisation, no parameter selection, no choosing the window afterwards.

The question is not whether these rules can be made to look good -- anything can -- but whether the versions people actually trade survive being told how large the search behind them was.

## What the study found

**1,016 verdicts.** Each is one published rule, at the parameters its source named, on one instrument, over as much history as a free data feed will give.

- **Median score 3.8 / 100.** Quartiles 0.4 and 17.1; the best cell scored 95.0 and the worst 0.1.
- **8% reached PLAUSIBLE or better** (77 of 1,016). 80% came back NO EDGE FOUND -- indistinguishable from having tested noise.
- **51% could not clear their own trading costs** at the modelled rates, before any question of overfitting arises. At rates a retail account actually pays it is very nearly all of them -- see `What it costs to actually trade it`.
- **No cell failed the causality gate.** Expected, and worth stating plainly: these are clean-room implementations written against a truncation test. The lookahead rate in *published implementations* is a different study, and this one does not measure it.

**Read that median with `Home turf` below, not on its own.** It pools every rule over every instrument, including rules run in markets their sources never claimed. Scored where their own authors tested them, the equity-index rules median **56.9**. The futures systems, given futures, do not recover the same way -- but the contracts they were actually developed on are the ones whose free data could not be trusted, so that comparison is narrower than it looks. Both are in `Home turf`. The pooled figure is the right answer to "what happens if you take the canon and point it at whatever you can download", which is what most people do -- and the wrong answer to "does this rule work".

## Verdicts

| Verdict | Cells | Share |
|---|---:|---:|
| SURVIVED | 30 | 3% |
| PLAUSIBLE | 47 | 5% |
| UNPROVEN | 39 | 4% |
| LIKELY OVERFIT | 85 | 8% |
| NO EDGE FOUND | 815 | 80% |

## Which test does the killing

Each check scores 0 to 1. The verdict is their weighted geometric mean, so the column that matters is how often a check lands near zero -- one fatal leg drags the whole score down regardless of the others.

| Check | Median | Failed (< 0.5) | Near-fatal (< 0.1) |
|---|---:|---:|---:|
| Causality (lookahead) | 1.00 | 0% | 0% |
| Cost breakeven | 0.47 | 51% | 45% |
| Deflated Sharpe | 0.17 | 77% | 42% |
| Backtest overfitting (PBO) | 0.46 | 52% | 29% |
| Monte-Carlo permutation | 0.00 | 90% | 83% |
| Regime concentration | 0.49 | 50% | 47% |

## By family

| Family | Cells | Median | 25th | 75th | Best | PLAUSIBLE+ |
|---|---:|---:|---:|---:|---:|---:|
| seasonal | 47 | 19.3 | 10.7 | 21.6 | 92.5 | 11% |
| trend | 399 | 10.9 | 0.7 | 18.1 | 94.3 | 7% |
| reversion | 342 | 1.7 | 0.4 | 17.4 | 95.0 | 11% |
| breakout | 228 | 0.9 | 0.4 | 10.1 | 84.3 | 2% |

## The short leg

| Rules | Distinct | Cells | Median | 75th | PLAUSIBLE+ | Median SR |
|---|---:|---:|---:|---:|---:|---:|
| Long only | 5 | 275 | 18.9 | 29.8 | 18% | 0.32 |
| Long and short | 13 | 741 | 1.3 | 12.6 | 4% | -0.07 |

The same trend idea is in this study twice: `golden-cross` goes long above the crossover and flat below it, `dual-ma` goes short instead of flat. They are not the same strategy with a switch flipped -- different periods, different sources -- so this is an observation rather than an experiment. But the direction of the gap is consistent and the mechanism is not subtle: a symmetric rule spends much of its life short an asset class with a positive expected return, and pays financing to do it.

Worth stating because the symmetric version is what gets taught. The long-only reading is what the press reports and what the tactical-allocation literature actually tested.

## What the search is worth

Every cell sweeps a modest grid around the published parameters -- a few dozen combinations, far fewer than the literature has tried. `search premium` is the annualised Sharpe of the best combination minus the Sharpe of the one the source actually published, on identical data. It is the size of the free lunch available to anyone willing to report their best run.

- Median premium **0.27 Sharpe**; 75th percentile 0.50; largest 2.37.
- **24% of cells** had a best-in-grid at least 0.5 Sharpe above the published version.

That is the entire gap between a strategy that looks publishable and one that does not, and it is available on pure noise. It is also a *lower* bound: the grids here are small, and nobody stops at one grid.

## Choosing the window

The same rules, the same instruments, the same daily bars — scored over all available history, and then over only the stretch the hourly feed also covers.

- Median score **11.5 on the full history** vs **3.7 on the recent window**, across 180 pairs.
- **13 of 19** cases that reached PLAUSIBLE or better on the full history failed to on the shorter one.

The median history lost is only 0.7 years, and that number is misleading. Most of this universe listed recently and loses almost nothing; the long-lived pairs lose 3.6 years at the 90th percentile — and what they lose is the 2021 bull market, which is where a crypto trend rule earned everything it earned.

That split is also the control. In the 18 pairs whose two windows differ by under three months, **17 agree within five points** — so the comparison is measuring the history that was removed, not an error in removing it.

In the 72 pairs that lose a year or more, the median goes **15.0 → 3.3**.

Two effects are tangled here and cannot be separated with this design: the shorter window is also the *more recent* one, and a shorter sample is penalised on its own merits, because deflation is less forgiving when there is less evidence to deflate. Both are real, and both are things a backtester chooses.

This section exists because it changed a conclusion. The cadence comparison below initially looked like a rout — a rule scoring 82 daily and 6 hourly — until the same rule over the same window at daily scored 7.5. Nearly all of that gap was the window, and attributing it to the bar size would have been wrong. The date range is a researcher degree of freedom like any other, and it is the one nobody reports.

## Trading the same rule faster

Crypto is run twice on **the same calendar window**: once on daily bars and once on hourly. Same rule, same parameters, same instrument, same dates, same cost per unit of turnover. The only difference is how often the rule is allowed to act.

The matched window is not a nicety. Hourly history from a free endpoint runs out after a few years, so comparing it against a full daily history compares two different markets and blames the bar size. See the section above for how much damage that does -- it was enough to reverse this study's first conclusion.

- Median score **3.7 daily** vs **0.6 hourly** across 170 matched pairs.
- Median annualised Sharpe **0.04 daily** vs **-0.53 hourly**.
- **63% of rules scored worse hourly.** Median change -0.8 points.

Bar size is not a free parameter. A rule pays its costs per decision, and moving to a bar twenty-four times shorter multiplies the decisions without multiplying the signal.

## By market

| Market | Cadence | Cells | Median | PLAUSIBLE+ | Median years |
|---|---|---:|---:|---:|---:|
| crypto | daily | 180 | 11.5 | 11% | 5.3 |
| crypto | daily-matched | 180 | 3.7 | 6% | 4.6 |
| crypto | hourly | 170 | 0.6 | 0% | 4.6 |
| equity | daily | 360 | 11.6 | 12% | 23.8 |
| futures | daily | 126 | 5.5 | 3% | 23.8 |

## Home turf

A rule tested somewhere its author never claimed it worked is not being tested. Every citation was read and labelled with the market **the source itself used**, before any of these scores were looked at:

| Domain in the source | Rules |
|---|---|
| `equity-index` | `golden-cross`, `n-down-days`, `price-vs-ma`, `rsi2-connors`, `turn-of-month`, `vol-target-trend` |
| `futures` | `chandelier`, `donchian`, `keltner-breakout`, `rsi-reversion`, `stochastic`, `williams-r` |
| `cross-asset` | `tsmom` |
| `unstated` | `bollinger-breakout`, `bollinger-reversion`, `dual-ma`, `macd`, `triple-ma` |

For the six rules whose sources tested equity indices, this universe contains the matching venue. On daily bars, scored on index ETFs against everywhere else:

- **On home turf: median 56.9**, 50% reaching PLAUSIBLE or better, across 36 cells.
- Everywhere else: median 18.8, across 186 cells.
- The study-wide median is 3.8.

**That is the single largest effect in this study, and it qualifies the headline number rather than sitting beside it.** A good part of the overall median is rules being scored in markets they never claimed.

**A third of the canon is not from this universe at all.** `chandelier`, `donchian`, `keltner-breakout`, `rsi-reversion`, `stochastic`, `williams-r` come from commodity and financial futures — Wilder and Lane developed on commodities, the Turtles traded futures, and LeBeau's book has it in the title. Their median of 0.7 across 180 equity and crypto cells is therefore not a verdict on them; it measures what happens when a futures system is pointed at equities and crypto, which is what most retail platforms invite you to do. Whether that is the *only* reason they fail is answered directly below, because futures were added to find out.

### Then the futures rules were given futures

Seven contracts were added to close the gap above. **It did not go the way the equity-index result did.** The six futures systems score a median of **1.0** on futures, against 0.7 on the equities and crypto they were never meant for. Home turf bought them nothing. They are the bottom six rules in the table below, and every other rule in the canon beats them on their own ground (13.9 median).

**This is not the finding it looks like, and the reason is the data.** Only contracts whose free continuous series could be validated are here: metals, soybeans, and the financials. Crude, natural gas and corn are excluded because their series carry no roll return and overstate what is achievable by up to 23%/yr. Those excluded markets are a large part of where these systems were actually developed and traded -- the Turtles were in energy and grains, not in copper. So the honest statement is narrow: **the futures systems did not recover on the futures that can be trusted here, and those are not the futures they were built for.**

One further reason to read this narrowly: most of what does well on futures is on `ES=F`, an equity index contract, and it is the equity-index rules that do it. That is the section above reappearing rather than anything about futures.

The rules whose sources name no market at all — `bollinger-breakout`, `bollinger-reversion`, `dual-ma`, `macd`, `triple-ma` — sit at a median of 3.6. There is nowhere to move them to. A rule that never said where it worked cannot be defended on the grounds that it was being tested in the wrong place.

## What it costs to actually trade it

Every score above is computed at one of three cost presets. Those are defensible for a desk with per-share commissions and are optimistic for the person placing the orders. `Costs are modelled, not realised` below has always said so. This section says how much it is worth.

The whole study was re-run at a retail cost, with a control at the original preset on the same bytes, so the comparison isolates one variable:

| Class | Preset | Retail | Basis for the retail figure |
|---|---:|---:|---|
| equity | 0.85 bp | 25.5 bp | An all-in retail ETF ticket at modest size. Deliberately conservative: a broker charging a per-*order* minimum rather than a per-share rate costs several times this on a small ticket, and that is the common retail case |
| crypto | 6.5 bp | 60.5 bp | Coinbase's published `Intro 1` tier, 60 bp maker below $1,000 of 30-day volume. Confirmed against a live account's fee tier |
| futures | 1.2 bp | 5.0 bp | Raised least on purpose. A round turn is a few dollars against six-figure notional, and inventing a cost the authors never faced is the error `FUTURES_LIQUID` exists to avoid |

**The control matters more than the re-run.** The cache expires a daily bar after one bar interval, so re-running later refetches every series and each cell comes back with a different fingerprint. That comparison would measure cost *and* a window shift, and `Choosing the window` above is the reason not to accept it. So the presets were run a second time against the pinned cache. **1,009 of the 1,016 cells match on fingerprint, seed and bar count**, and differ only in `cost_per_turnover`; the rest are excluded.

- Median score **3.8 → 0.7** across 1,009 cells.
- **Of the 74 cells at PLAUSIBLE or better, 17 survive repricing.** 77% destroyed; their median falls 78.1 → 35.2.
- SURVIVED goes **28 → 4**. NO EDGE FOUND goes 809 → 916.

| Cut | Cells | Preset | Retail |
|---|---:|---:|---:|
| equity | 360 | 11.5 | 0.5 |
| futures | 126 | 6.5 | 1.0 |
| crypto | 523 | 1.7 | 0.7 |
| daily | 666 | 10.7 | 0.8 |
| daily-matched | 180 | 3.8 | 0.6 |
| hourly | 163 | 0.6 | 0.4 |

Hourly barely moves because it was already dead at preset cost. Daily is where the damage lands, and daily is where every survivor in this study lives.

**What decides survival is turnover, not the rule.** Sorting the survivors by family and market makes the mechanism plain: the trend rules that live through it are on the market that took the *largest* cost increase, and the reversion rules that live through it are on the one that took the *smallest*. A rule earns some amount of gross return per unit of capital it churns, and whether it survives is that number against the cost of churning. A fast rule can only live where trading is nearly free.

**Some cells score higher at retail cost, and that is an artifact rather than a result.** Raising cost degrades the best cell in a grid more than the published one, which shrinks the search premium and lightens the overfitting penalty. Annualised Sharpe still falls. They are not strategies that benefit from fees.

**This qualifies the headline rather than replacing it.** The study measures whether an edge can be told apart from noise once the search behind it is priced in, and that is unchanged. What this adds is that for most of the canon the distinction stops mattering, because the edge is smaller than the cost of collecting it.

## By strategy

Every rule at the parameters its own source published, across every instrument and cadence it was run on.

| Strategy | Family | Cells | Median | Best cell | PLAUSIBLE+ | Median SR |
|---|---|---:|---:|---:|---:|---:|
| `n-down-days` | reversion | 57 | 19.6 | 95.0 | 33% | 0.28 |
| `turn-of-month` | seasonal | 47 | 19.3 | 92.5 | 11% | 0.32 |
| `golden-cross` | trend | 57 | 19.2 | 92.7 | 9% | 0.34 |
| `price-vs-ma` | trend | 57 | 18.9 | 94.3 | 16% | 0.30 |
| `rsi2-connors` | reversion | 57 | 17.4 | 93.4 | 19% | 0.36 |
| `tsmom` | trend | 57 | 9.8 | 53.6 | 0% | 0.06 |
| `triple-ma` | trend | 57 | 7.5 | 87.1 | 9% | 0.03 |
| `dual-ma` | trend | 57 | 4.7 | 75.5 | 4% | 0.10 |
| `vol-target-trend` | trend | 57 | 4.1 | 69.5 | 5% | 0.04 |
| `keltner-breakout` | breakout | 57 | 1.6 | 68.6 | 2% | -0.19 |
| `chandelier` | breakout | 57 | 1.4 | 73.6 | 2% | -0.12 |
| `donchian` | breakout | 57 | 0.9 | 84.3 | 5% | -0.09 |
| `macd` | trend | 57 | 0.8 | 82.8 | 7% | -0.07 |
| `williams-r` | reversion | 57 | 0.7 | 73.6 | 9% | -0.24 |
| `bollinger-reversion` | reversion | 57 | 0.6 | 72.9 | 5% | -0.21 |
| `stochastic` | reversion | 57 | 0.6 | 69.8 | 2% | -0.22 |
| `rsi-reversion` | reversion | 57 | 0.6 | 54.3 | 0% | -0.15 |
| `bollinger-breakout` | breakout | 57 | 0.4 | 52.4 | 0% | -0.26 |

## What happened when I tried to build one that works

*This section is narrative, not generated. The eight studies below are not in `study.db` and the figures are transcribed from their runners, each of which carries a pre-registration written before the run. Everything else in this document is computed.*

A study that only prosecutes other people's rules invites one obvious reply: that the author would not hold his own ideas to it. So here is what happened when I did. Seven attempts after this one, each pre-registered with its predictions written down first, all on liquid ETFs at a retail cost of 25.5 bps per turnover.

| # | What I tried | Result |
|---|---|---|
| 1 | Legs from the canon that clear cost, selected in sample | portfolio Sharpe **+0.467** |
| 2 | The same legs, walk-forward, selection seeing only the past | **+0.013** |
| 3 | Inverse-vol allocation, no timing at all | beats its benchmark, loses to SPY by **1.26%/yr** at matched vol |
| 4 | Cross-sectional momentum, 9 cross-asset ETFs | **+0.88 sd** from a random-rotation null |
| 5 | Cross-sectional momentum, 9 sector SPDRs, 27.6 yr | loses to equal-weight by **1.58%/yr** |
| 6 | Dollar-neutral long/short, market removed | gross Sharpe **+0.081**, t = **+0.42** |
| 7 | Yield curve, vol term structure, credit as overlays | none beats a 200-day moving average |

Four of those had a positive in-sample number. None survived. Every one of them was beaten by holding the index at matched risk.

### Three findings that generalise

**The in-sample premium was almost the whole result.** Selecting the legs whose edge per turnover cleared 25.5 bps gave a portfolio Sharpe of +0.467. Re-running so the selection could only ever see the past gave **+0.013** across 17.3 years and 18 annual rebalances, against SPY's +0.929 over the same window. The criterion was not worthless -- it was worth +1.608 Sharpe over taking every leg -- but it carried the book from catastrophic to flat, and flat lost to the index by 15.7 points of CAGR.

**Effective breadth is bounded by correlation, not by instrument count.** `n / (1 + (n-1)rho)` asymptotes at `1/rho`. Nine sector SPDRs correlate 0.599, giving effective breadth of **1.6 of 9** -- and five hundred sectors would give 1.67. Grinold's `IR = IC x sqrt(BR)` then caps what any ranking signal can deliver, whatever its quality. Adding names to a universe that moves together buys nothing, which is worth knowing before building the pipeline to fetch them.

**Cost was the second problem, not the first.** The obvious reading of these failures is that retail cost eats a real edge. It does not survive the decomposition. The walk-forward book averaged 35% invested and earned +2.51%/yr *gross*; holding 35% of the same nine assets with no rules and no trading earned **+3.91%/yr**. The timing destroyed value before a cent of cost. Strip the market out of the sector book entirely and gross alpha is +0.081 Sharpe over 27.6 years, **0.42 standard errors from zero** -- there was no alpha for cost to eat. The same signal grosses +0.596 long-only, so essentially all of that was market exposure wearing a signal's clothing.

### The bit that should worry a reader most

Across those eight studies I found **six** verdict lines in my own harness that printed a conclusion the numbers beside them did not support. A `> 0` test firing on a gross Sharpe 0.42 standard errors from zero and announcing that the signal existed. A hardcoded band reporting *clears retail spreads* for a symbol whose own row read -48%. A conditional prediction marked CONFIRMED when its premise was false. A correlation of -0.796 captioned *unrelated*. An effective breadth of **139.6 of 9** -- more independent bets than assets, which is arithmetically impossible and was printed anyway.

None crashed. None would have been caught by a test. One would have produced a wrong headline rather than an overstated one. `falsify` prosecutes strategies, and nothing prosecutes the harness that calls it -- which is where, in this project, the author was wrong most often.

### What this does and does not claim

It does not claim markets are efficient, or that nothing works. Eight studies on liquid ETFs at retail cost is a narrow slice, and every one of them reads the same input: prices, and in the eighth, the prices of *other* instruments. Nothing here touches fundamentals, positioning, flow, order books or text, and the eighth study makes no claim about non-price inputs generally -- it tested three specific ones.

What it does establish is narrower and more useful: **functions of past daily closes, on small liquid universes, at a cost anyone actually pays, are exhausted.** Eighteen published rules, plus ranking, plus inverse-vol, plus neutralisation, plus three macro overlays -- and the thing that beat all of them, on every window, was holding the index at matched risk.

## What this does not establish

**The true number of trials is far larger than the grid.** Each cell deflates by a few dozen combinations. The real search behind `RSI(14) at 30/70` is fifty years of practitioners trying everything and publishing what worked. Every score here is therefore an **upper bound**.

**The futures series are front-month splices, and three markets were dropped because of it.** Free continuous futures data carries no roll return, so it tracks something spot-like that nobody can hold. Measured against a fund that does hold the asset, the wedge is 0.3%/yr for gold and 23.3%/yr for natural gas. Anything above ~1.5%/yr was excluded, which removed crude, natural gas and corn -- a large part of where the futures systems in this canon were actually developed. What remains is metals, soybeans and the financials, and even there the series is a splice rather than a back-adjusted contract. Doing this properly needs data that costs money.

**Survivorship runs through the whole asset list.** Every instrument still trades. Companies that went to zero are absent; delisted crypto is absent twice over, because exchanges remove the pair and the history with it. This flatters long-biased rules. Index ETFs mitigate it and nothing free eliminates it.

**These are clean-room implementations, not the sources' code.** They were written from published descriptions against a truncation test, so the causality results say nothing about the lookahead rate in real implementations -- which is the more interesting question and a different study.

**A low score is not proof a rule does not work.** It is a statement that this sample cannot distinguish it from noise once the search that produced it is priced in. That is a weaker claim, and it is the only one the arithmetic supports.

**Costs are modelled, not realised.** Liquid-instrument rates, with no market impact, no partial fills and no borrow that ever goes special. Real execution is worse, so this errs toward flattering. `What it costs to actually trade it` measures by how much: the presets used elsewhere in this document are the optimistic case, deliberately, and the pessimistic case is a section of its own rather than a disclaimer.

## Reproducing it

```bash
python -m corpus.run --out corpus/study.db
python -m corpus.aggregate
```

- falsify `0.1.2`, commit `03f1c2f-dirty`
- Python 3.12.7, numpy 2.5.1, scipy 1.18.0
- 100 permutations per cell, study seed `20260727`
- Per-cell seeds derive from the study seed and the cell's identity, so a single cell run alone reproduces its number exactly.

`corpus/study.db` may hold more than one run against the same seed. `main` is the study reported above; `retail` and `preset-now` are the cost comparison -- the retail rates, and the presets replayed against the same pinned cache so the pair differs only in cost. Because cell seeds derive from the study seed and the cell's identity rather than the run id, the two are directly comparable.

Data fingerprints (SHA-256 over closes and timestamps, first 16 hex) for all 57 series are in `results.csv`. Free feeds revise history; if your fingerprints differ, your data differs, and the numbers should be expected to.
