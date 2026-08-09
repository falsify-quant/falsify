"""On-disk bar cache, so the study depends on a snapshot rather than on two web APIs.

Three reasons this is not just `load()` with a memo:

**Reproducibility.** Re-running the study a month later against live endpoints produces
different numbers for every cell, and there is no way afterwards to tell a real change
from a month of extra data. The cache freezes the input.

**Fingerprints.** Each series gets a SHA-256 over its closes and timestamps. It goes into
the results database next to every verdict, so a third party can confirm they are looking
at the same history rather than assuming it. A study whose data cannot be identified is
an anecdote with error bars.

**Rate limits.** Coinbase pages 300 candles at a time; eight thousand hourly bars is
twenty-seven requests, and the study touches each series once per strategy. Without a
cache the run is mostly `time.sleep`.

Everything stored is a plain numeric array in an `.npz`, so loading it executes nothing --
`np.load` refuses object arrays by default and there is no reason to relax that here.

The cache directory is deliberately outside version control: it is tens of megabytes of
redistributable-but-not-mine market data. The fingerprints are what get committed.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from falsify_quant.data import load_crypto, load_equity
from falsify_quant.spec import Bars

__all__ = ["CACHE_DIR", "fingerprint", "get", "describe", "warm"]

CACHE_DIR = Path(__file__).resolve().parent / "data"

_FIELDS = ("open", "high", "low", "close", "volume", "ts")


def fingerprint(bars: Bars) -> str:
    """A stable 16-hex-character identity for a price series.

    Over closes and timestamps only. Volume is excluded on purpose: vendors revise it
    after the fact far more often than they revise prices, and a fingerprint that changes
    when nothing you tested on changed is a fingerprint people learn to ignore.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(bars.close, dtype=np.float64).tobytes())
    if bars.ts is not None:
        h.update(np.ascontiguousarray(bars.ts, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class Entry:
    symbol: str
    asset_class: str
    interval: str
    path: Path

    @property
    def exists(self) -> bool:
        return self.path.exists()


def _entry(symbol: str, asset_class: str, interval: str) -> Entry:
    # `=` is legal on POSIX and awkward everywhere else, and every futures ticker has one.
    safe = symbol.replace("/", "-").replace("\\", "-").replace("=", "_")
    return Entry(symbol, asset_class, interval,
                 CACHE_DIR / f"{asset_class}_{safe}_{interval}.npz")


def _to_bars(z, symbol: str) -> Bars:
    kw = {f: z[f] for f in _FIELDS if f in z.files and z[f].size}
    return Bars(symbol=str(z["symbol"]) if "symbol" in z.files else symbol, **kw)


# Seconds per bar. An entry cannot be improved by refetching until a further bar has
# closed, which makes "one interval" the principled expiry rather than an arbitrary TTL.
_INTERVAL_S = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "6h": 21600, "1d": 86400}


def _is_stale(e: Entry, interval: str) -> bool:
    """True when the entry is old enough that a refetch would add at least one bar.

    This module already recorded `fetched_utc` in the sidecar and then never read it
    back, so a cached series was returned forever no matter how old it was. That is
    how two machines came to hold different data under the same filename and score
    the same strategy 30 points apart (2026-08-01). Provenance you do not act on is
    not provenance. An entry with no sidecar is treated as stale so the entries
    written before this check existed heal themselves on first use.
    """
    side = e.path.with_suffix(".json")
    if not side.exists():
        return True
    try:
        meta = json.loads(side.read_text(encoding="utf-8"))
        fetched = datetime.fromisoformat(meta["fetched_utc"])
    except Exception:
        return True
    if fetched.tzinfo is None:
        fetched = fetched.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - fetched).total_seconds()
    return age >= _INTERVAL_S.get(interval, 86400)


class CachedSeriesTooShort(ValueError):
    """A cached entry cannot answer a request for more bars than it was fetched with."""


def _too_short(e: Entry, bars: int) -> str | None:
    """Complain if the cached entry was capped by a SMALLER earlier request.

    `bars` was accepted and then ignored on every cache hit, so asking for more
    history than a previous caller asked for silently returned the previous
    caller's window. It cost a study four years and reduced the dot-com bust to
    62 bars, under a run that reported 27.6 years in its own header
    (2026-08-08). Worse, `_is_stale` refetches after one interval, so the same
    code returned a different window depending on how recently anything else had
    touched the symbol. A wrong date range is the one error this project has
    already documented at length and it does not announce itself.

    The distinction that matters is why the series is short. A series capped by
    an earlier `bars` argument can be improved by refetching; one that is short
    because the asset has no more history cannot, and must not be treated as a
    fault. Only the first is knowable, and only once `requested_bars` is on
    record -- hence the split below.
    """
    side = e.path.with_suffix(".json")
    if not side.exists():
        return None
    try:
        meta = json.loads(side.read_text(encoding="utf-8"))
    except Exception:
        return None

    req, have = meta.get("requested_bars"), meta.get("bars")
    if req is not None and bars > req:
        return (
            f"cached with bars={req} but bars={bars} was requested, so this entry "
            f"holds at most {have} bars and cannot answer the larger request"
        )
    if req is None and have is not None and bars > have:
        return (
            f"cached before request sizes were recorded, holding {have} bars "
            f"against a request for {bars}. It may have been capped by a smaller "
            f"earlier request, or {e.symbol} may simply not have that much "
            f"history -- from this entry alone the two are indistinguishable"
        )
    return None


def get(
    symbol: str,
    asset_class: str,
    *,
    interval: str = "1d",
    bars: int = 6000,
    refresh: bool = False,
) -> Bars:
    """Return a cached series, downloading it once if it is not there yet.

    Raises `CachedSeriesTooShort` when the cached entry was fetched under a
    smaller `bars` and therefore cannot serve this one. Refetching automatically
    would be the wrong repair: this module exists to freeze the input, and
    `corpus/study.db` and `FINDINGS.md` pin series by fingerprint, so silently
    replacing one to satisfy a larger request would alter the input of a
    published study. The caller is told instead, and decides.
    """
    e = _entry(symbol, asset_class, interval)
    if e.exists and not refresh and not _is_stale(e, interval):
        complaint = _too_short(e, bars)
        if complaint is not None and "indistinguishable" in complaint:
            warnings.warn(f"{symbol} {interval}: {complaint}", RuntimeWarning,
                          stacklevel=2)
        elif complaint is not None:
            raise CachedSeriesTooShort(
                f"{symbol} {interval}: {complaint}. Pass refresh=True to refetch "
                f"-- but note that changes this series' fingerprint, and any "
                f"published result pinned to the old one no longer describes the "
                f"data in the cache. To read more history without touching the "
                f"cache, call falsify_quant.data.load_equity/load_crypto directly."
            )
        with np.load(e.path) as z:
            return _to_bars(z, symbol)

    if asset_class == "crypto":
        got = load_crypto(symbol, interval=interval, bars=bars)
    else:
        got = load_equity(symbol, bars=bars)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {f: np.asarray(getattr(got, f)) for f in _FIELDS if getattr(got, f) is not None}
    payload["symbol"] = np.array(got.symbol)
    np.savez_compressed(e.path, **payload)

    meta = {
        "symbol": symbol,
        "asset_class": asset_class,
        "interval": interval,
        "fingerprint": fingerprint(got),
        "bars": len(got),
        # What was ASKED for, next to what arrived. Without both, a short series
        # cannot be told apart from a series capped by a small request, which is
        # the ambiguity that let a silently truncated window through.
        "requested_bars": bars,
        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "first_ts": float(got.ts[0]) if got.ts is not None else None,
        "last_ts": float(got.ts[-1]) if got.ts is not None else None,
    }
    e.path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return got


def describe(bars: Bars) -> dict:
    """The provenance block stored alongside every verdict."""
    out: dict = {"fingerprint": fingerprint(bars), "bars": len(bars)}
    if bars.ts is not None:
        out["first"] = datetime.fromtimestamp(float(bars.ts[0]), timezone.utc).date().isoformat()
        out["last"] = datetime.fromtimestamp(float(bars.ts[-1]), timezone.utc).date().isoformat()
    return out


def warm(assets, *, interval_for, bars_for, refresh: bool = False, log=print) -> dict[str, str]:
    """Download everything up front so the study itself never touches the network.

    Failures are reported and skipped rather than fatal. Free endpoints delist things,
    rename things and rate-limit without warning, and losing a nine-hour study run to one
    missing ticker is not a reasonable failure mode.
    """
    prints: dict[str, str] = {}
    for a in assets:
        try:
            b = get(a.symbol, a.asset_class, interval=interval_for(a),
                    bars=bars_for(a), refresh=refresh)
            d = describe(b)
            prints[a.symbol] = d["fingerprint"]
            log(f"  {a.symbol:<10} {d['bars']:>6} bars  "
                f"{d.get('first', '?')} -> {d.get('last', '?')}  {d['fingerprint']}")
        except Exception as exc:  # noqa: BLE001 -- one bad ticker must not end the study
            log(f"  {a.symbol:<10} SKIPPED: {type(exc).__name__}: {exc}")
    return prints
