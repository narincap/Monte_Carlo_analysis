"""
TradingView scraper using the unofficial tvdatafeed library.

Install:
    pip install --upgrade git+https://github.com/rongardF/tvdatafeed.git

Usage:
    python -m utils.tradingview_scraper AAPL NASDAQ 1D 500
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

try:
    from tvDatafeed import TvDatafeed, Interval
except ImportError as e:
    sys.exit(
        "tvdatafeed is not installed. Run:\n"
        "  pip install --upgrade git+https://github.com/rongardF/tvdatafeed.git"
    )


INTERVAL_MAP = {
    "1m": Interval.in_1_minute,
    "5m": Interval.in_5_minute,
    "15m": Interval.in_15_minute,
    "30m": Interval.in_30_minute,
    "1h": Interval.in_1_hour,
    "4h": Interval.in_4_hour,
    "1D": Interval.in_daily,
    "1W": Interval.in_weekly,
    "1M": Interval.in_monthly,
}


def fetch(symbol: str, exchange: str, interval: str = "1D", n_bars: int = 500) -> pd.DataFrame:
    tv = TvDatafeed(
        username=os.getenv("TV_USERNAME"),
        password=os.getenv("TV_PASSWORD"),
    )
    if interval not in INTERVAL_MAP:
        raise ValueError(f"interval must be one of {list(INTERVAL_MAP)}")
    df = tv.get_hist(symbol=symbol, exchange=exchange,
                     interval=INTERVAL_MAP[interval], n_bars=n_bars)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {exchange}:{symbol}")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Scrape OHLCV history from TradingView.")
    p.add_argument("symbol", help="Ticker, e.g. AAPL")
    p.add_argument("exchange", help="Exchange, e.g. NASDAQ, NYSE, BINANCE")
    p.add_argument("interval", nargs="?", default="1D",
                   help=f"One of {list(INTERVAL_MAP)} (default 1D)")
    p.add_argument("n_bars", nargs="?", type=int, default=500,
                   help="Number of bars to fetch (default 500)")
    p.add_argument("--out", default=None, help="CSV output path")
    args = p.parse_args()

    df = fetch(args.symbol, args.exchange, args.interval, args.n_bars)
    out = Path(args.out or f"{args.exchange}_{args.symbol}_{args.interval}.csv")
    df.to_csv(out)
    print(f"Wrote {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
