"""KRX SQLite(읽기 전용) -> 연도별 parquet 캐시. 연도 단위로 병렬 처리한다."""
import os
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("KRX_DATA_DIR", Path.home() / "Documents/project/quant-krx-data/data"))
ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("KRX_CACHE_DIR", ROOT / "cache"))                               # 계산 중간 파일. 주문 목록(orders.py)은 다른 자리를 쓴다
RESULTS, TRIALS = ROOT / "results", ROOT / "research" / "results"                           # 확정 전략의 결과, 실험 결과
COLS = ("trade_date,market,ticker,name,open,high,low,close,change_krw,return_pct,"
        "volume,trading_value_krw,market_cap_krw,listed_shares")


def connect(name):
    return sqlite3.connect((DATA / name).as_uri() + "?mode=ro", uri=True)


def dump_year(year, until="9999-12-31"):
    db = connect("krx.sqlite3")
    # trade_date가 기본키의 첫 열이므로 범위 조회가 빠르다
    df = pd.read_sql_query(
        f"SELECT {COLS} FROM daily_prices WHERE trade_date >= ? AND trade_date < ? AND trade_date <= ?",
        db, params=(f"{year}-01-01", f"{year + 1}-01-01", until))
    db.close()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df.to_parquet(CACHE / f"prices_{year}.parquet", index=False)
    return year, len(df)


def main():
    CACHE.mkdir(exist_ok=True)
    t = time.time()
    db = connect("krx.sqlite3")
    lo, hi = db.execute("SELECT MIN(trade_date), MAX(trade_date) FROM collection_days WHERE kospi_rows > 0").fetchone()
    db.close()
    workers = max(1, min(6, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers) as ex:
        for year, n in ex.map(dump_year, range(int(lo[:4]), int(hi[:4]) + 1)):
            print(year, f"{n:,}")
    print(f"완료 {time.time() - t:.0f}s ({lo} ~ {hi})")


if __name__ == "__main__":
    sys.exit(main())
