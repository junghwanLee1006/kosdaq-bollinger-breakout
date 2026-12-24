"""연도별 캐시 -> 날짜 x 종목 행렬(.npy). 수정주가, 볼린저밴드(250, 1.39), 유니버스 필터를 만든다."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE, connect

BB_N, BB_K = 250, 1.39


def rolling_mean_std(x, n):
    """NaN이 하나라도 있으면 NaN. 표준편차는 HTS와 같은 모표준편차(ddof=0)."""
    r = pd.DataFrame(x).rolling(n, min_periods=n)
    return r.mean().to_numpy(), r.std(ddof=0).to_numpy()


def fix_halt_resets(f, traded, listed, shares, close):
    """거래정지 후 재개일에는 기준가가 시초가로 재설정된다.
    주식 수가 그대로면 가격 변화는 실제 손익이므로 조정하지 않는다(f=1).
    주식 수도 바뀌고 시총이 20% 넘게 어긋나면(인적분할 등) 기준가 조정을 유지하고 odd로 표시한다."""
    f, odd = f.copy(), np.zeros(f.shape, bool)
    fixed = 0
    rows, cols = np.nonzero(traded[1:] & ~traded[:-1] & listed[:-1])
    for i, j in zip(rows + 1, cols):
        p = i - 1
        while p >= 0 and listed[p, j] and not traded[p, j]:
            p -= 1
        if p < 0 or not listed[p, j]:
            continue
        cf = np.prod(f[p + 1:i + 1, j])
        shr = shares[i, j] / shares[p, j]
        if abs(cf - 1) < 1e-9:
            # 원자료가 병합·감자를 기준가에 반영하지 않은 경우: 주식 수 비율로 조정
            if shr < 0.5 and close[i, j] / close[p, j] > 2.1:
                f[i, j], odd[i, j] = 1 / shr, True
                print("  기준가 누락 보정", i, j, f"주식 수 x{shr:.5f}")
            continue
        # 주식 수가 절반 미만으로 줄었는데 기준가가 1원 등으로 잘못 기록된 경우(기준가 0.05배 미만. 인적분할은 이 범위에 들지 않는다): 주식 수 비율로 조정
        if shr < 0.5 and cf < 0.05:
            f[p + 1:i + 1, j] = 1.0
            f[i, j], odd[i, j] = 1 / shr, True
            print("  기준가 오류 보정", i, j, f"주식 수 x{shr:.5f} 기준가 x{cf:.5f}")
            continue
        # 재개일 시초가는 평가가격의 50~200%에서만 정해진다. 그 밖이면 주식 수 변경 시점이 어긋난 병합·감자다.
        if abs(shr - 1) < 0.03 and 0.45 <= cf <= 2.05:
            f[p + 1:i + 1, j] = 1.0
            fixed += 1
        elif abs(shr - 1) < 0.03 or not 0.8 <= cf * shr <= 1.25:
            odd[i, j] = True
    print(f"정지 후 기준가 재설정 보정 {fixed}건, 판별 불가(표시만) {odd.sum()}건")
    return f, odd


def pending_bonus(f, shares, traded, max_wait=60):
    """무상증자 권리락(f<0.8) 후 신주가 상장될 때까지는 늘어난 주식을 팔 수 없다. 그 기간을 표시한다."""
    pend = np.zeros(f.shape, bool)
    for i, j in zip(*np.nonzero(f < 0.8)):
        if i == 0 or not shares[i, j] / shares[i - 1, j] < 1.05:
            continue
        need = shares[i - 1, j] * (1 + 0.8 * (1 / f[i, j] - 1))
        k = np.flatnonzero(shares[i:i + max_wait, j] >= need)
        if len(k):
            pend[i:i + k[0], j] = True
        elif i + max_wait > len(f) and shares[i, j] == shares[i - 1, j] and traded[i - 1, j]:      # 자료의 끝이라 아직 상장되지 않은 신주. 분할·감자로 기준가가 바뀐 경우는 뺀다
            pend[i:, j] = True
    return pend


def main():
    t0 = time.time()
    files = sorted(CACHE.glob("prices_*.parquet"))
    with ThreadPoolExecutor(6) as ex:
        d = pd.concat(ex.map(pd.read_parquet, files), ignore_index=True)
    dates = np.sort(d.trade_date.unique())
    tickers = np.sort(d.ticker.unique())
    di = np.searchsorted(dates, d.trade_date.to_numpy())
    ti = pd.Index(tickers).get_indexer(d.ticker)
    shape = (len(dates), len(tickers))

    def panel(v, dtype=np.float64, fill=np.nan):
        m = np.full(shape, fill, dtype)
        m[di, ti] = v
        return m

    close = panel(d.close)
    base = panel(d.close - d.change_krw)          # 거래소 기준가
    prev = pd.DataFrame(close).ffill().shift().to_numpy()
    f = np.where(np.isfinite(prev) & np.isfinite(base) & (base > 0), base / prev, 1.0)
    vol = panel(d.volume, fill=0)
    traded = vol > 0
    shares = panel(d.listed_shares)
    f, odd = fix_halt_resets(f, traded, np.isfinite(close), shares, close)
    pend = pending_bonus(f, shares, traded)
    print(f"무상증자 신주 상장 대기 {int((pend[1:] & ~pend[:-1]).sum())}건")
    # t일 이전 가격에 곱할 계수 = t일 이후(당일 포함) 기준가 조정의 누적곱
    fut = np.cumprod(f[::-1], axis=0)[::-1]
    adj = np.vstack([fut[1:], np.ones((1, shape[1]))])

    o, h, l = (panel(d[c]) for c in ("open", "high", "low"))
    ok = traded & (o > 0) & (h > 0) & (l > 0)     # 정상적으로 시가가 형성된 날
    aclose = close * adj
    aopen = np.where(ok, o * adj, np.nan)
    ahigh = np.where(ok, h * adj, np.nan)
    alow = np.where(ok, l * adj, np.nan)

    ma, sd = rolling_mean_std(aclose, BB_N)
    value = panel(d.trading_value_krw, fill=0)
    listed = np.isfinite(close)
    val20 = pd.DataFrame(np.where(listed, value, np.nan)).rolling(20, min_periods=20).mean().to_numpy()

    common = np.array([t.endswith("0") for t in tickers])       # 끝자리 0 = 보통주
    spac = panel(d.name.str.contains("스팩"), dtype=bool, fill=False)
    spac_recent = pd.DataFrame(spac.astype(np.float32)).rolling(BB_N, min_periods=1).max().to_numpy() > 0
    halted20 = pd.DataFrame((listed & ~traded).astype(np.float32)).rolling(20, min_periods=1).sum().to_numpy() > 0

    out = dict(aclose=aclose, aopen=aopen, ahigh=ahigh, alow=alow, rawclose=close, rawopen=np.where(ok, o, np.nan),
               base=base, ma250=ma, sd250=sd, val20=val20, mcap=panel(d.market_cap_krw), odd=odd, pend=pend, value=value,
               eligible=common[None, :] & ~spac_recent & ~halted20 & listed & np.isfinite(sd),
               kosdaq=panel(d.market == "KOSDAQ", dtype=bool, fill=False))
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda kv: np.save(CACHE / f"m_{kv[0]}.npy", kv[1]), out.items()))

    # 가격에서 파생되는 캐시는 병렬 실행 중 동시 생성되지 않도록 여기서 만든다
    for old in [*CACHE.glob("sma_*.npy"), *CACHE.glob("rank_*.npy")]:
        old.unlink()
    for n in (20, 60, 120):
        np.save(CACHE / f"sma_{n}.npy", pd.DataFrame(aclose).rolling(n, min_periods=n).mean().to_numpy())

    db = connect("market_data.sqlite3")
    idx = pd.read_sql_query("SELECT trade_date, symbol, close FROM market_prices WHERE symbol IN ('KOSPI','KOSDAQ') "
                            "AND source IN ('kospi','kosdaq')", db, parse_dates=["trade_date"])
    db.close()
    idx.pivot(index="trade_date", columns="symbol", values="close").reindex(dates).to_parquet(CACHE / "index.parquet")
    names = d.drop_duplicates("ticker", keep="last").set_index("ticker").name.reindex(tickers)
    json.dump(dict(dates=[str(x)[:10] for x in dates], tickers=list(tickers), names=list(names)),
              open(CACHE / "meta.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{shape} 저장 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
