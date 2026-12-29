"""돌파 신호(코스닥 1.65σ, 코스피 1.56σ)마다 그날 종가까지 알 수 있는 특징과 이후 결과를 계산해 cache/signals.parquet에 저장한다.
기존 필터는 쓰지 않는다. 매매가 가능한 최소 조건(보통주, 20일 평균 거래대금 3억, 500원 이상)만 둔다."""
import _root
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE, connect
from engine import COMMISSION, Data, buyable, sellable

K = {"KOSPI": 1.56, "KOSDAQ": 1.65}
SLIP = .002                      # 거래대금 하한을 낮췄으므로 슬리피지를 0.2%로 높인다
BASE = dict(min_value=3e8, min_price=500)
HOLDS = (20, 60, 120)
_D = None


def init():
    global _D
    _D = Data()


def base_signals(D):
    a, b = D.signals(k=K["KOSDAQ"], **BASE), D.signals(k=K["KOSPI"], **BASE)
    return np.where(D.kosdaq, a, b)


def outcome(D, t, j):
    """t일 신호의 결과. 매수 불가면 None."""
    i = t + 1
    if i >= D.T or not np.isfinite(D.aclose[i, j]) or not buyable(D, i, j):
        return None
    e = D.aopen[i, j] * (1 + SLIP) * (1 + COMMISSION)
    c = D.aclose[i:i + 121, j]
    gone = np.flatnonzero(~np.isfinite(c))
    last = i + (gone[0] if len(gone) else len(c)) - 1
    out = {}
    for h in HOLDS:
        x = i + h
        while x <= last and not sellable(D, x, j):
            x += 1
        if x <= last:
            px = D.aopen[x, j]
        elif len(gone):
            x, px = last, D.aclose[last, j]        # 보유 중 상장폐지
        else:
            out[f"ret{h}"] = np.nan                # 데이터 끝
            continue
        out[f"ret{h}"] = px * (1 - SLIP) * (1 - COMMISSION - D.tax[x]) / e - 1
    p = c[:60][np.isfinite(c[:60])] / e - 1
    out |= dict(max60=p.max(), min60=p.min(), **{f"c{n}": p[n - 1] if len(p) >= n else np.nan for n in (3, 5, 10, 20)})
    return out


def control_points(D, per=2, seed=0):
    """신호마다 같은 날·같은 시장에서 250일선 위에 있지만 돌파하지 않은 종목을 per개씩 무작위로 뽑는다(대조군)."""
    s, U, rng, out = base_signals(D), D.universe(**BASE), np.random.default_rng(seed), np.zeros(D.aclose.shape, bool)
    with np.errstate(invalid="ignore"):
        pool = U & ~s & (D.aclose > D.ma250)
    for t in np.flatnonzero(s.any(1)):
        for k in (False, True):
            n, c = (s[t] & (D.kosdaq[t] == k)).sum() * per, np.flatnonzero(pool[t] & (D.kosdaq[t] == k))
            if n and len(c):
                out[t, rng.choice(c, min(n, len(c)), replace=False)] = True
    return out


def chunk(a):
    cols, control = a
    D = _D
    s = (control_points(D) if control else base_signals(D))[:, cols]
    t, q = np.nonzero(s)
    df = lambda x: pd.DataFrame(np.asarray(x[:, cols]))
    c, o, h, l, v, m = (df(getattr(D, n)) for n in ("aclose", "aopen", "ahigh", "alow", "value", "mcap"))
    ma, sd = df(D.ma250), df(D.sd250)
    kos = D.kosdaq[:, cols]
    up = ma + sd * np.where(kos, K["KOSDAQ"], K["KOSPI"])
    r = c / c.shift() - 1
    val20 = v.rolling(20).mean()
    above = (c > up).to_numpy()
    since = np.zeros(above.shape)                    # 직전 상단 위 종가 이후 지난 거래일
    run = np.full(above.shape[1], 250.0)
    for k in range(len(above)):
        since[k] = run
        run = np.where(above[k], 1, np.minimum(run + 1, 250))
    with np.errstate(all="ignore"):
        F = {
            "당일상승률": r, "5일수익률": c / c.shift(5) - 1, "20일수익률": c / c.shift(20) - 1, "60일수익률": c / c.shift(60) - 1,
            "120일수익률": c / c.shift(120) - 1, "250일수익률": c / c.shift(249) - 1,
            "20일선이격": c / c.rolling(20).mean() - 1, "250일선이격": c / ma - 1, "250일선기울기": ma / ma.shift(60) - 1,
            "52주고점대비": c / c.rolling(250).max() - 1, "52주저점대비": c / c.rolling(250).min() - 1,
            "밴드폭(σ/250일선)": sd / ma, "20일변동성": r.rolling(20).std(), "120일변동성": r.rolling(120).std(),
            "20일최대일간상승": r.rolling(20).max(), "직전돌파후경과일": pd.DataFrame(since),
            "종가위치(고저)": (c - l) / (h - l).where(h > l), "시가갭": o / c.shift() - 1,
            "당일거래대금/20일": v / val20, "거래대금20일/120일": val20 / v.rolling(120).mean(),
            "회전율(20일)": val20 / m, "당일회전율": v / m, "거래대금(20일)": val20, "시가총액": m, "주가": df(D.rawclose),
            "상장후경과일": c.notna().cumsum(),
        }
    d = pd.DataFrame({n: x.to_numpy(dtype=float)[t, q] for n, x in F.items()})
    d.insert(0, "t", t)
    d.insert(1, "j", np.asarray(cols)[q])
    res = [outcome(D, a, b) for a, b in zip(d.t, d.j)]
    ok = np.array([x is not None for x in res])
    d["buyable"] = ok
    return pd.concat([d, pd.DataFrame([x or {} for x in res])], axis=1)


def market_features(D):
    """시장별 지수·시장폭 특징(날짜 x 시장)."""
    U = D.universe(**BASE)
    s = base_signals(D)
    out = {}
    for m, mask in (("KOSPI", ~D.kosdaq), ("KOSDAQ", D.kosdaq)):
        x = D.index[m].ffill().reset_index(drop=True)
        u = U & mask
        n = np.maximum(u.sum(1), 1)
        with np.errstate(invalid="ignore"):
            br = pd.Series((u & (D.aclose > D.ma250)).sum(1) / n)
        out[m] = pd.DataFrame({"지수20일수익률": x / x.shift(20) - 1, "지수60일수익률": x / x.shift(60) - 1, "지수120일선이격": x / x.rolling(120).mean() - 1,
                               "지수250일선이격": x / x.rolling(250).mean() - 1, "지수20일변동성": x.pct_change().rolling(20).std(),
                               "시장폭(250일선위비율)": br, "시장폭20일변화": br - br.shift(20), "신호비율(5일)": pd.Series((s & mask).sum(1) / n).rolling(5).mean()})
    return out


def rs_ranks(D, d):
    """같은 날 같은 시장 유니버스 안에서의 수익률 순위(0~1)."""
    c, U = pd.DataFrame(D.aclose), D.universe(**BASE)
    for n in (20, 60, 250):
        r = (c / c.shift(min(n, 249)) - 1).to_numpy()
        v = np.full(len(d), np.nan)
        for (t, kq), g in d.groupby(["t", "kq"]):
            pool = np.sort(r[t, U[t] & (D.kosdaq[t] == kq) & np.isfinite(r[t])])
            v[g.index] = np.searchsorted(pool, r[t, g.j]) / max(len(pool), 1)
        d[f"상대강도{n}일"] = v
    return d


def financials(D, d):
    """신호일 '이전'에 접수된 최신 보고서로 계산한 재무 특징. 200일 넘은 보고서는 쓰지 않는다."""
    db = connect("dart_financials.sqlite3")
    q = pd.read_sql_query("SELECT ticker, business_year y, report_code rc, receipt_no, fs_div, account_name a, MIN(CAST(amount AS REAL)) amt, "
                          "MIN(CAST(cumulative_amount AS REAL)) cum, MIN(CAST(prior_amount AS REAL)) pamt, MIN(CAST(prior_cumulative_amount AS REAL)) pcum FROM financials "
                          "WHERE account_name IN ('매출액','영업이익','당기순이익(손실)','부채총계','자본총계') GROUP BY 1,2,3,4,5,6", db)
    db.close()
    q["filed"] = pd.to_datetime(q.receipt_no.str[:8])
    w = q.pivot_table(index=["ticker", "y", "rc", "receipt_no", "filed", "fs_div"], columns="a", values=["amt", "cum", "pamt", "pcum"], aggfunc="first")
    w.columns = [f"{b}_{a}" for a, b in w.columns]
    w = w.reset_index().sort_values("fs_div").drop_duplicates(["ticker", "y", "rc", "receipt_no"])     # 연결(CFS) 우선
    ann = w[w.rc == "11011"].drop_duplicates(["ticker", "y"], keep="last").set_index(["ticker", "y"])
    w["qn"] = w.rc.map({"11013": 1, "11012": 2, "11014": 3, "11011": 4})
    prev = pd.MultiIndex.from_arrays([w.ticker, w.y - 1])
    for n, a in (("매출", "매출액"), ("영업익", "영업이익"), ("순익", "당기순이익(손실)")):
        cum, pc = (w[f"{a}_{x}"].where(w.qn == 4, w[f"{a}_{z}"].fillna(w[f"{a}_{x}"].where(w.qn == 1))) for x, z in (("amt", "cum"), ("pamt", "pcum")))
        last = ann[f"{a}_amt"].reindex(prev).to_numpy()
        w[n] = np.where(w.qn == 4, cum, last + cum - pc)
        w[n + "성장"] = np.where(pc > 0, cum / pc - 1, np.nan)
    w["부채비율"] = w["부채총계_amt"] / w["자본총계_amt"].where(w["자본총계_amt"] > 0)
    w["자본"] = w["자본총계_amt"]
    w = w.sort_values(["filed", "y", "qn"])[["ticker", "filed", "매출", "영업익", "순익", "매출성장", "영업익성장", "부채비율", "자본"]]
    x = d[["t", "j", "시가총액"]].assign(ticker=D.tickers[d.j], date=D.dates[d.t].astype("datetime64[ns]"), i=d.index).sort_values("date")
    w["filed"] = w.filed.astype("datetime64[ns]")
    z = pd.merge_asof(x, w, left_on="date", right_on="filed", by="ticker", allow_exact_matches=False, tolerance=pd.Timedelta(days=200)).set_index("i").sort_index()
    mc = z["시가총액"]
    return d.assign(**{"재무있음": z.filed.notna(), "순이익/시총": z.순익 / mc, "영업이익/시총": z.영업익 / mc, "자본/시총": z.자본 / mc, "매출/시총": z.매출 / mc,
                       "영업이익률": (z.영업익 / z.매출.where(z.매출 > 0)).clip(-5, 5), "ROE": (z.순익 / z.자본.where(z.자본 > 0)).clip(-5, 5), "매출성장": z.매출성장.clip(-1, 10),
                       "영업익성장": z.영업익성장.clip(-10, 10), "부채비율": z.부채비율.clip(0, 50)})


if __name__ == "__main__":
    init()
    D = _D
    cols = np.array_split(np.arange(D.N), 24)
    with ProcessPoolExecutor(10, initializer=init) as ex:
        a = pd.concat(ex.map(chunk, [(c, False) for c in cols if len(c)]), ignore_index=True)
        b = pd.concat(ex.map(chunk, [(c, True) for c in cols if len(c)]), ignore_index=True)
    d = pd.concat([a.assign(control=False), b.assign(control=True)], ignore_index=True)
    d = d.sort_values(["t", "j"]).reset_index(drop=True)
    d["kq"] = D.kosdaq[d.t, d.j]
    d["date"] = D.dates[d.t]
    for m, x in market_features(D).items():
        k = d.kq == (m == "KOSDAQ")
        for n in x:
            d.loc[k, n] = x[n].to_numpy()[d.t[k]]
    d = financials(D, rs_ranks(D, d))
    d["market"] = np.where(d.kq, "KOSDAQ", "KOSPI")
    d[d.control].to_parquet(CACHE / "controls.parquet", index=False)
    d = d[~d.control].reset_index(drop=True)
    d.to_parquet(CACHE / "signals.parquet", index=False)
    print(d.groupby(["market", d.date.dt.year]).size().unstack(0).T.to_string())
    dead = ~np.isfinite(D.aclose[-1, d.j])
    y = d.date.dt.year
    print("재무 있는 비율(%) 상장유지/이후 상장폐지\n", d.assign(dead=dead, y=y)[y >= 2016].pivot_table(index="y", columns="dead", values="재무있음").mul(100).round(0).T.to_string())
