"""지수 단기매매 규칙. 코스피200은 선물(실제 체결 가능한 시가·종가), 코스닥150은 지수 종가로 계산한다. 비용은 편도 cost(ETF 가정)."""
import _root
import sys

import numpy as np
import pandas as pd

from build_cache import CACHE


def front(sym):
    f = pd.read_parquet(CACHE / "futures.parquet"); f = f[(f.symbol == sym) & (f.session_name == "정규") & ~f.contract_name.str.contains("SP")]
    o, h, l, c, v = (f.pivot_table(index="trade_date", columns="contract_code", values=n, aggfunc="first") for n in ("open", "high", "low", "close", "volume"))
    pc = c.shift(); ok = pc.notna() & o.notna() & c.notna(); k = v.where(ok).fillna(-1).to_numpy().argmax(1); g = lambda x: x.to_numpy()[np.arange(len(x)), k]
    return pd.DataFrame(dict(pc=g(pc), o=g(o), h=g(h), l=g(l), c=g(c)), index=c.index)


def rules(x, vk):
    """x: 신호용 지수 OHLC. 그날 종가까지로 정한 포지션(1 매수, 0 현금)."""
    c, h, l = x.close, x.high, x.low; d = c.pct_change(); ibs = (c - l) / (h - l); R = {}
    for n in (3, 5, 10, 20, 40, 60): R["이동평균 위", n] = c > c.rolling(n).mean(); R["이동평균 아래", n] = c < c.rolling(n).mean()
    for n in (1, 3, 5, 10, 20): R["n일 상승", n] = c > c.shift(n); R["n일 하락", n] = c < c.shift(n)
    for k in (2, 3, 4):
        s = (d < 0).rolling(k).sum() == k
        for m in (1, 3, 5): R[f"{k}일 연속하락 매수", m] = s.rolling(m, min_periods=1).max() > 0
    for a in (.1, .2, .3):
        for m in (1, 2, 3): R[f"저가마감(IBS<{a})", m] = (ibs < a).rolling(m, min_periods=1).max() > 0
        R[f"저가마감+120일선위(IBS<{a})", 1] = (ibs < a) & (c > c.rolling(120).mean())
    up, dn = d.clip(lower=0).rolling(2).mean(), (-d.clip(upper=0)).rolling(2).mean(); rsi = 100 * up / (up + dn)
    for a in (10, 20, 30):
        p, q = [], 0
        for r_, c_, m_ in zip(rsi, c, c.rolling(5).mean()): q = 1 if r_ < a else 0 if c_ > m_ else q; p.append(q)
        R["RSI2 과매도→5일선 회복", a] = pd.Series(p, c.index) > 0
    for z in (-.03, -.05):
        for m in (5, 10): R[f"3일 {z:.0%} 급락 매수", m] = (c.pct_change(3) < z).rolling(m, min_periods=1).max() > 0
    if vk is not None:
        for n in (5, 20): R["변동성지수 하락", n] = vk < vk.rolling(n).mean(); R["변동성지수 상승", n] = vk > vk.rolling(n).mean()
    dom = pd.Series(np.arange(len(c)), c.index); mo = c.index.to_period("M"); first = dom - dom.groupby(mo).transform("min"); left = dom.groupby(mo).transform("max") - dom
    for a, b in ((1, 3), (3, 3), (4, 2)): R[f"월말{a}일~월초{b}일", 0] = (left <= a) & (left > 0) | (left == 0) | (first < b - 1)
    return R


def perf(r):
    e = np.cumprod(1 + r); return ((e[-1]) ** (245 / len(r)) - 1) * 100, (e / np.maximum.accumulate(np.r_[1, e])[1:] - 1).min() * 100, r.mean() / (r.std() + 1e-12) * 245 ** .5


def main(cost):
    q = pd.read_parquet(CACHE / "index_ohlc.parquet"); I = {s: g.set_index("trade_date")[["open", "high", "low", "close"]].astype(float) for s, g in q.groupby("symbol")}; out = []
    fk = front("KOSPI200F")
    for nm, sig in (("코스피200", I["KOSPI200"]), ("코스닥150", I["KOSDAQ150"])):
        idx = sig.index.intersection(fk.index); sig = sig.loc[idx]
        if nm == "코스닥150": sig = sig.assign(high=I["KOSDAQ"].high.reindex(idx), low=I["KOSDAQ"].low.reindex(idx)); hl = I["KOSDAQ"].loc[idx]
        rc = (fk.c / fk.pc - 1).reindex(idx) if nm == "코스피200" else sig.close.pct_change(); rc = rc.fillna(0).to_numpy(); yr = idx.year
        A, B = (yr >= 2011) & (yr <= 2018), yr >= 2019
        def add(name, p, r, pos): out.append(dict(시장=nm, 규칙=name, 변수=p, **{f"{w}_{k}": v for w, m in (("전", A), ("후", B)) for k, v in zip(("CAGR", "MDD", "Sharpe"), perf(r[m]))}, 투자비중=pos.mean() * 100, 보유일=pos.sum() / max(1, (np.diff(np.r_[0, pos]) > 0).sum()), 연매매=(np.diff(np.r_[0, pos]) > 0).sum() / len(pos) * 245))
        add("보유(기준)", 0, rc, np.ones(len(rc)))
        src = sig if nm == "코스피200" else sig.assign(high=hl.high * sig.close / hl.close, low=hl.low * sig.close / hl.close)
        for (n, p), s in rules(src, I["VKOSPI"].close.reindex(idx)).items():
            w = s.fillna(False).to_numpy(float); add(n, p, np.r_[0, w[:-1]] * rc - cost * np.abs(np.diff(np.r_[0, w])), w)
        if nm == "코스피200":
            ro, ri = (fk.o / fk.pc - 1).reindex(idx).fillna(0).to_numpy(), (fk.c / fk.o - 1).reindex(idx).fillna(0).to_numpy(); one = np.ones(len(rc))
            add("종가매수 시가매도", 0, ro - 2 * cost, one); add("시가매수 종가매도", 0, ri - 2 * cost, one)
            rg = ((fk.h - fk.l) / fk.c).shift().reindex(idx).to_numpy()
            for k in (.3, .5, .7, 1.):
                lv = 1 + k * rg; hit = np.nan_to_num((fk.h / fk.o).reindex(idx).to_numpy()) > lv; r = np.where(hit, (fk.c / fk.o).reindex(idx).to_numpy() / lv - 1 - 2 * cost, 0.); add("변동성 돌파 당일청산", k, np.nan_to_num(r), hit.astype(float))
                on = np.r_[ro[1:], 0]; r = np.where(hit, (1 + np.nan_to_num(r)) * (1 + on) - 1, 0.); add("변동성 돌파 다음날시가", k, np.nan_to_num(r), hit.astype(float))
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_rows", 300)
    r = main(.0005); r.round(3).to_csv("results_index_short.csv", index=False, encoding="utf-8-sig"); r2 = main(.001)
    r["후_CAGR(비용2배)"] = r2.후_CAGR
    for m, g in r.groupby("시장", sort=False):
        print("\n", m, "규칙 수", len(g) - 1); print(g.iloc[:1].round(1).to_string(index=False)); b = g.iloc[1:]; i = b.groupby("규칙").전_Sharpe.idxmax(); print(b.loc[i].sort_values("전_Sharpe", ascending=False).round(2).to_string(index=False))
        h = g.iloc[0]; print("전·후 모두 보유보다 CAGR 높은 규칙", int(((b.전_CAGR > h.전_CAGR) & (b.후_CAGR > h.후_CAGR)).sum()), "| 후반만", int((b.후_CAGR > h.후_CAGR).sum()), "| 전후 샤프 순위상관", round(b[["전_Sharpe", "후_Sharpe"]].corr("spearman").iloc[0, 1], 2)); print(b[b.후_CAGR > h.후_CAGR].round(2).to_string(index=False))
