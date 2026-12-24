"""DART 재무제표를 날짜 × 종목 지표로 바꾼다. 보고서는 접수일 다음 거래일부터 안 것으로 본다(자료는 2015년 사업보고서부터 있다).
DART 자료에는 정정된 보고서가 마지막 판만 남아 있다. 그래서 값마다 그 판의 접수일을 따지고, 나중에 접수된 보고서로 계산한 값은 그날부터만 쓴다."""
import numpy as np
import pandas as pd

from build_cache import connect

ACCOUNTS = {"영업이익": "op", "당기순이익(손실)": "ni", "자본총계": "eq", "자산총계": "as"}
ORDER = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}        # 1분기, 반기, 3분기, 사업보고서
KEEP = 300                                                      # 새 보고서가 없으면 이 거래일 수까지만 이전 값을 쓴다
ITEMS = ("ttm_op", "ttm_ni", "v_eq", "v_as", "dop")


def reports(until=None):
    """새로 알게 된 내용마다 한 줄: 알게 된 날, 최근 1년 영업이익·순이익, 자본, 자산, 올해 누적 영업이익의 전년 대비 증가액. rank가 클수록 우선한다."""
    f = pd.read_sql(f"select ticker, business_year y, report_code r, receipt_no, fs_div, account_name a, account_order o, amount v, cumulative_amount c, prior_amount pv, prior_cumulative_amount pc from financials where account_name in ({','.join('?' * len(ACCOUNTS))}) and currency = 'KRW'", connect("dart_financials.sqlite3"), params=list(ACCOUNTS))
    f["day"] = pd.to_datetime(f.receipt_no.str[:8])
    if until is not None: f = f[f.day <= until]
    for k in ("o", "v", "c", "pv", "pc"): f[k] = pd.to_numeric(f[k], errors="coerce")
    f["a"] = f.a.map(ACCOUNTS); f["c"] = f.c.fillna(f.v); f["pc"] = f.pc.fillna(f.pv); key = ["ticker", "fs_div", "y", "r", "day", "receipt_no"]
    w = f.sort_values(key + ["a", "o"]).drop_duplicates(key + ["a"]).pivot(index=key, columns="a", values=["v", "c", "pc"]); w.columns = [f"{a}_{b}" for a, b in w.columns]; w = w.reset_index()
    year = w[w.r == "11011"]; part = w[w.r != "11011"]; last = year[["ticker", "fs_div", "y", "day", "v_op", "v_ni"]].rename(columns=dict(day="last_day", v_op="last_op", v_ni="last_ni")); last["y"] += 1
    part = part.merge(last, on=["ticker", "fs_div", "y"], how="left"); late = part[part.last_day > part.day].assign(last_op=np.nan, last_ni=np.nan)
    part["day"] = part[["day", "last_day"]].max(axis=1)         # 작년 사업보고서가 더 늦게 접수됐으면 최근 1년 이익은 그날부터 안다. 그 전에는 빈칸(late)
    w = pd.concat([year, part, late], ignore_index=True); full = w.r == "11011"
    for k in ("op", "ni"): w["ttm_" + k] = np.where(full, w["v_" + k], w["last_" + k] + w["c_" + k] - w["pc_" + k])      # 최근 1년 = 작년 전체 + 올해 누적 - 작년 같은 기간 누적
    w["dop"] = w.c_op - w.pc_op
    w["rank"] = (w.y * 10 + w.r.map(ORDER)) * 4 + w.ttm_op.notna() * 2 + (w.fs_div == "CFS")                             # 최근 보고서, 최근 1년 이익을 아는 것, 연결재무제표 순
    return w.sort_values(["day", "rank"], kind="stable")


def features(D, until=None):
    """지표 이름 → 날짜 × 종목 값. 아직 공시가 없거나 자료가 빠진 곳은 NaN."""
    w = reports(until); at = {t: j for j, t in enumerate(D.tickers)}; w = w[w.ticker.isin(at)]
    w = w.assign(j=w.ticker.map(at), i=np.searchsorted(D.dates, w.day, side="right")); w = w[w.i < D.T]
    w = w[w["rank"] >= w.groupby("j")["rank"].cummax()].drop_duplicates(["i", "j"], keep="last")                         # 뒤늦게 정정된 옛 보고서가 최신 값을 덮지 않게 한다
    n = np.full(D.mcap.shape, np.nan); n[w.i, w.j] = np.arange(len(w)); n = pd.DataFrame(n).ffill(limit=KEEP).to_numpy(); ok = np.isfinite(n); n = n[ok].astype(int); B = {}
    for k in ITEMS: B[k] = np.full(ok.shape, np.nan); B[k][ok] = w[k].to_numpy(float)[n]                                 # 최신 보고서에 없는 항목을 옛 보고서 값으로 메우지 않는다
    m = np.asarray(D.mcap, float)
    with np.errstate(all="ignore"):
        return {"op_mcap": B["ttm_op"] / m, "ni_mcap": B["ttm_ni"] / m, "eq_mcap": B["v_eq"] / m, "op_as": B["ttm_op"] / B["v_as"], "dop_mcap": B["dop"] / m, "eq_as": B["v_eq"] / B["v_as"]}
