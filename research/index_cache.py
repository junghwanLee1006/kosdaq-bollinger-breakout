"""지수와 지수선물 일봉을 market_data.sqlite3에서 읽기 전용으로 꺼내 cache/에 저장한다."""
import _root
import pandas as pd

from build_cache import CACHE, connect

db = connect("market_data.sqlite3")
q = pd.read_sql_query("SELECT trade_date, source, symbol, name, contract_code, contract_name, session, session_name, open, high, low, close, spot, settlement, volume, trading_value_krw, open_interest "
                      "FROM market_prices WHERE (source IN ('kospi','kosdaq') AND symbol IN ('KOSPI','KOSPI200','KOSDAQ','KOSDAQ150')) OR (source='futures' AND (symbol LIKE '%200%' OR symbol LIKE '%150%')) "
                      "OR (source='volatility' AND (symbol LIKE '%변동성%' OR symbol LIKE 'VKOSPI%'))", db, parse_dates=["trade_date"])
db.close()
q[q.source != "futures"].to_parquet(CACHE / "index_ohlc.parquet"); q[q.source == "futures"].to_parquet(CACHE / "futures.parquet")
for (s, y), g in q.groupby(["source", "symbol"]):
    print(s, y, len(g), g.trade_date.min().date(), g.trade_date.max().date(), "시가있음", int((g.open > 0).sum()), "세션", g.session_name.unique()[:4].tolist())
