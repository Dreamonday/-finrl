import jmespath
import random
import time

import polars as pl
from curl_cffi.requests import Session
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

start_url: str = "https://gushitong.baidu.com/opendata"


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def fetch_market_capitalization(session: Session, market: str | int, symbol: str) -> pl.DataFrame:
    market = {116: "hk", 0: "ab", 1: "ab"}.get(int(market), "us")
    params = {
        "openapi": "1",
        "dspName": "iphone",
        "tn": "tangram",
        "client": "app",
        "query": "总市值",
        "code": symbol,
        "word": "",
        "resource_id": "51171",
        "market": market,
        "tag": "总市值",
        "chart_select": "全部",
        "skip_industry": "1",
        "finClientType": "pc",
    }

    valuation: pl.DataFrame | None = None
    for chart_select in ["近一年", "近三年", "近五年","近十年","全部"]:
        params["chart_select"] = chart_select
        time.sleep(random.uniform(1, 3))
        response = session.get(start_url, params=params, timeout=10)
        response.raise_for_status()
        
        data = jmespath.search(
            "Result[0].DisplayData.resultData.tplData.result.chartInfo[0].body", response.json()
        )

        if not data:
            continue
        
        df = pl.DataFrame(data, schema=["日期", "总市值"], orient="row").with_columns(
            pl.col("日期").str.to_date(),
            (pl.col("总市值").replace("", None).cast(pl.Float64) * 100_000_000),
        )
        valuation = df if valuation is None else pl.concat([valuation, df], how="vertical").unique(subset=["日期"], keep="first")
    if valuation is None:
        return pl.DataFrame()

    return valuation.sort("日期")
