import jmespath
import polars as pl
from curl_cffi.requests import Session
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

start_url: str = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
# 日期, 开盘, 收盘, 最高, 最低, 成交量, 成交额, 振幅, 涨跌幅, 涨跌额, 换手率
SCHEMA: list[str] = ["日期","开盘","收盘","最高","最低","成交量","成交额","振幅","涨跌幅","涨跌额","换手率"]

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def fetch_kline(
    session: Session, market: int | str, symbol: str
) -> pl.DataFrame:
    params = {
        "fields1": "f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "beg": "0",
        "end": "20500101",
        # "ut": "fa5fd1943c7b386f172d6893dbfba10b",
        "rtntype": "6",
        "secid": f"{market}.{symbol}",
        "klt": 101,
        "fqt": "1",
    }

    response = session.get(start_url, params=params, timeout=10)
    response.raise_for_status()
    data = jmespath.search("data.klines", response.json())
    if not data:
        return pl.DataFrame()

    df = pl.DataFrame({"raw": data})

    return (
        df.select(pl.col("raw").str.split_exact(",", 10).struct.rename_fields(SCHEMA))
        .unnest("raw")
        .with_columns(
            [
                pl.col("日期").str.to_date(),
                pl.col(SCHEMA).exclude("日期").replace("", None).cast(pl.Float64),
                pl.lit(symbol).alias("股票代码"),
            ]
        )
    )
