import jmespath
import polars as pl
from curl_cffi.requests import Session
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

start_url: str = "https://datacenter.eastmoney.com/securities/api/data/v1/get"

config = {
    "cn": {
        "type": "RPT_F10_FINANCE_MAINFINADATA",
        "sty": "APP_F10_MAINFINADATA",
        "p": 1,
        "ps": 200,
        "sr": -1,
        "st": "REPORT_DATE",
        "source": "HSF10",
        "client": "PC",
    },
    "hk": {
        "reportName": "RPT_HKF10_FN_MAININDICATOR",
        "columns": "ALL",
        "pageNumber": 1,
        "pageSize": 200,
        "sortTypes": -1,
        "sortColumns": "STD_REPORT_DATE",
        "source": "F10",
        "client": "PC",
    },
    "us": {
        "reportName": "RPT_USF10_FN_GMAININDICATOR",
        "columns": "USF10_FN_GMAININDICATOR",
        "pageNumber": 1,
        "pageSize": 200,
        "sortTypes": -1,
        "sortColumns": "REPORT_DATE",
        "source": "SECURITIES",
        "client": "PC",
    },
}
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def fetch_finance(
    session: Session, market: int | str, symbol: str
) -> pl.DataFrame:
    sec_exchange = {1: "SH", 0: "SZ", 116: "HK", 105: "O", 106: "N", 107: "A"}.get(int(market))
    params = {
        "type": "RPT_F10_FINANCE_MAINFINADATA",
        "sty": "APP_F10_MAINFINADATA",
        "quoteColumns": "",
        "filter": f'(SECUCODE="{symbol}.{sec_exchange}")',
        "p": 1,
        "ps": 200,
        "sr": -1,
        "st": "REPORT_DATE",
        "source": "HSF10",
        "client": "PC",
    }

    response = session.get(start_url, params=params, timeout=10)
    response.raise_for_status()
    data = jmespath.search("result.data", response.json())
    if not data:
        return pl.DataFrame()

    df = pl.DataFrame(data)

    return df
