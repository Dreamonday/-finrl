#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
from pprint import pprint

from curl_cffi.requests import Session


def main() -> None:
    params = {
        "srcid": "5353",
        "all": "1",
        "code": "PDD",
        "query": "PDD",
        "eprop": "min",
        "financeType": "stock",
        "group": "quotation_minute_us",
        "stock_type": "us",
        "chartType": "minute",
        "finClientType": "pc",
    }

    with Session(impersonate="chrome") as session:
        headers = {
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Origin": "https://finance.pae.baidu.com",
            "Referer": "https://finance.pae.baidu.com/stock/us-PDD",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
        }
        # 先访问页面以获取必要 cookie，再请求 vapi
        session.get(
            "https://finance.pae.baidu.com/stock/us-PDD",
            headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
            timeout=10,
        )
        resp = session.get(
            "https://finance.pae.baidu.com/vapi/v1/getquotation",
            params=params,
            headers=headers,
            timeout=10,
        )
        print("Status:", resp.status_code)
        if resp.status_code != 200:
            print("Response headers (partial):")
            pprint({k: v for k, v in resp.headers.items() if k.lower() in {"server", "content-type", "set-cookie", "retry-after"}})
            print("Body (first 500 chars):")
            print((resp.text or "")[:500])
            return

        data = resp.json()

    print("Top-level keys:", list(data.keys()) if isinstance(data, dict) else type(data))
    if isinstance(data, dict):
        print("Preview (top-level):")
        pprint({k: type(v).__name__ for k, v in data.items()})
        print("\nRaw JSON (first 2000 chars):")
        s = json.dumps(data, ensure_ascii=False)
        print(s[:2000])


if __name__ == "__main__":
    main()

