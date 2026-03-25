import asyncio
import random
import rootutils
import polars as pl
from tqdm.asyncio import tqdm
from curl_cffi.requests import AsyncSession

# 设置项目根目录
rootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True)

# 东财搜索接口
SEARCH_URL = "https://search-codetable.eastmoney.com/codetable/search/web"

async def fetch_market_codes(
    session: AsyncSession, symbol: str, semaphore: asyncio.Semaphore
):
    """
    使用异步 Session 抓取股票的市场分区代码。
    """
    async with semaphore:
        params = {
            "client": "web",
            "clientType": "webSuggest",
            "clientVersion": "lastest",
            "keyword": symbol,
            "pageIndex": "1",
            "pageSize": "5",
        }
        try:
            response = await session.get(SEARCH_URL, params=params)
            response.raise_for_status()
            
            data = response.json().get("result", [])
            for entry in data:
                if entry.get("code") == symbol:
                    return entry
            
            await asyncio.sleep(random.uniform(0.1, 0.3))
            
        except Exception:
            return None
        

async def main():
    input_path = "data/股票代码汇总-陈俊同-20251118.xlsx"
    output_path = "data/market_codes.jsonl"
    
    symbols = (
        pl.read_excel(input_path, infer_schema_length=None)["股票代码"]
        .cast(pl.Utf8)
        .to_list()
    )

    semaphore = asyncio.Semaphore(8) 
    
    async with AsyncSession(impersonate="chrome120", timeout=10) as session:
        tasks = [fetch_market_codes(session, symbol, semaphore) for symbol in symbols]
        
        results = await tqdm.gather(*tasks, desc="市场代码")
        
        pl.from_dicts([r for r in results if r]).write_ndjson(output_path)

if __name__ == "__main__":
    asyncio.run(main())