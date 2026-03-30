import time
import random
from pathlib import Path

import polars as pl
import rootutils
from curl_cffi.requests import Session
from loguru import logger
from tqdm import tqdm

# 确保项目根目录在 sys.path 中
rootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True)
from src.meta.eastmoney.spiders.kline import fetch_kline  # noqa: E402
from src.meta.eastmoney.spiders.market_capitalization import fetch_market_capitalization  # noqa: E402

def download():
    # 1. 准备基础路径与数据源
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 预加载股票清单
    stock_dataframe = pl.read_ndjson("data/market_codes.jsonl")
    stocks_to_crawl = stock_dataframe.to_dicts()
    
    logger.info(f"🚀 任务启动 | 目标: {len(stocks_to_crawl)} 只股票")

    # 2. 初始化抓取环境
    current_session = Session(impersonate="chrome")
    work_period_start_time = time.time() # 记录本轮番茄钟的启动时间

    # 3. 进入主循环
    with tqdm(stocks_to_crawl, desc="整体进度", unit="只") as progress_bar:
        for stock in progress_bar:
            market = stock["market"]
            symbol = stock["code"]
            name = stock["shortName"]
            
            progress_bar.set_description(f"获取: {name}")

            try:
                # 执行网络请求并解析数据
                kline_df = fetch_kline(current_session, market, symbol)
                market_capitalization_df = fetch_market_capitalization(current_session, market, symbol)
                if kline_df.is_empty():
                    progress_bar.write(f"⚠️  {name}: K 线为空，跳过保存")
                    continue
                if market_capitalization_df.is_empty():
                    progress_bar.write(f"⚠️  {name}: 市值为空，跳过保存")
                    continue
                df = (
                    kline_df
                    .join_asof(
                        market_capitalization_df,
                        on="日期",
                        strategy="backward",
                    )
                    .with_columns(pl.lit(symbol).alias("股票代码"))
                )
                df.write_parquet(output_dir / f"{symbol}.parquet")
                # --- 反爬与休眠调度 ---
                time_elapsed_since_start = time.time() - work_period_start_time

                # 检查是否达到了 25 分钟的连续工作上限 (番茄钟长休息)
                if time_elapsed_since_start >= 25 * 60:
                    progress_bar.write("触发周期性休眠 (5-10 min)...")
                    
                    # 休息前彻底断开连接，防止连接超时或被服务端标记
                    current_session.close()
                    
                    # 模拟人类休息 5 到 6 分钟
                    time.sleep(random.uniform(5 * 60, 10 * 60))
                    
                    # 休息结束，换一个全新的 Session 重新出发
                    current_session = Session(impersonate="chrome")
                    work_period_start_time = time.time() # 重置番茄钟计时
                    progress_bar.write("休息结束，已重建网络连接")
                else:
                    # 正常请求之间的拟人化短休眠 (3 到 9 秒)
                    time.sleep(random.uniform(3, 9))

            except Exception as e:
                # 抓取失败时打印错误日志，但不中断程序
                progress_bar.write(f"❌ {name} 遭遇异常: {e}")
                # 异常后强制休息 10 秒，缓解压力
                time.sleep(10)

    # 4. 释放资源
    current_session.close()
    logger.info("🎉 任务执行完毕，所有连接已关闭")

if __name__ == "__main__":
    download()