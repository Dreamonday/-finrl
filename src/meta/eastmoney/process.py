import os

import polars as pl
import polars.selectors as cs
import rootutils

rootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True)
from src.meta.technical.momentum import RSI
from src.meta.technical.trend import MACD
from src.meta.technical.volatility import NATR

def process():
    os.makedirs("data/processed", exist_ok=True)
    raw = pl.scan_parquet("data/raw/*.parquet")
    
    grid = raw.select("日期").unique().join(raw.select("股票代码").unique(), how="cross")
    
    (
        grid.join(raw, on=["日期", "股票代码"], how="left")
        .sort("股票代码", "日期")
        .with_columns([
            pl.col("收盘").forward_fill().over("股票代码"),
            pl.col("成交量").fill_null(0).over("股票代码"),
            pl.col("收盘").pct_change().over("股票代码").fill_null(0).alias("returns")
        ])
        .with_columns([
            pl.col("最高").fill_null(pl.col("收盘")),
            pl.col("最低").fill_null(pl.col("收盘")),
        ])
        .with_columns([
            *[expr.over("股票代码") for expr in MACD(pl.col("收盘"))],
            NATR(pl.col("最高"), pl.col("最低"), pl.col("收盘"), window=14).over("股票代码").alias("NATR"),
            RSI(pl.col("收盘"), window=14).over("股票代码").alias("RSI")
        ])
        .filter(pl.col("日期").dt.year() >= 2015)
        .with_columns(cs.numeric().fill_null(0).cast(pl.Float32))
        .sink_parquet("data/processed/data.parquet", compression="zstd")
    )


if __name__ == "__main__":
    process()
    # 测试
    latest_record = (
        pl.scan_parquet("data/processed/data.parquet")
        .tail(1)
        .collect()
    )
    
    print("\n✅ 数据处理完成！最新一条记录如下：")
    print(latest_record)
