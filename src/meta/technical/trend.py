import polars as pl


def MACD(
    close: pl.Expr,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> list[pl.Expr, pl.Expr, pl.Expr]:
    """
    MACD - Moving Average Convergence/Divergence 
    返回: (DIF线, DEA信号线, MACD柱状图) 的表达式元组
    """
    dif = (close.ewm_mean(span=fast, adjust=False) - 
           close.ewm_mean(span=slow, adjust=False)).alias("DIF")
    
    dea = dif.ewm_mean(span=signal, adjust=False).alias("DEA")

    macd = (dif - dea).alias("MACD")
    
    return [dif, dea, macd]