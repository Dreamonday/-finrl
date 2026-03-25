import polars as pl

def RSI(close: pl.Expr, window: int = 14) -> pl.Expr:
    """
    RSI - 相对强弱指标 (Wilder's Smoothing 高性能版本)
    适用于 Polars LazyFrame 和 GroupBy 模式
    """
    diff = close.diff()
    
    up = pl.when(diff > 0).then(diff).otherwise(0.0)
    down = pl.when(diff < 0).then(-diff).otherwise(0.0)
    
    alpha = 1 / window
    

    avg_gain = up.ewm_mean(alpha=alpha, adjust=False)
    avg_loss = down.ewm_mean(alpha=alpha, adjust=False)
    
    rs = avg_gain / avg_loss
    
    return 100.0 - (100.0 / (1.0 + rs))