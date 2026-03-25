import polars as pl


# ====================================================================
# Volatility Indicators - 波动率指标 (Polars Lazy/Expr 最佳实践版)
# ====================================================================

def TRANGE(high: pl.Expr, low: pl.Expr, close: pl.Expr) -> pl.Expr:
    """TRANGE - True Range"""

    prev_close = close.shift(1)
    
    return pl.max_horizontal(high, prev_close) - pl.min_horizontal(low, prev_close)


def ATR(
    high: pl.Expr, low: pl.Expr, close: pl.Expr, window: int = 14
) -> pl.Expr:

    return TRANGE(high, low, close).ewm_mean(span=window, adjust=False)


def NATR(
    high: pl.Expr, low: pl.Expr, close: pl.Expr, window: int = 14
) -> pl.Expr:

    return ATR(high, low, close, window) / close * 100