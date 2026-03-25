import os
from datetime import datetime

import numpy as np
import polars as pl
import pandas as pd
import quantstats as qs
import rootutils
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import RecurrentPPO

# 初始化根目录
rootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True)
from src.meta.env.env_stocktrading import StockTradingEnv, EnvConfig

def get_eval_data(df: pl.DataFrame):
    """提取环境配置和基准日收益率"""
    # 1. 准备环境所需的数组（与 StockTradingEnv 一致：收盘估值/观测，次日开盘成交）
    piv_c = df.pivot(index="日期", on="股票代码", values="收盘")
    close_arr = piv_c.drop("日期").to_numpy()
    tickers = [c for c in piv_c.columns if c != "日期"]
    open_arr = df.pivot(index="日期", on="股票代码", values="开盘").drop("日期").to_numpy()
    feat_cols = [c for c in df.columns if c not in ["日期", "股票代码", "收盘"]]
    feat_arr = np.column_stack([
        df.pivot(index="日期", on="股票代码", values=c).drop("日期").to_numpy() 
        for c in feat_cols
    ])
    
    # 2. 正确计算市场基准 (等权指数) 的每日收益率
    # 先算每天的平均价格，再算价格的变化率
    daily_avg_price = df.group_by("日期").agg(pl.col("收盘").mean().alias("avg_price")).sort("日期")
    bench_rets = daily_avg_price["avg_price"].pct_change().fill_null(0.0).to_list()
    
    config_dict = {
        "close_array": np.nan_to_num(close_arr),
        "open_array": np.nan_to_num(open_arr),
        "feature_array": np.nan_to_num(feat_arr),
    }
    return config_dict, bench_rets, daily_avg_price["日期"].to_list(), tickers


_PER_TICKER_COL_PREFIXES = (
    "卖出股数_",
    "买入股数_",
    "成交开盘价_",
    "持仓数量_",
    "卖出到账金额_",
    "买入扣款金额_",
    "收盘估值价_",
    "持仓市值_",
)


def _drop_inactive_ticker_columns(df: pd.DataFrame, tickers: list) -> pd.DataFrame:
    """整段回测无买入、无卖出、且持仓始终近似为 0 的标的，不导出明细列。"""
    active: set[str] = set()
    for code in tickers:
        s_col = f"卖出股数_{code}"
        if s_col not in df.columns:
            continue
        if df[s_col].fillna(0).abs().sum() > 0:
            active.add(code)
            continue
        if df[f"买入股数_{code}"].fillna(0).abs().sum() > 0:
            active.add(code)
            continue
        if df[f"持仓数量_{code}"].fillna(0).abs().max() > 1e-6:
            active.add(code)
    inactive = [c for c in tickers if c not in active]
    drop_list = [f"{p}{code}" for code in inactive for p in _PER_TICKER_COL_PREFIXES]
    drop_list = [c for c in drop_list if c in df.columns]
    if drop_list:
        df = df.drop(columns=drop_list)
    n_act, n_in = len(active), len(inactive)
    print(f"📎 明细列保留有交易的标的: {n_act} 只；已省略无操作标的: {n_in} 只（不影响策略与环境，仅导出瘦身）")
    return df


def run_backtest():
    # --- 1. 加载数据 ---
    print("📂 加载 2025 年回测数据...")
    df = pl.read_parquet("data/processed").filter(pl.col("日期").dt.year() == 2025).sort(["日期", "股票代码"])
    config_dict, bench_rets, eval_dates, tickers = get_eval_data(df)

    # --- 2. 初始化环境 ---
    # 包装成 EnvConfig 对象
    eval_config = EnvConfig(**config_dict)
    env = DummyVecEnv([lambda: StockTradingEnv(config=eval_config)])
    
    # ⚠️ 关键：加载训练时的归一化参数 (obs_rms)
    stats_path = "./models/vec_normalize_final.pkl"
    if os.path.exists(stats_path):
        env = VecNormalize.load(stats_path, env)
        # 回测时关闭归一化的更新，关闭奖励归一化
        env.training = False
        env.norm_reward = False
    else:
        print("❌ 警告：未找到 vec_normalize_final.pkl，回测结果可能异常！")

    # --- 3. 加载模型 ---
    print("🤖 加载训练好的 RecurrentPPO 模型...")
    model = RecurrentPPO.load("./models/ppo_lstm_final", env=env)

    # --- 4. 运行回测循环 ---
    print("📈 开始执行交易策略...")
    obs = env.reset()
    # RecurrentPPO 需要维护 LSTM 的隐藏状态
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    
    done = False
    info = None
    step_rows = []
    step_idx = 0
    prev_asset = float(eval_config.initial_amount)
    sell_fee = float(eval_config.sell_cost_pct)
    buy_fee = float(eval_config.buy_cost_pct)
    close_mat = np.asarray(eval_config.close_array, dtype=np.float64)

    while not done:
        # 使用确定性策略进行预测
        action, lstm_states = model.predict(
            obs, 
            state=lstm_states, 
            episode_start=episode_starts, 
            deterministic=True
        )
        obs, rewards, dones, infos = env.step(action)
        inf = infos[0]
        sell_v = np.asarray(inf.get("sell_shares"), dtype=np.float64).reshape(-1)
        buy_v = np.asarray(inf.get("buy_shares"), dtype=np.float64).reshape(-1)
        px_v = np.asarray(inf.get("exec_open_prices"), dtype=np.float64).reshape(-1)
        # 账户与持仓必须以 inf 为准：DummyVecEnv 在 done 时会立刻 reset 子环境，base_env 已是初始状态
        ta = float(inf["total_asset"])
        cash = float(inf["cash"]) if "cash" in inf else float(ta * float(inf["cash_ratio"]))
        hs_raw = inf.get("holdings_shares")
        hs = (
            np.asarray(hs_raw, dtype=np.float64).reshape(-1)
            if hs_raw is not None
            else np.full(len(tickers), np.nan, dtype=np.float64)
        )
        # 与 env_stocktrading.step 一致：T 日收盘后决策，次日开盘成交；本步 reward 对应 T→T+1
        exec_date = eval_dates[step_idx + 1] if step_idx + 1 < len(eval_dates) else None
        d = int(inf["day"])
        d = min(max(d, 0), close_mat.shape[0] - 1)
        close_row = close_mat[d]
        day_pnl = ta - prev_asset
        day_ret = day_pnl / prev_asset if prev_asset > 1e-8 else 0.0
        pos_ratio = (ta - cash) / ta if ta > 1e-8 else 0.0
        row = {
            "步序": step_idx,
            "决策日": eval_dates[step_idx],
            "成交日": exec_date,
            "奖励": float(rewards[0]),
            "本步后总资产": ta,
            "现金_可用": cash,
            "持仓总市值": ta - cash,
            "持仓仓位占比": pos_ratio,
            "当日盈亏": day_pnl,
            "当日收益率": day_ret,
            "累计盈亏": ta - float(eval_config.initial_amount),
            "累计收益率": (ta / float(eval_config.initial_amount) - 1.0)
            if eval_config.initial_amount > 1e-8
            else 0.0,
            "步后日内索引": int(inf["day"]),
        }
        for ti, code in enumerate(tickers):
            opx = float(px_v[ti]) if ti < len(px_v) else float("nan")
            sv = float(sell_v[ti]) if ti < len(sell_v) else float("nan")
            bv = float(buy_v[ti]) if ti < len(buy_v) else float("nan")
            h = float(hs[ti]) if ti < len(hs) else float("nan")
            cp = float(close_row[ti]) if ti < close_row.shape[0] else float("nan")
            row[f"卖出股数_{code}"] = sv
            row[f"买入股数_{code}"] = bv
            row[f"成交开盘价_{code}"] = opx
            row[f"持仓数量_{code}"] = h
            # 与 env 一致：卖出现金流入、买入现金流出（含佣金口径）
            row[f"卖出到账金额_{code}"] = sv * opx * (1.0 - sell_fee) if np.isfinite(sv) and np.isfinite(opx) else float("nan")
            row[f"买入扣款金额_{code}"] = bv * opx * (1.0 + buy_fee) if np.isfinite(bv) and np.isfinite(opx) else float("nan")
            row[f"收盘估值价_{code}"] = cp
            row[f"持仓市值_{code}"] = h * cp if np.isfinite(h) and np.isfinite(cp) else float("nan")
        step_rows.append(row)
        prev_asset = ta
        step_idx += 1

        episode_starts = dones
        
        if dones[0]:
            info = inf  # 最后一个 step 的 info 含 asset_memory / actions_memory
            done = True

    # --- 5. 数据提取与分析 ---
    print("📊 提取回测指标...")
    asset_memory = info["asset_memory"]

    # 对齐长度（QuantStats 需要收益率序列）
    dates_pd = pd.to_datetime(eval_dates)
    strat_returns = pd.Series(asset_memory, index=dates_pd).pct_change().fillna(0)
    bench_returns = pd.Series(bench_rets, index=dates_pd)

    os.makedirs("reports", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    steps_csv = f"reports/backtest_steps_2025_{timestamp}.csv"
    df_steps = pd.DataFrame(step_rows)
    df_steps = _drop_inactive_ticker_columns(df_steps, tickers)
    df_steps.to_csv(steps_csv, index=False, encoding="utf-8-sig")
    print(f"📋 每步成交与账户状态（环境实际执行）: {steps_csv}")
    preview_cols = [
        c for c in df_steps.columns if not any(str(c).startswith(p) for p in _PER_TICKER_COL_PREFIXES)
    ]
    print("前 8 步摘要列预览:\n", df_steps[preview_cols].head(8).to_string(index=False))

    # 检查是否有交易行为（防止全 0 导致绘图崩溃）
    if strat_returns.std() == 0:
        print("⚠️ 警告：AI 策略收益率为 0（躺平）。请检查成交明细是否全为 0。")
        sell_cols = [c for c in df_steps.columns if str(c).startswith("卖出股数_")]
        buy_cols = [c for c in df_steps.columns if str(c).startswith("买入股数_")]
        if sell_cols and buy_cols:
            vol = df_steps[sell_cols].to_numpy().sum() + df_steps[buy_cols].to_numpy().sum()
            print(f"回测期卖出+买入股数合计: {vol}")
        return

    # --- 6. 生成 QuantStats 报告 ---
    print("🍺 正在生成专业回测研报...")
    output_file = f"reports/backtest_report_2025_{timestamp}.html"
    
    qs.reports.html(
        returns=strat_returns,
        benchmark=bench_returns,
        output=output_file,
        title="AI 量化策略回测报告 - 2025年度"
    )
    print(f"✅ 回测完成！报告已保存至: {output_file}")

if __name__ == "__main__":
    run_backtest()