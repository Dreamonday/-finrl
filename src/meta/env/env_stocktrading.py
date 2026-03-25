import gymnasium as gym
import numpy as np
import polars as pl
from gymnasium import spaces
from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class EnvConfig:
    df: pl.DataFrame = None
    # 收盘：观测、持仓市值与奖励 end
    close_array: np.ndarray = None
    # 开盘：仅在 step 内对「次日」成交使用 open_array[day+1]
    open_array: np.ndarray = None
    feature_array: np.ndarray = None
    initial_amount: float = 1000000
    buy_cost_pct: float = 0.0008
    sell_cost_pct: float = 0.0013
    reward_scaling: float = 1e-4
    cash_penalty_proportion: float = 0.1
    initial_stocks: Optional[np.ndarray] = None
    
    def __post_init__(self):
        if self.df is not None:
            self.close_array = self.df.pivot(index="日期", on="股票代码", values="收盘").drop("日期").to_numpy()
            self.open_array = self.df.pivot(index="日期", on="股票代码", values="开盘").drop("日期").to_numpy()

            # 提取所有特征 (一次性 pivot 提升性能)
            feature_cols = [c for c in self.df.columns if c not in ["日期", "股票代码", "收盘"]]
            self.feature_array = self.df.pivot(index="日期", on="股票代码", values=feature_cols).drop("日期").to_numpy()

        if self.close_array is not None and self.open_array is not None and self.feature_array is not None:
            if (
                np.isnan(self.close_array).any()
                or np.isnan(self.open_array).any()
                or np.isnan(self.feature_array).any()
            ):
                self.close_array = np.nan_to_num(self.close_array)
                self.open_array = np.nan_to_num(self.open_array)
                self.feature_array = np.nan_to_num(self.feature_array)

class StockTradingEnv(gym.Env):
    def __init__(self, config: EnvConfig):
        super().__init__()
        self.cfg = config
        
        # 基础维度信息
        self.stock_dim = self.cfg.close_array.shape[1]
        self.max_step = self.cfg.close_array.shape[0] - 1

        # 【新增】数值稳定性：记录初始价格锚点，用于归一化价格
        # 避免股价 0 元导致的除以 0 错误
        self.init_prices = self.cfg.close_array[0].copy()
        self.init_prices[self.init_prices <= 0] = 1.0 
        
        # 定义空间
        state_dim = 1 + self.stock_dim * 2 + self.cfg.feature_array.shape[1]
        self.action_space = spaces.Box(low=-1, high=1, shape=(self.stock_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.day = 0
        self.cash = self.cfg.initial_amount
        self.stocks = self.cfg.initial_stocks.copy() if self.cfg.initial_stocks is not None else np.zeros(self.stock_dim, dtype=np.float32)
        
        self.asset_memory = [self.total_asset]
        self.actions_memory = []
        return self._get_state(), {}

    @property
    def total_asset(self) -> float:
        # 按当日收盘价估值（T 日收盘后决策时的净值；step 后 day 指向 T+1 则用 T+1 收盘）
        return float(self.cash + np.sum(self.stocks * self.cfg.close_array[self.day]))

    def _get_state(self):
        """
        核心改进：对所有观测值进行缩放，使其处于神经网络友好的范围 [-10, 10] 内
        """
        # 1. 现金归一化：当前现金 / 初始资金 (通常在 1.0 附近)
        scaled_cash = np.array([self.cash / self.cfg.initial_amount], dtype=np.float32)
        
        # 2. 价格归一化：当前价 / 初始价 - 1 (转化为收益率空间，通常在 [-1, 1] 附近)
        scaled_prices = (self.cfg.close_array[self.day] / self.init_prices) - 1.0

        # 3. 持仓归一化：(持仓股数 * 当前价) / 初始资金 (反映仓位价值比例)
        scaled_holdings = (self.stocks * self.cfg.close_array[self.day]) / self.cfg.initial_amount
        
        # 合并所有特征
        state = np.hstack([
            scaled_cash,
            scaled_prices,
            scaled_holdings,
            self.cfg.feature_array[self.day] # 注意：请确保你的 feature_array 也是经过归一化的
        ])
        
        state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        return state.astype(np.float32)

    def step(self, actions):
        # 1. T 日收盘净值；成交价为 T+1 开盘
        begin_asset = self.total_asset
        exec_prices = self.cfg.open_array[self.day + 1]

        # 强制动作限制在 [-1, 1]
        actions = np.clip(actions, -1, 1)
        self.actions_memory.append(actions.copy())
        # 2. 卖出阶段 (释放现金) — 次日开盘成交
        sell_mask = actions < 0
        sell_num = np.floor(self.stocks * np.abs(actions) * sell_mask)
        self.cash += np.sum(sell_num * exec_prices * (1 - self.cfg.sell_cost_pct))
        self.stocks -= sell_num

        # 3. 买入阶段 (消耗现金)
        buy_mask = actions > 0
        buy_weights = actions * buy_mask
        if (total_w := np.sum(buy_weights)) > 1:
            buy_weights /= total_w

        # 防止价格过低导致的计算异常
        safe_prices = np.where(exec_prices > 0, exec_prices * (1 + self.cfg.buy_cost_pct), 1e9)
        raw_buy_num = (self.cash * buy_weights) / safe_prices
        buy_num = np.floor(raw_buy_num / 100) * 100
        
        self.cash -= np.sum(buy_num * safe_prices)
        self.stocks += buy_num

        # 4. 进入 T+1 日收盘时刻（下一观测与奖励 end 均按收盘）
        self.day += 1
        terminated = self.day >= self.max_step

        # 5. 奖励：T 收盘 -> 次日开盘调仓 -> T+1 收盘
        end_asset = self.total_asset
        penalty = max(0.0, end_asset * self.cfg.cash_penalty_proportion - self.cash)
        
        # 核心改进：计算基础奖励并进行截断，防止梯度爆炸
        reward = (end_asset - begin_asset - penalty) * self.cfg.reward_scaling
        
        self.asset_memory.append(end_asset)
        
        return self._get_state(), float(reward), terminated, False, self._get_info(
            terminated,
            sell_shares=sell_num,
            buy_shares=buy_num,
            exec_open_prices=exec_prices,
        )

    def _get_info(
        self,
        terminated: bool = False,
        sell_shares: Optional[np.ndarray] = None,
        buy_shares: Optional[np.ndarray] = None,
        exec_open_prices: Optional[np.ndarray] = None,
    ) -> Dict:
        info = {
            "total_asset": self.total_asset,
            "cash_ratio": float(self.cash / (self.total_asset + 1e-6)),
            "day": self.day
        }
        if sell_shares is not None:
            info["sell_shares"] = np.asarray(sell_shares, dtype=np.float32)
            # 供回测 CSV 使用：VecEnv 在 done 时会立刻 reset 子环境，勿再读 env 实例上的 cash/stocks
            info["cash"] = float(self.cash)
            info["holdings_shares"] = np.asarray(self.stocks, dtype=np.float32).copy()
        if buy_shares is not None:
            info["buy_shares"] = np.asarray(buy_shares, dtype=np.float32)
        if exec_open_prices is not None:
            info["exec_open_prices"] = np.asarray(exec_open_prices, dtype=np.float32)
        if terminated:
            info["asset_memory"] = self.asset_memory
            info["actions_memory"] = np.array(self.actions_memory)
        return info
        