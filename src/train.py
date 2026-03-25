import polars as pl
import rootutils
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.monitor import Monitor

rootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True)
from src.meta.env.env_stocktrading import StockTradingEnv, EnvConfig  # noqa: E402


def train():
    df = pl.read_parquet("data/processed")
    train_df = df.filter(pl.col("日期").dt.year() < 2025)
    eval_df = df.filter(pl.col("日期").dt.year() == 2025)

    train_config = EnvConfig(train_df)
    eval_config = EnvConfig(eval_df)

    train_env = DummyVecEnv([lambda: Monitor(StockTradingEnv(config=train_config))])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)

    eval_env = DummyVecEnv([lambda: Monitor(StockTradingEnv(config=eval_config))])
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        training=False,
    )

    eval_env.obs_rms = train_env.obs_rms
    
    stop_train_callback = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=3,
        min_evals=5,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/best_model/",
        eval_freq=10000,
        deterministic=True,
        callback_after_eval=stop_train_callback
    )

    model = RecurrentPPO(
        "MlpLstmPolicy",
        train_env,
        n_steps=512,
        batch_size=128,
        ent_coef=0.01,
        tensorboard_log="./tensorboard_logs/",
        policy_kwargs=dict(
            lstm_hidden_size=128,
            net_arch=dict(pi=[128, 64], vf=[256, 128]),
        ),
    )

    model.learn(total_timesteps=500_000, callback=eval_callback, progress_bar=True)

    model.save("./models/ppo_lstm_final")
    train_env.save("./models/vec_normalize_final.pkl")
    print("训练完成！")


if __name__ == "__main__":
    train()
