import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from src.core.trading_env import TradingEnv
from config import paths, ml_params, strategy

def diagnostic():
    # Load data
    df = pd.read_csv(paths.DATA_PATH)
    # Filter 2025 to see current behavior
    df['dt'] = pd.to_datetime(df['timestamp'])
    test_df = df[df['dt'] >= '2025-01-01'].copy()
    
    from src.data.features import build_features
    test_df = build_features(test_df, feature_list=strategy.FEATURES, drop_na=True)
    
    # Setup Env
    def make_env():
        return TradingEnv(test_df, use_lstm=ml_params.USE_LSTM, skip_features=True, training=False)
    
    env = DummyVecEnv([make_env])
    
    # Load Normalization
    norm_path = "models/vec_normalize_stats.pkl"
    env = VecNormalize.load(norm_path, env)
    env.training = False
    env.norm_reward = False
    
    # Load Model
    model_path = "models/trading_agent_ppo.zip"
    model = PPO.load(model_path)
    
    print(f"Model loaded. Testing on {len(test_df)} candles.")
    
    obs = env.reset()
    action_counts = {0:0, 1:0, 2:0, 3:0}
    
    for i in range(100):
        # Predict with deterministic=False to see exploration potential
        action, _states = model.predict(obs, deterministic=False)
        action_counts[int(action[0])] += 1
        obs, rewards, dones, infos = env.step(action)
        
        if i < 5:
            # Check raw probabilities if possible
            import torch
            obs_tensor = torch.as_tensor(obs).to(model.device)
            dist = model.policy.get_distribution(obs_tensor)
            probs = torch.nn.functional.softmax(dist.distribution.logits, dim=-1)
            print(f"Step {i} Probs: {probs.detach().cpu().numpy()}")
            
    print(f"Action counts (100 steps, stochastic): {action_counts}")

if __name__ == "__main__":
    diagnostic()
