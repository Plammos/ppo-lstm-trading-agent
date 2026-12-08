"""
Custom LSTM Policy for Trading RL
Lets the agent see candle history (temporal patterns)
"""

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class LSTMFeaturesExtractor(BaseFeaturesExtractor):
    """
    Feature extractor with LSTM to capture temporal patterns

    Processes sequences of market features with an LSTM,
    then combines them with position features (which do not need an LSTM)
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        lstm_hidden_size: int = 128,
        num_lstm_layers: int = 2,
        features_dim: int = 256,
        sequence_length: int = 24,
        n_market_features: int = 16,
    ):
        # Features_dim is the final output size
        super().__init__(observation_space, features_dim)

        # Extract dimensions from the observation space
        # We expect: (sequence_length * n_market_features + n_position_features,)
        # Example: (50 * 9 + 3,) = (453,)  <- UPDATED with ADX (Iteration 3)

        # P0 FIX: do not hardcode lookback/features (avoids silent mismatch when config changes)
        self.sequence_length = int(sequence_length)
        self.n_market_features = int(n_market_features)
        self.n_position_features = 3  # has_position, position_profit, position_type

        # obs_dim consistency validation
        obs_dim = int(observation_space.shape[0])
        expected = self.sequence_length * self.n_market_features + self.n_position_features
        if obs_dim != expected:
            raise ValueError(
                f"Obs dim mismatch: obs_dim={obs_dim}, expected={expected} "
                f"(sequence_length={self.sequence_length}, n_market_features={self.n_market_features}, pos={self.n_position_features})."
            )

        # LSTM to process the sequence of market features
        # ITERATION 7: Dropout adjusted to 0.3 (User Request - moderate regularization)
        self.lstm = nn.LSTM(
            input_size=self.n_market_features,
            hidden_size=lstm_hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            dropout=0.3 if num_lstm_layers > 1 else 0,  # Dropout between LSTM layers
        )

        # Fully connected layers after the LSTM
        # Combines the LSTM output with position features
        combined_size = lstm_hidden_size + self.n_position_features

        # ITERATION 7: Additional dropout after the LSTM
        self.dropout_lstm = nn.Dropout(0.3)  # Dropout after the LSTM output

        self.fc = nn.Sequential(
            nn.Linear(combined_size, features_dim),
            nn.ReLU(),
            nn.Dropout(0.3),  # ITERATION 7: Adjusted to 0.3
            nn.Linear(features_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            observations: Tensor of shape (batch_size, obs_dim)
                where obs_dim = sequence_length * n_market_features + n_position_features

        Returns:
            features: Tensor of shape (batch_size, features_dim)
        """
        batch_size = observations.shape[0]

        # Separate market features (sequential) from position features (instantaneous)
        market_flat_size = self.sequence_length * self.n_market_features

        market_features_flat = observations[:, :market_flat_size]
        position_features = observations[:, market_flat_size:]

        # Reshape market features to LSTM format: (batch, sequence, features)
        market_features = market_features_flat.reshape(
            batch_size, self.sequence_length, self.n_market_features
        )

        # LSTM forward
        # output shape: (batch, sequence, hidden_size)
        # hidden shape: (num_layers, batch, hidden_size)
        lstm_out, (hidden, cell) = self.lstm(market_features)

        # Take the output of the last timestep
        # Shape: (batch, hidden_size)
        last_lstm_output = lstm_out[:, -1, :]

        # ITERATION 7: Apply dropout after the LSTM
        last_lstm_output = self.dropout_lstm(last_lstm_output)

        # Combine LSTM output with position features
        combined = torch.cat([last_lstm_output, position_features], dim=1)

        # Pass through the fully connected layers
        features = self.fc(combined)

        return features


# ===========================================================================
# POLICY KWARGS for use with PPO
# ===========================================================================


def get_lstm_policy_kwargs(
    lstm_hidden_size: int = 128,
    num_lstm_layers: int = 2,
    features_dim: int = 256,
    net_arch: list = None,
    sequence_length: int = 24,
    n_market_features: int = 16,
):
    """
    Returns policy_kwargs for use with PPO

    Args:
        lstm_hidden_size: Size of the LSTM hidden state
        num_lstm_layers: Number of LSTM layers
        features_dim: Output dimension of the feature extractor
        net_arch: Architecture of the layers after the feature extractor
                  None = uses default [256, 128]

    Returns:
        dict with policy_kwargs for PPO

    Usage example:
        from src.models.lstm_policy import get_lstm_policy_kwargs

        policy_kwargs = get_lstm_policy_kwargs(
            lstm_hidden_size=128,
            num_lstm_layers=2,
            features_dim=256
        )

        model = PPO(
            'MlpPolicy',
            env,
            policy_kwargs=policy_kwargs,
            ...
        )
    """
    if net_arch is None:
        net_arch = [256, 128]  # Layers after the LSTM

    return {
        "features_extractor_class": LSTMFeaturesExtractor,
        "features_extractor_kwargs": {
            "lstm_hidden_size": lstm_hidden_size,
            "num_lstm_layers": num_lstm_layers,
            "features_dim": features_dim,
            "sequence_length": sequence_length,
            "n_market_features": n_market_features,
        },
        "net_arch": net_arch,
    }


# ===========================================================================
# TESTS
# ===========================================================================

if __name__ == "__main__":
    """LSTM policy test"""
    print("=" * 80)
    print("LSTM POLICY TEST")
    print("=" * 80)

    # Simulate observation space
    # 24 candles * 16 features + 3 position features = 387
    obs_dim = 24 * 16 + 3
    obs_space = spaces.Box(low=-10, high=10, shape=(obs_dim,), dtype=np.float32)

    print(f"\nObservation space: {obs_space.shape}")
    print(f"  Market features: 24 candles x 16 features = 384")
    print(f"  Position features: 3")
    print(f"  Total: {obs_dim}")

    # Create feature extractor
    print("\nCreating LSTM feature extractor...")
    extractor = LSTMFeaturesExtractor(
        observation_space=obs_space, lstm_hidden_size=128, num_lstm_layers=2, features_dim=256
    )

    print(f"  LSTM hidden size: 128")
    print(f"  LSTM layers: 2")
    print(f"  Output features: 256")

    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 32
    fake_obs = torch.randn(batch_size, obs_dim)

    with torch.no_grad():
        output = extractor(fake_obs)

    print(f"  Input shape: {fake_obs.shape}")
    print(f"  Output shape: {output.shape}")

    if output.shape == (batch_size, 256):
        print("\n[OK] LSTM policy works correctly!")
    else:
        print(f"\n[ERROR] Incorrect output shape: expected (32, 256), got {output.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in extractor.parameters())
    trainable_params = sum(p.numel() for p in extractor.parameters() if p.requires_grad)

    print(f"\nParameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")

    print("\n" + "=" * 80)
    print("Test complete!")
    print("=" * 80)
