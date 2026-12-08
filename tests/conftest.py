"""
Shared Pytest Fixtures

This file is automatically loaded by pytest and provides
fixtures for all tests.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add the root directory to the path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Returns the project root directory"""
    return ROOT_DIR


@pytest.fixture(scope="session")
def sample_data() -> pd.DataFrame:
    """
    Loads sample data for tests.
    Uses only 500 candles for fast tests.
    """
    data_path = ROOT_DIR / "data" / "processed" / "btc_simple_features.csv"
    
    if data_path.exists():
        df = pd.read_csv(data_path)
        return df.iloc[:500].copy()
    
    # Fallback: generate synthetic data
    np.random.seed(42)
    n = 500
    
    df = pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=n, freq='15min'),
        'open': 40000 + np.cumsum(np.random.randn(n) * 50),
        'high': 40000 + np.cumsum(np.random.randn(n) * 50) + 100,
        'low': 40000 + np.cumsum(np.random.randn(n) * 50) - 100,
        'close': 40000 + np.cumsum(np.random.randn(n) * 50),
        'volume': np.random.uniform(100, 1000, n),
    })
    
    df['spx_close'] = 4500 + np.cumsum(np.random.randn(n) * 5)  # synthetic SPX proxy
    return df


@pytest.fixture(scope="function")
def trading_env(sample_data):
    """Creates a TradingEnv instance for tests"""
    from src.core.trading_env import TradingEnv
    from config.ml_params import LOOKBACK_WINDOW
    
    env = TradingEnv(
        df=sample_data,
        lookback_window=LOOKBACK_WINDOW,
        initial_capital=10000,
    )
    return env


@pytest.fixture(scope="session")
def config():
    """Loads the project configuration"""
    from config import strategy, ml_params, trading
    
    return {
        'strategy': strategy,
        'ml_params': ml_params,
        'trading': trading,
    }


@pytest.fixture
def mock_position():
    """Fixture with position data for reward tests"""
    return {
        'has_position': True,
        'position_type': 1,  # LONG
        'entry_price': 40000.0,
        'current_price': 40400.0,  # +1%
        'steps_in_position': 10,
    }


# Markers for test categorization
def pytest_configure(config):
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: integration tests")
    config.addinivalue_line("markers", "unit: unit tests")
