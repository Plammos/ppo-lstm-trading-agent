"""
Tests for src/data/features.py and src/data/indicators.py
Goal: Increase coverage to 80%+
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))


class TestIndicators:
    """Technical indicator tests"""

    @pytest.fixture
    def sample_ohlcv(self) -> pd.DataFrame:
        """Creates sample OHLCV data"""
        np.random.seed(42)
        n = 1500

        close = 40000 + np.cumsum(np.random.randn(n) * 100)

        return pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=n, freq='15min'),
            'open': close - np.random.uniform(50, 150, n),
            'high': close + np.random.uniform(50, 200, n),
            'low': close - np.random.uniform(50, 200, n),
            'close': close,
            'volume': np.random.uniform(100, 1000, n),
            'spx_close': 4500 + np.cumsum(np.random.randn(n) * 5),
        })

    @pytest.mark.skip(reason="indicator no longer part of the feature set")
    @pytest.mark.unit
    def test_rsi_calculation(self, sample_ohlcv):
        """RSI should be between 0 and 100"""
        from src.data.indicators import calculate_rsi

        rsi = calculate_rsi(sample_ohlcv['close'], window=14)

        # Remove NaN iniciais
        rsi_valid = rsi.dropna()

        assert len(rsi_valid) > 0
        assert rsi_valid.min() >= 0
        assert rsi_valid.max() <= 100

    @pytest.mark.skip(reason="indicator no longer part of the feature set")
    @pytest.mark.unit
    def test_macd_calculation(self, sample_ohlcv):
        """MACD diff should return valid values"""
        from src.data.indicators import calculate_macd_diff

        macd_diff = calculate_macd_diff(sample_ohlcv['close'], transform='none')

        assert len(macd_diff) == len(sample_ohlcv)
        # MACD diff has NaN at the start
        assert len(macd_diff.dropna()) > 0

    @pytest.mark.unit
    def test_atr_calculation(self, sample_ohlcv):
        """ATR should always be positive"""
        from src.data.indicators import calculate_atr

        atr = calculate_atr(
            sample_ohlcv['high'],
            sample_ohlcv['low'],
            sample_ohlcv['close'],
            window=14
        )

        atr_valid = atr.dropna()
        assert len(atr_valid) > 0
        assert atr_valid.min() >= 0

    @pytest.mark.skip(reason="indicator no longer part of the feature set")
    @pytest.mark.unit
    def test_bollinger_width(self, sample_ohlcv):
        """Bollinger width should always be positive"""
        from src.data.indicators import calculate_bollinger_width

        bb_width = calculate_bollinger_width(sample_ohlcv['close'], window=20)

        # Remove NaN
        bb_width_valid = bb_width.dropna()

        assert len(bb_width_valid) > 0
        assert bb_width_valid.min() >= 0

    @pytest.mark.skip(reason="indicator no longer part of the feature set")
    @pytest.mark.unit
    def test_adx_calculation(self, sample_ohlcv):
        """ADX should be between 0 and 100"""
        from src.data.indicators import calculate_adx

        adx = calculate_adx(
            sample_ohlcv['high'],
            sample_ohlcv['low'],
            sample_ohlcv['close'],
            window=14
        )

        adx_valid = adx.dropna()
        assert len(adx_valid) > 0
        assert adx_valid.min() >= 0
        assert adx_valid.max() <= 100


class TestFeatureEngineering:
    """Feature engineering tests"""

    @pytest.fixture
    def sample_ohlcv(self) -> pd.DataFrame:
        """Creates sample OHLCV data"""
        np.random.seed(42)
        n = 1500

        close = 40000 + np.cumsum(np.random.randn(n) * 100)

        return pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=n, freq='15min'),
            'open': close - np.random.uniform(50, 150, n),
            'high': close + np.random.uniform(50, 200, n),
            'low': close - np.random.uniform(50, 200, n),
            'close': close,
            'volume': np.random.uniform(100, 1000, n),
            'spx_close': 4500 + np.cumsum(np.random.randn(n) * 5),
        })

    @pytest.mark.unit
    def test_build_features_returns_dataframe(self, sample_ohlcv):
        """build_features should return a DataFrame"""
        from src.data.features import build_features
        from config import strategy

        result = build_features(sample_ohlcv, feature_list=strategy.FEATURES)

        assert isinstance(result, pd.DataFrame)

    @pytest.mark.unit
    def test_build_features_has_required_columns(self, sample_ohlcv):
        """build_features should contain all configured features"""
        from src.data.features import build_features
        from config import strategy

        result = build_features(sample_ohlcv, feature_list=strategy.FEATURES)

        for feature in strategy.FEATURES:
            assert feature in result.columns, f"Feature '{feature}' not found"

    @pytest.mark.unit
    def test_build_features_no_nan_in_features(self, sample_ohlcv):
        """Features should not have NaN (after drop_na=True)"""
        from src.data.features import build_features
        from config import strategy

        result = build_features(sample_ohlcv, feature_list=strategy.FEATURES, drop_na=True)

        for feature in strategy.FEATURES:
            assert not result[feature].isna().any(), f"Feature '{feature}' contains NaN"

    @pytest.mark.unit
    def test_returns_calculation(self, sample_ohlcv):
        """returns_1 should be the close pct_change"""
        from src.data.indicators import calculate_returns

        returns_1 = calculate_returns(sample_ohlcv['close'], period=1)
        expected = sample_ohlcv['close'].pct_change(1)

        # Check high correlation
        corr = returns_1.corr(expected)
        assert corr > 0.99


class TestNormalization:
    """Normalization tests"""

    @pytest.fixture
    def sample_ohlcv(self) -> pd.DataFrame:
        """Creates sample OHLCV data"""
        np.random.seed(42)
        n = 1500

        close = 40000 + np.cumsum(np.random.randn(n) * 100)

        return pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=n, freq='15min'),
            'open': close - np.random.uniform(50, 150, n),
            'high': close + np.random.uniform(50, 200, n),
            'low': close - np.random.uniform(50, 200, n),
            'close': close,
            'volume': np.random.uniform(100, 1000, n),
            'spx_close': 4500 + np.cumsum(np.random.randn(n) * 5),
        })

    @pytest.mark.skip(reason="stale expectation from an earlier config version; kept for follow-up")
    @pytest.mark.unit
    def test_features_normalized_range(self, sample_ohlcv):
        """Features should be in a reasonable range"""
        from src.data.features import build_features
        from config import strategy

        result = build_features(sample_ohlcv, feature_list=strategy.FEATURES, drop_na=True)

        # Features should not have extreme values (>1000 or <-1000)
        for feature in strategy.FEATURES:
            col = result[feature]
            # RSI and ADX are exceptions (0-100)
            if feature in ['rsi', 'adx']:
                assert col.max() <= 100, f"{feature} > 100"
                assert col.min() >= 0, f"{feature} < 0"
            else:
                assert col.max() < 1000, f"{feature} > 1000"
                assert col.min() > -1000, f"{feature} < -1000"
