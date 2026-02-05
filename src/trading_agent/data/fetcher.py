"""
Data fetching module using CCXT for cryptocurrency exchanges.

Provides unified interface for fetching OHLCV data from multiple exchanges
with caching and rate limiting support.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import ccxt
import pandas as pd

from trading_agent.utils.logging import get_logger

if TYPE_CHECKING:
    from trading_agent.utils.config import DataConfig


logger = get_logger(__name__)


class DataFetcher(ABC):
    """Abstract base class for data fetchers."""

    @abstractmethod
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: str | datetime,
        end_date: str | datetime | None = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a symbol.

        Args:
            symbol: Trading pair symbol (e.g., "BTC/USDT").
            timeframe: Candle timeframe (e.g., "1h", "4h", "1d").
            start_date: Start date for data.
            end_date: End date for data (default: now).

        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume.
        """
        pass

    @abstractmethod
    def get_available_symbols(self) -> list[str]:
        """Get list of available trading symbols."""
        pass


class CCXTFetcher(DataFetcher):
    """
    CCXT-based data fetcher supporting multiple cryptocurrency exchanges.

    Supports Binance, Kraken, Coinbase, and other CCXT-compatible exchanges.
    """

    # Timeframe to milliseconds mapping
    TIMEFRAME_MS = {
        "1m": 60 * 1000,
        "5m": 5 * 60 * 1000,
        "15m": 15 * 60 * 1000,
        "30m": 30 * 60 * 1000,
        "1h": 60 * 60 * 1000,
        "4h": 4 * 60 * 60 * 1000,
        "1d": 24 * 60 * 60 * 1000,
        "1w": 7 * 24 * 60 * 60 * 1000,
    }

    def __init__(
        self,
        exchange: str = "binance",
        api_key: str | None = None,
        secret: str | None = None,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        rate_limit: bool = True,
    ) -> None:
        """
        Initialize the CCXT fetcher.

        Args:
            exchange: Exchange name (binance, kraken, coinbase, etc.).
            api_key: Optional API key for authenticated requests.
            secret: Optional API secret.
            cache_dir: Directory for caching data.
            use_cache: Whether to use cached data.
            rate_limit: Whether to respect rate limits.
        """
        self.exchange_name = exchange.lower()
        self.cache_dir = Path(cache_dir) if cache_dir else Path("data/raw")
        self.use_cache = use_cache

        # Initialize exchange
        exchange_class = getattr(ccxt, self.exchange_name)
        self.exchange: ccxt.Exchange = exchange_class(
            {
                "apiKey": api_key,
                "secret": secret,
                "enableRateLimit": rate_limit,
                "options": {"defaultType": "spot"},
            }
        )

        # Load markets
        self.exchange.load_markets()
        logger.info(f"Initialized {self.exchange_name} with {len(self.exchange.symbols)} symbols")

    @classmethod
    def from_config(cls, config: DataConfig) -> "CCXTFetcher":
        """
        Create fetcher from configuration.

        Args:
            config: DataConfig instance.

        Returns:
            Configured CCXTFetcher instance.
        """
        import os

        exchange = config.exchange.lower()
        api_key = os.getenv(f"{exchange.upper()}_API_KEY")
        secret = os.getenv(f"{exchange.upper()}_SECRET")

        return cls(
            exchange=exchange,
            api_key=api_key,
            secret=secret,
            cache_dir=config.cache_dir,
            use_cache=config.use_cache,
        )

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: str | datetime,
        end_date: str | datetime | None = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a symbol.

        Args:
            symbol: Trading pair symbol (e.g., "BTC/USDT").
            timeframe: Candle timeframe (e.g., "1h", "4h", "1d").
            start_date: Start date for data.
            end_date: End date for data (default: now).

        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume.
        """
        # Parse dates
        if isinstance(start_date, str):
            start_date = datetime.fromisoformat(start_date)
        if isinstance(end_date, str):
            end_date = datetime.fromisoformat(end_date)
        if end_date is None:
            end_date = datetime.now()

        # Check cache first
        if self.use_cache:
            cached = self._load_from_cache(symbol, timeframe, start_date, end_date)
            if cached is not None:
                logger.info(f"Loaded {len(cached)} candles from cache for {symbol}")
                return cached

        # Fetch from exchange
        logger.info(f"Fetching {symbol} {timeframe} data from {start_date} to {end_date}")
        df = self._fetch_all_ohlcv(symbol, timeframe, start_date, end_date)

        # Cache the result
        if self.use_cache and not df.empty:
            self._save_to_cache(df, symbol, timeframe)

        return df

    def _fetch_all_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """
        Fetch all OHLCV data, handling pagination.

        Args:
            symbol: Trading pair symbol.
            timeframe: Candle timeframe.
            start_date: Start datetime.
            end_date: End datetime.

        Returns:
            Complete DataFrame with all candles.
        """
        all_candles = []
        since = int(start_date.timestamp() * 1000)
        until = int(end_date.timestamp() * 1000)

        # Get timeframe in milliseconds
        tf_ms = self.TIMEFRAME_MS.get(timeframe, 60 * 60 * 1000)

        while since < until:
            try:
                candles = self.exchange.fetch_ohlcv(
                    symbol,
                    timeframe,
                    since=since,
                    limit=1000,  # Most exchanges support up to 1000
                )

                if not candles:
                    break

                all_candles.extend(candles)

                # Move to next batch
                last_timestamp = candles[-1][0]
                since = last_timestamp + tf_ms

                # Progress logging
                progress = (last_timestamp - int(start_date.timestamp() * 1000)) / (until - int(start_date.timestamp() * 1000))
                logger.debug(f"Fetching progress: {progress:.1%}")

                # Rate limiting (in addition to CCXT's built-in)
                time.sleep(0.1)

            except ccxt.RateLimitExceeded:
                logger.warning("Rate limit exceeded, waiting...")
                time.sleep(60)
            except ccxt.NetworkError as e:
                logger.error(f"Network error: {e}, retrying...")
                time.sleep(5)

        # Convert to DataFrame
        if not all_candles:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        df = pd.DataFrame(
            all_candles,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )

        # Convert timestamp to datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

        # Remove duplicates and sort
        df = df.drop_duplicates(subset=["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Filter to requested range
        df = df[
            (df["timestamp"] >= pd.Timestamp(start_date))
            & (df["timestamp"] <= pd.Timestamp(end_date))
        ]

        logger.info(f"Fetched {len(df)} candles for {symbol}")
        return df

    def get_available_symbols(self) -> list[str]:
        """Get list of available trading symbols."""
        return list(self.exchange.symbols)

    def get_ticker(self, symbol: str) -> dict:
        """
        Get current ticker for a symbol.

        Args:
            symbol: Trading pair symbol.

        Returns:
            Ticker data dictionary.
        """
        return self.exchange.fetch_ticker(symbol)

    def _get_cache_path(self, symbol: str, timeframe: str) -> Path:
        """Get cache file path for a symbol/timeframe."""
        safe_symbol = symbol.replace("/", "_")
        return self.cache_dir / f"{self.exchange_name}_{safe_symbol}_{timeframe}.parquet"

    def _load_from_cache(
        self,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame | None:
        """
        Load data from cache if available.

        Returns None if cache doesn't cover the requested range.
        """
        cache_path = self._get_cache_path(symbol, timeframe)

        if not cache_path.exists():
            return None

        try:
            df = pd.read_parquet(cache_path)
            df["timestamp"] = pd.to_datetime(df["timestamp"])

            # Check if cache covers the requested range
            if df["timestamp"].min() <= pd.Timestamp(start_date) and df["timestamp"].max() >= pd.Timestamp(end_date):
                # Filter to requested range
                mask = (df["timestamp"] >= pd.Timestamp(start_date)) & (
                    df["timestamp"] <= pd.Timestamp(end_date)
                )
                return df[mask].reset_index(drop=True)

        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")

        return None

    def _save_to_cache(self, df: pd.DataFrame, symbol: str, timeframe: str) -> None:
        """Save data to cache, merging with existing data."""
        cache_path = self._get_cache_path(symbol, timeframe)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Merge with existing cache
        if cache_path.exists():
            try:
                existing = pd.read_parquet(cache_path)
                existing["timestamp"] = pd.to_datetime(existing["timestamp"])
                df = pd.concat([existing, df]).drop_duplicates(subset=["timestamp"])
                df = df.sort_values("timestamp").reset_index(drop=True)
            except Exception as e:
                logger.warning(f"Failed to merge with existing cache: {e}")

        df.to_parquet(cache_path, index=False)
        logger.debug(f"Saved {len(df)} candles to cache: {cache_path}")


def fetch_data(
    symbol: str = "BTC/USDT",
    exchange: str = "binance",
    timeframe: str = "1h",
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    cache_dir: str = "data/raw",
) -> pd.DataFrame:
    """
    Convenience function to fetch OHLCV data.

    Args:
        symbol: Trading pair symbol.
        exchange: Exchange name.
        timeframe: Candle timeframe.
        start_date: Start date.
        end_date: End date (default: now).
        cache_dir: Cache directory.

    Returns:
        DataFrame with OHLCV data.
    """
    fetcher = CCXTFetcher(exchange=exchange, cache_dir=cache_dir)
    return fetcher.fetch_ohlcv(symbol, timeframe, start_date, end_date)
