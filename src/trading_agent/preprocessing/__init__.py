"""Feature engineering and preprocessing module."""

from trading_agent.preprocessing.transformers import LogReturnTransformer, FractionalDifferentiator
from trading_agent.preprocessing.normalizers import RollingZScoreNormalizer
from trading_agent.preprocessing.indicators import TechnicalIndicators
from trading_agent.preprocessing.pipeline import PreprocessingPipeline

__all__ = [
    "LogReturnTransformer",
    "FractionalDifferentiator",
    "RollingZScoreNormalizer",
    "TechnicalIndicators",
    "PreprocessingPipeline",
]
