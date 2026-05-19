# Trading strategy implementations package
from strategies.base import BaseStrategy, StrategySignal, Direction
from strategies.ema_crossover import EMACrossoverStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.macd_confirmation import MACDConfirmationStrategy
from strategies.breakout_momentum import BreakoutMomentumStrategy
from strategies.trend_following import TrendFollowingStrategy
from strategies.confluence import ConfluenceStrategy

ALL_STRATEGIES = [
    EMACrossoverStrategy(),
    RSIMeanReversionStrategy(),
    MACDConfirmationStrategy(),
    BreakoutMomentumStrategy(),
    TrendFollowingStrategy(),
    ConfluenceStrategy(),
]
