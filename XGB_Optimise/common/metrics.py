"""
Competition metric — replicated exactly from src/metrics.py so the experiment
hub does not depend on unstable external paths.

Final Score = F0.5 * (pnl_average - C)^2 * sign(pnl_average - C) * 10000
  C = 0.0004
  F0.5 computed on labels [0, 2], beta=0.5, macro average, zero_division=0.
  pnl_average = cumulative_return / number_of_up_or_down_trades.
"""
import numpy as np
from sklearn.metrics import fbeta_score, precision_score, recall_score

C_BASELINE = 0.0004


def calculate_returns(y_pred, current_midprice, future_midprice):
    """
    PnL average over the trades the model actually took.

    y_pred: 0=down, 1=flat (no trade), 2=up
    Profit:
        up   (2): +(future - current)
        down (0): -(future - current)
        flat (1): 0
    pnl_average = sum(profit) / (n_up + n_down).  Returns 0.0 if no trades.
    """
    y_pred = np.asarray(y_pred)
    x = np.asarray(future_midprice) - np.asarray(current_midprice)

    profits = np.zeros_like(x, dtype=np.float64)
    mask_up = (y_pred == 2)
    mask_down = (y_pred == 0)
    profits[mask_up] = x[mask_up]
    profits[mask_down] = -x[mask_down]

    total_trades = int(mask_up.sum() + mask_down.sum())
    if total_trades == 0:
        return 0.0
    return float(np.sum(profits) / total_trades)


def calculate_competition_metric(y_true, y_pred, current_midprice, future_midprice,
                                 C=C_BASELINE):
    """
    Returns (final_score, f05, pnl_average).
    """
    f05 = fbeta_score(y_true, y_pred, beta=0.5, labels=[0, 2],
                      average="macro", zero_division=0)
    pnl_avg = calculate_returns(y_pred, current_midprice, future_midprice)
    diff = pnl_avg - C
    final_score = f05 * (diff ** 2) * np.sign(diff) * 10000
    return float(final_score), float(f05), float(pnl_avg)


def precision_recall_on_trades(y_true, y_pred):
    """Macro precision/recall on the traded classes [0, 2]."""
    prec = precision_score(y_true, y_pred, labels=[0, 2], average="macro",
                           zero_division=0)
    rec = recall_score(y_true, y_pred, labels=[0, 2], average="macro",
                       zero_division=0)
    return float(prec), float(rec)


def trade_stats(y_true, y_pred, current_midprice, future_midprice):
    """Convenience bundle used by all training scripts."""
    y_pred = np.asarray(y_pred)
    n_long = int((y_pred == 2).sum())
    n_short = int((y_pred == 0).sum())
    n_trade = n_long + n_short
    trade_pct = 100.0 * n_trade / max(1, len(y_pred))

    final, f05, pnl = calculate_competition_metric(
        y_true, y_pred, current_midprice, future_midprice
    )
    prec, rec = precision_recall_on_trades(y_true, y_pred)

    win_rate = 0.0
    if n_trade > 0:
        x = np.asarray(future_midprice) - np.asarray(current_midprice)
        direction = np.where(y_pred == 2, 1, np.where(y_pred == 0, -1, 0))
        profit = direction * x
        win_rate = float(np.mean(profit[y_pred != 1] > 0))

    return dict(
        final_score=final, f05=f05, pnl=pnl,
        precision=prec, recall=rec, win_rate=win_rate,
        n_long=n_long, n_short=n_short, n_trades=n_trade, trade_pct=trade_pct,
    )
