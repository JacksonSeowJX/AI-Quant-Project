import numpy as np
from sklearn.metrics import precision_score, recall_score, fbeta_score

def calculate_returns(y_pred, current_midprice, future_midprice):
    """
    Calculate the PnL average based on predictions and actual midprice changes.
    
    y_pred: predicted labels (0=down, 1=flat, 2=up)
    current_midprice: midprice at time t
    future_midprice: midprice at time t+n
    
    Returns: pnl_average (Single return)
    """
    # x = future_midprice - current_midprice
    x = future_midprice - current_midprice
    
    # Returns based on predictions
    # Pred = 2 (Up): buy now, sell at t+n -> profit = x
    # Pred = 0 (Down): sell now, buy at t+n -> profit = -x
    # Pred = 1 (Flat): no action -> profit = 0
    
    profits = np.zeros_like(x)
    
    mask_up = (y_pred == 2)
    mask_down = (y_pred == 0)
    
    profits[mask_up] = x[mask_up]
    profits[mask_down] = -x[mask_down]
    
    cumulative_return = np.sum(profits)
    
    total_trades = np.sum(mask_up) + np.sum(mask_down)
    
    if total_trades == 0:
        return 0.0
        
    pnl_average = cumulative_return / total_trades
    return pnl_average

def calculate_competition_metric(y_true, y_pred, current_midprice, future_midprice, C=0.0004):
    """
    Calculate the Final-Score as defined by the platform.
    """
    # Precision and Recall macro average (ignoring class 1 typically, but let's use macro for all, 
    # or perhaps just for the traded classes 0 and 2. Scikit-learn macro averages across all present classes.
    # To be safe and prioritize 0 and 2, we can do macro over labels=[0, 2]
    # Let's compute overall F0.5 score as macro across 0 and 2.
    f05 = fbeta_score(y_true, y_pred, beta=0.5, labels=[0, 2], average='macro', zero_division=0)
    
    pnl_avg = calculate_returns(y_pred, current_midprice, future_midprice)
    
    sign_val = np.sign(pnl_avg - C)
    
    final_score = f05 * (pnl_avg - C)**2 * sign_val * 10000
    
    return final_score, f05, pnl_avg
