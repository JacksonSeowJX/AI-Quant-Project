import pandas as pd
import numpy as np
import gc
import os
import glob

def reduce_mem_usage(df):
    """Iterate through all the columns of a dataframe and modify the data type to reduce memory usage."""
    start_mem = df.memory_usage().sum() / 1024**2
    
    for col in df.columns:
        col_type = df[col].dtype
        
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)  
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float32) # float16 has some issues with LightGBM and precision
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    
    end_mem = df.memory_usage().sum() / 1024**2
    print(f'Memory usage decreased to {end_mem:.2f} Mb ({(100 * (start_mem - end_mem) / start_mem):.1f}% reduction)')
    return df

def load_and_preprocess(filepath, nrows=None, n_ticks_target=5):
    """
    Load data, reduce memory, and generate rolling features.
    """
    if os.path.isdir(filepath):
        print(f"Loading data from directory {filepath}...")
        all_files = glob.glob(os.path.join(filepath, "*.csv"))
        # Sort files to ensure some consistency
        all_files.sort()
        
        df_list = []
        rows_loaded = 0
        for f in all_files:
            if nrows is not None and rows_loaded >= nrows:
                break
            
            # Load a chunk of rows if we only need a few more
            rows_to_read = nrows - rows_loaded if nrows is not None else None
            temp_df = pd.read_csv(f, nrows=rows_to_read)
            df_list.append(temp_df)
            rows_loaded += len(temp_df)
            
        df = pd.concat(df_list, ignore_index=True)
    else:
        print(f"Loading data from file {filepath}...")
        df = pd.read_csv(filepath, nrows=nrows)
    
    # Sort by date, sym, time just to be absolutely sure
    df = df.sort_values(by=['date', 'sym', 'time']).reset_index(drop=True)
    
    # We need to know future midprice to calculate metrics later
    # n_ticks_target can be 5, 10, 20, 40, or 60
    # Create the target midprice column by grouping by date and sym, and shifting backwards
    print(f"Generating future midprice for {n_ticks_target} ticks...")
    df[f'future_midprice_{n_ticks_target}'] = df.groupby(['date', 'sym'])['n_midprice'].shift(-n_ticks_target)
    
    # Advanced Limit Order Book (LOB) Features as suggested in PPTX
    print("Generating advanced LOB features...")
    # 1. i-level Spread and Order Imbalance
    for i in range(1, 6):
        # i-level Spread
        df[f'spread_{i}'] = df[f'n_ask{i}'] - df[f'n_bid{i}']
        
        # i-level MidPrice
        df[f'level_midprice_{i}'] = (df[f'n_ask{i}'] + df[f'n_bid{i}']) / 2.0
        
        # Relative Spread
        df[f'rel_spread_{i}'] = df[f'spread_{i}'] / (df[f'level_midprice_{i}'] + 1e-8)
        
        # Order Imbalance
        df[f'volume_imbalance_{i}'] = (df[f'n_bsize{i}'] - df[f'n_asize{i}']) / (df[f'n_bsize{i}'] + df[f'n_asize{i}'] + 1e-8)
        
        # Relative Price Distances (distance to main midprice)
        df[f'bid_dist_{i}'] = df['n_midprice'] - df[f'n_bid{i}']
        df[f'ask_dist_{i}'] = df[f'n_ask{i}'] - df['n_midprice']
    
    # 2. Accumulated Order Imbalance (Total Imbalance)
    total_bsize = sum(df[f'n_bsize{i}'] for i in range(1, 6))
    total_asize = sum(df[f'n_asize{i}'] for i in range(1, 6))
    df['total_volume_imbalance'] = (total_bsize - total_asize) / (total_bsize + total_asize + 1e-8)
    
    # Rolling mean of midprice and amount_delta over past 10 and 50 ticks
    grouped = df.groupby(['date', 'sym'])
    df['midprice_roll_mean_10'] = grouped['n_midprice'].transform(lambda x: x.rolling(10, min_periods=1).mean())
    df['midprice_roll_std_10'] = grouped['n_midprice'].transform(lambda x: x.rolling(10, min_periods=1).std())
    df['amount_roll_mean_10'] = grouped['amount_delta'].transform(lambda x: x.rolling(10, min_periods=1).mean())
    
    df['midprice_roll_mean_50'] = grouped['n_midprice'].transform(lambda x: x.rolling(50, min_periods=1).mean())
    df['midprice_roll_std_50'] = grouped['n_midprice'].transform(lambda x: x.rolling(50, min_periods=1).std())
    
    # Drop rows where future midprice is NaN (the last n ticks of each day)
    print(f"Dropping last {n_ticks_target} rows per day/sym...")
    df = df.dropna(subset=[f'future_midprice_{n_ticks_target}'])
    
    # Reduce memory
    df = reduce_mem_usage(df)
    
    return df
