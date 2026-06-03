import json
import pandas as pd
from data_prep import load_and_preprocess

def generate_config():
    # We load a tiny subset just to get the feature names
    df = load_and_preprocess('../FBDQA2021A_MMP_Challenge/data', nrows=100, n_ticks_target=5)
    
    exclude_cols = ['date', 'time', 'sym', 'future_midprice_5', 
                    'label_5', 'label_10', 'label_20', 'label_40', 'label_60']
    
    features = [c for c in df.columns if c not in exclude_cols]
    
    config = {
        "python_version": "3.10",
        "batch": 256,
        "feature": features,
        "label": ["label_20", "label_5", "label_10", "label_40", "label_60"]
    }
    
    with open('config.json', 'w') as f:
        json.dump(config, f, indent=4)
        
    print("Generated config.json")
    print(f"Total features: {len(features)}")

if __name__ == "__main__":
    generate_config()
