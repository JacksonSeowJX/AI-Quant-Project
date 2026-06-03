import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import pandas as pd
import numpy as np
import time

class LOBSequenceDataset(Dataset):
    \"\"\"
    PyTorch Dataset for generating 100-tick sequences.
    This avoids creating the overlapping sequences in memory.
    \"\"\"
    def __init__(self, df, feature_cols, target_col, seq_len=100):
        self.seq_len = seq_len
        self.features = df[feature_cols].values.astype(np.float32)
        self.targets = df[target_col].values.astype(np.int64)
        
        # We must not cross day or stock boundaries!
        # Find valid starting indices for sequences of length seq_len
        print(\"Finding valid sequence boundaries...\")
        df['group_id'] = df.groupby(['date', 'sym']).ngroup()
        group_ids = df['group_id'].values
        
        self.valid_indices = []
        # Vectorized check for valid sequences
        # A sequence starting at i is valid if group_id[i] == group_id[i + seq_len - 1]
        for i in range(len(df) - seq_len + 1):
            if group_ids[i] == group_ids[i + seq_len - 1]:
                self.valid_indices.append(i)
                
        print(f\"Found {len(self.valid_indices)} valid sequences of length {seq_len}.\")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        start_idx = self.valid_indices[idx]
        end_idx = start_idx + self.seq_len
        
        x = self.features[start_idx:end_idx]
        # The target label is for the LAST tick in the sequence
        y = self.targets[end_idx - 1]
        
        return torch.tensor(x), torch.tensor(y)

class SimpleLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes=3):
        super(SimpleLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Batch first means input is (batch, seq, feature)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
        
        # Readout layer
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # Initialize hidden state with zeros
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
