import numpy as np
import pandas as pd
from torch.utils.data import Dataset

def load_swat_p1(normal_path, attack_path):
    normal = pd.read_csv(normal_path, parse_dates=['timestamp'])
    attack = pd.read_csv(attack_path, parse_dates=['timestamp'])
    return normal, attack

def normalize(train_df, test_df, continuous_cols = ['FIT101', 'LIT101', 'LIT301']):
    stats = {}
    for col in continuous_cols:
        col_min = train_df[col].min()
        col_max = train_df[col].max()
        stats[col] = (col_min, col_max)
        train_df[col] = (train_df[col]- col_min) / (col_max-col_min)
        test_df[col] = (test_df[col] - col_min) / (col_max - col_min)
    return train_df, test_df, stats

def create_windows(df, cont_signals, disc_signals, cont_window=900, disc_window=30, window_skip=10):
    cont_vals = df[cont_signals].values
    disc_vals = df[disc_signals].values

    samples = []
    start = 0
    while start + cont_window <= len(cont_vals):
        #Continuous
        cont_chunk = cont_vals[start : start + cont_window]
        cont_inp = cont_chunk[:-1, :].T
        cont_out = cont_chunk[1:, :].T

        #Discrete: last disc_window steps of same time range
        disc_start = start + cont_window - disc_window
        disc_chunk = disc_vals[disc_start : start + cont_window]
        disc_inp = disc_chunk[:-1, :].T
        disc_out = disc_chunk[1:, :].T

        samples.append((cont_inp, disc_inp, cont_out, disc_out))
        start += window_skip

    return samples

class SWaTDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        cont_inp, disc_inp, cont_out, disc_out = self.samples[index]
        return cont_inp, disc_inp, cont_out, disc_out
