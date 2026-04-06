import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from preprocessor import load_swat_p1, normalize
from naive_model import NaiveLSTM

def create_naive_windows(series, window_size=100):
    samples = []
    for start in range(0, len(series)- window_size, 50):
        window = series[start:start + window_size]
        inp = window[:-1].reshape(-1, 1)
        out = window[1:].reshape(-1, 1)
        samples.append((inp, out))
    return samples

def train_one_signal(signal_data, config):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = NaiveLSTM(hidden_size=config['hidden_size'],
                      num_layers=config['num_layers']).to(device)
    
    #window signal's normal data
    samples = create_naive_windows(signal_data, config['window_size'])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])

    model.train()
    for epoch in range(config['n_epochs']):
        total_loss = 0
        count = 0

        for i in range(0, len(samples), config['batch_size']):
            batch = samples[i:i+config['batch_size']]
            #stack windows in batch into tensors
            inps = torch.tensor(np.stack([s[0] for s in batch]), dtype=torch.float32).to(device)
            outs = torch.tensor(np.stack([s[1] for s in batch]), dtype=torch.float32).to(device)

            optimizer.zero_grad()
            preds = model(inps)
            loss = criterion(preds, outs)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            count += 1
        
        if epoch % 10 == 0:
            print(f"    Epoch {epoch}: loss = {total_loss/count:.6f}")

    return model


def run_naive_inference(models, attack_df, signal_cols, config, device):
    window_size = config['window_size']
    seq_len = window_size - 1
    window_skip = 50

    values = attack_df[signal_cols].values
    n_windows = (len(values) - window_size) // window_skip + 1
    n_timesteps = (n_windows-1) * window_skip + seq_len

    pred_sum = np.zeros((n_timesteps, len(signal_cols)))
    actual_sum = np.zeros((n_timesteps, len(signal_cols)))
    count = np.zeros(n_timesteps)

    with torch.no_grad():
        for sig_idx, (signal, model) in enumerate(zip(signal_cols, models)):
            model.eval()
            sig_values = values[:, sig_idx]

            for w in range(n_windows):
                start = w*window_skip
                window = sig_values[start:start + window_size]
                inp = torch.tensor(window[:-1].reshape(1, -1, 1), dtype=torch.float32).to(device)
                pred = model(inp).cpu().numpy().reshape(-1)

                t_start = w * window_skip
                t_end = t_start +seq_len

                pred_sum[t_start:t_end, sig_idx] += pred
                actual_sum[t_start:t_end, sig_idx] += window[1:]

                if sig_idx == 0:
                    count[t_start:t_end] += 1

        #avg overlapping preds
        timestep_preds = pred_sum / count[:, None]
        timestep_actuals = actual_sum / count[:, None]
        return timestep_preds, timestep_actuals
    
def detect_naive(config):
    signal_cols = config['cont_signals'] + config['disc_signals']
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("[1/5] Loading data...")
    normal_df, attack_df = load_swat_p1(config['normal_path'], config['attack_path'])
    normal_df, attack_df, stats = normalize(normal_df, attack_df)

    #One model per signal
    print("[2/5] Training naive models...")
    models = []
    for sig in signal_cols:
        print(f"    Training model for {sig}...")
        model = train_one_signal(normal_df[sig].values, config)
        models.append(model)

    #save all 6 models in one file
    os.makedirs(os.path.dirname(config['save_model_path']), exist_ok=True)
    torch.save({signal: model.state_dict() for signal, model in zip(signal_cols, models)}, config['save_model_path'])

    #Run each model on attack data independently
    print("[3/5] Running inference...")
    timestep_preds, timestep_actuals = run_naive_inference(models, attack_df.reset_index(drop=True), signal_cols, config, device)

    residuals = np.abs(timestep_actuals - timestep_preds)

    print("Per-signal mean residual:")
    for i, name in enumerate(signal_cols):
        print(f"    {name}: mean={residuals[:, i].mean():.4f}, max={residuals[:, i].max():.4f}")

    #Build ground truth labels
    print("[4/5] Evaluating...")
    window_size = config['window_size']
    seq_len = window_size - 1
    row_labels = attack_df.reset_index(drop=True)['label'].values.astype(np.int8)
    n_windows = (len(attack_df) - window_size) // 50 + 1
    n_timesteps = (n_windows - 1) * 50 + seq_len
    labels = row_labels[:n_timesteps]

    n = len(timestep_preds)
    labels = labels[:n]

    #Per signal F1 sweep: 200 thresholds tried, best F1-yielding threshold chosen
    thresholds = {}
    signal_f1s = {}
    for i, signal in enumerate(signal_cols):
        sig_res = residuals[:, i]
        candidates = np.linspace(sig_res.min(), sig_res.max(), 200)
        best_f1, best_thresh = 0.0, candidates[0]
        for thresh in candidates:
            pred_binary = (sig_res > thresh).astype(int)
            f1 = f1_score(labels, pred_binary, zero_division=0)
            if f1 > best_f1:
                best_f1, best_thresh = f1, thresh
        thresholds[signal] = best_thresh
        signal_f1s[signal] = best_f1

    # thresholds['P102'] = float('inf')  # P102 INCLUDED for this run
    #Exclude signals w weak individual F1 scores
    for signal in list(thresholds.keys()):
        if signal_f1s[signal] < config['min_signal_f1']:
            thresholds[signal] = float('inf')
            print(f"    Excluding {signal} (F1={signal_f1s[signal]:.4f})")

    #Combined detection: flag timestep if any included signal exceeds its threshold
    combined = np.zeros(n, dtype=int)
    for i, signal in enumerate(signal_cols):
        combined |= (residuals[:, i] > thresholds[signal]).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels, combined, labels=[0,1]).ravel()
    metrics = {
        'precision': precision_score(labels, combined, zero_division=0),
        'recall': recall_score(labels, combined, zero_division=0),
        'f1': f1_score(labels, combined, zero_division=0),
        'roc_auc': roc_auc_score(labels, residuals.max(axis=1)) if labels.sum()>0 else float('nan'),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn),
    }

    print("[5/5] Results:")
    for k, v in metrics.items():
        print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")

    #Per-attack detection breakdown
    attack_defs = [
        ('2015-12-28 10:29:14', '2015-12-28 10:44:53', 1, 'actuator', 'MV101 opened'),
        ('2015-12-28 10:51:08', '2015-12-28 10:58:30', 2, 'actuator', 'P102 forced on'),
        ('2015-12-28 11:22:00', '2015-12-28 11:28:22', 3, 'spoof', 'LIT101 spoofed'),
        ('2015-12-29 18:30:00', '2015-12-29 18:42:00', 21, 'combo', 'MV101+LIT101 spoofed'),
        ('2015-12-30 17:04:56', '2015-12-30 17:29:00', 26, 'combo', 'P101+LIT301 spoofed'),
        ('2015-12-31 15:47:40', '2015-12-31 16:07:10', 30, 'combo', 'P101+LIT101+MV201'),
        ('2016-01-01 14:21:12', '2016-01-01 14:28:35', 33, 'spoof', 'LIT101 spoofed'),
        ('2016-01-01 17:12:40', '2016-01-01 17:14:20', 34, 'actuator', 'P101 turned off'),
        ('2016-01-01 17:18:56', '2016-01-01 17:26:56', 35, 'actuator', 'P101+P102 off'),
        ('2016-01-01 22:16:01', '2016-01-01 22:25:00', 36, 'spoof', 'LIT101 spoofed'),
    ]
    timestamps = attack_df.reset_index(drop=True)['timestamp'].values[:n]
    ts_series = pd.to_datetime(timestamps)
    print("\nPer-attack detection:")
    type_counts = {'spoof': [0,0], 'combo': [0,0], 'actuator': [0,0]}
    for start_str, end_str, aid, atype, desc in attack_defs:
        mask = (ts_series >= pd.Timestamp(start_str)) & (ts_series <= pd.Timestamp(end_str))
        if mask.any():
            detected = combined[mask].any()
            status = "CAUGHT" if detected else "MISSED"
            print(f"    Attack {aid:2d} [{atype:8s}] {status}: {desc}")
            type_counts[atype][1] += 1
            if detected:
                type_counts[atype][0] += 1
    print(f"\nBy type: Spoof={type_counts['spoof'][0]}/{type_counts['spoof'][1]} "
          f"Combo={type_counts['combo'][0]}/{type_counts['combo'][1]} "
          f"Actuator={type_counts['actuator'][0]}/{type_counts['actuator'][1]}")

    #Visualize
    visualize_naive(attack_df.reset_index(drop=True), timestep_actuals, timestep_preds,
                    residuals, labels, thresholds, metrics, signal_cols, config)

    return metrics


def visualize_naive(attack_df, timestep_actuals, timestep_preds, residuals,
                    labels, thresholds, metrics, signal_cols, config):
    colors = ['tab:blue', 'tab:orange', 'tab:brown', 'tab:green', 'tab:pink', 'tab:purple']
    n = len(timestep_preds)
    timestamps = attack_df['timestamp'].values[:n]

    #Build attack shading spans
    attack_spans = []
    in_attack = False
    for i in range(n):
        if labels[i] == 1 and not in_attack:
            start_idx = i
            in_attack = True
        elif labels[i] == 0 and in_attack:
            attack_spans.append((timestamps[start_idx], timestamps[i-1]))
            in_attack = False
    if in_attack:
        attack_spans.append((timestamps[start_idx], timestamps[n-1]))

    fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True)

    #Panel 1: Continuous Actual v Predicted
    for i in [0, 1, 2]:  # FIT101, LIT101, LIT301
        axes[0].plot(timestamps, timestep_actuals[:, i], color=colors[i],
                     linestyle='-', label=f'{signal_cols[i]} Actual', alpha=.8)
        axes[0].plot(timestamps, timestep_preds[:, i], color=colors[i],
                     linestyle='--', label=f'{signal_cols[i]} Predicted', alpha=.8)
    for start_ts, end_ts in attack_spans:
        axes[0].axvspan(pd.Timestamp(start_ts), pd.Timestamp(end_ts), color='red', alpha=0.15)
    axes[0].set_ylabel('Normalized Value')
    axes[0].legend(loc='upper right', fontsize=8)
    axes[0].set_title('Naive LSTM: Continuous Signals (each predicted independently)')

    #Panel 2: Discrete Actual v Predicted
    for i in [3, 4, 5]:  # MV101, P101, P102
        axes[1].plot(timestamps, timestep_actuals[:, i], color=colors[i],
                     linestyle='-', label=f'{signal_cols[i]} Actual', alpha=.8)
        axes[1].plot(timestamps, timestep_preds[:, i], color=colors[i],
                     linestyle='--', label=f'{signal_cols[i]} Predicted', alpha=.8)
    for start_ts, end_ts in attack_spans:
        axes[1].axvspan(pd.Timestamp(start_ts), pd.Timestamp(end_ts), color='red', alpha=.15)
    axes[1].set_ylabel('State')
    axes[1].legend(loc='upper right', fontsize=8)
    axes[1].set_title('Naive LSTM: Discrete Signals (each predicted independently)')

    #Panel 3: Per-Signal Residuals w Thresholds
    per_signal = np.abs(timestep_actuals - timestep_preds)
    for i in range(len(signal_cols)):
        axes[2].plot(timestamps, per_signal[:, i], color=colors[i],
                     alpha=0.6, label=f'{signal_cols[i]} Residual')
        axes[2].axhline(y=thresholds[signal_cols[i]], color=colors[i], linestyle='--', alpha=.5)
    for start_ts, end_ts in attack_spans:
        axes[2].axvspan(pd.Timestamp(start_ts), pd.Timestamp(end_ts), color='red', alpha=0.2)
    axes[2].set_ylabel('|Residual|')
    axes[2].legend(loc='upper right', fontsize=8)
    axes[2].set_title('Per Signal Residuals')

    #Panel 4: Combined Detection v Ground Truth
    combined = np.zeros(n, dtype=int)
    for i, name in enumerate(signal_cols):
        combined |= (residuals[:, i] >= thresholds[name]).astype(int)
    axes[3].fill_between(timestamps, labels, alpha=0.3, color='red', label='Ground Truth')
    axes[3].fill_between(timestamps, combined, alpha=0.3, color='blue', label='Detections')
    axes[3].set_ylabel('Attack')
    axes[3].legend()
    axes[3].set_title('Ground Truth v Detection')

    #Stats footer
    thresholds_text = " | ".join([f"{name}={thresholds[name]:.3f}" for name in signal_cols])
    metrics_text = (f"Precision={metrics['precision']:.1%} Recall={metrics['recall']:.1%} "
                    f"F1={metrics['f1']:.1%} AUC={metrics['roc_auc']:.3f} "
                    f"Thresholds={thresholds_text}")
    fig.text(.5, .01, metrics_text, ha='center', fontsize=9, style='italic')

    plt.tight_layout(rect=[0, .03, 1, 1])
    os.makedirs('plots', exist_ok=True)
    plt.savefig(config['plot_save_path'], dpi=150)
    plt.close()
    print(f"Plot saved to {config['plot_save_path']}")
    
if __name__ == "__main__":
    config = {
        'normal_path': '../swat_a1_a2_normal_clean.csv',
        'attack_path': '../swat_a1_a2_attack_clean.csv',

        'cont_signals': ['FIT101', 'LIT101', 'LIT301'],
        'disc_signals': ['MV101', 'P101', 'P102'],

        'window_size': 100,
        'hidden_size': 32,
        'num_layers': 1,
        'lr': 1e-3,
        'n_epochs': 50,
        'batch_size': 64,

        'min_signal_f1': 0.15,

        'save_model_path': 'models/naive_lstm_a1a2_withP102.pt',
        'plot_save_path': 'plots/naive_lstm_a1a2_withP102.png',
    }
    detect_naive(config)