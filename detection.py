import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from preprocessor import load_swat_p1, normalize, create_windows
from transformer import DualBranchTransformer

def load_model(config):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = DualBranchTransformer(
        cont_window=config['cont_window'],
        disc_window=config['disc_window'],
        n_cont=config['n_cont'],
        n_disc=config['n_disc'],
        d_model=config['d_model'],
        n_heads=config['n_heads'],
        num_layers_cont=config['num_layers_cont'],
        num_layers_disc=config['num_layers_disc'],
        dim_feedforward=config['dim_feedforward'],
        dropout=config['dropout'],
        activation='relu',
        norm='BatchNorm'
    ).to(device)

    model.load_state_dict(torch.load(config['model_path'], map_location=device))
    model.eval()
    return model, device

def run_inference(model, test_samples, config, device):
    cont_window = config['cont_window']
    disc_window = config['disc_window']
    window_skip = config['window_skip']
    disc_seq_len = disc_window - 1  # 29
    n_windows = len(test_samples)
    n_timesteps = (n_windows - 1) * window_skip + disc_seq_len

    pred_sum = np.zeros((n_timesteps, 6))
    actual_sum = np.zeros((n_timesteps, 6))
    count = np.zeros(n_timesteps)

    with torch.no_grad():
        for batch_start in range(0, n_windows, config['batch_size']):
            batch_slice = test_samples[batch_start:batch_start + config['batch_size']]

            cont_inps = torch.stack([torch.tensor(s[0], dtype=torch.float32) for s in batch_slice]).to(device)
            disc_inps = torch.stack([torch.tensor(s[1], dtype=torch.float32) for s in batch_slice]).to(device)

            # Build actual labels: last disc_seq_len of cont_out + disc_out
            cont_outs = np.stack([s[2][:, -disc_seq_len:] for s in batch_slice])  # (batch, 3, 29)
            disc_outs = np.stack([s[3] for s in batch_slice])  # (batch, 3, 29)
            actuals = np.concatenate([cont_outs, disc_outs], axis=1)  # (batch, 6, 29)

            preds = model(cont_inps, disc_inps).cpu().numpy()  # (batch, 6, 29)

            for i, window_idx in enumerate(range(batch_start, batch_start + len(batch_slice))):
                t_start = window_idx * window_skip
                t_end = t_start + disc_seq_len
                pred_sum[t_start:t_end] += preds[i].T
                actual_sum[t_start:t_end] += actuals[i].T
                count[t_start:t_end] += 1

    timestep_preds = pred_sum / count[:, None]
    timestep_actuals = actual_sum / count[:, None]
    return timestep_preds, timestep_actuals

def compute_residuals(timestep_preds, timestep_actuals):
    return np.abs(timestep_actuals - timestep_preds)

def build_ground_truth(attack_df, config):
    cont_window = config['cont_window']
    disc_window = config['disc_window']
    window_skip = config['window_skip']
    disc_seq_len = disc_window - 1

    row_labels = attack_df['label'].values.astype(np.int8)
    n_windows = (len(attack_df) - cont_window) // window_skip + 1
    n_timesteps = (n_windows - 1) * window_skip + disc_seq_len

    offset = cont_window - disc_window + 1
    return row_labels[offset:offset + n_timesteps]

def select_per_signal_thresholds(residuals, labels):
    signals = ['FIT101', 'LIT101', 'LIT301', 'MV101', 'P101', 'P102']
    thresholds = {}
    signal_f1s = {}
    for i, signal in enumerate(signals):
        signal_residual = residuals[:, i]
        candidates = np.linspace(signal_residual.min(), signal_residual.max(), 200)
        best_f1, best_thresh = 0.0, candidates[0]
        for thresh in candidates:
            preds_binary = (signal_residual >= thresh).astype(int)
            f1 = f1_score(labels, preds_binary, zero_division=0)
            if f1 > best_f1:
                best_f1, best_thresh = f1, thresh
        thresholds[signal] = best_thresh
        signal_f1s[signal] = best_f1
        print(f"   {signal}: threshold = {best_thresh:.4f}, best_f1={best_f1:.4f} ")
    return thresholds, signal_f1s

def compute_metrics_per_signal(residuals, labels, thresholds):
    signals = ['FIT101', 'LIT101', 'LIT301', 'MV101', 'P101', 'P102']
    combined = np.zeros(len(labels), dtype=int)
    for i, signal in enumerate(signals):
        combined |= (residuals[:, i] >= thresholds[signal]).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels, combined, labels=[0,1]).ravel()
    return {
        'precision': precision_score(labels, combined, zero_division=0),
        'recall': recall_score(labels, combined, zero_division=0),
        'f1': f1_score(labels, combined, zero_division=0),
        'roc_auc': roc_auc_score(labels, residuals.max(axis=1)) if labels.sum() > 0 else float('nan'),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn),
    }

def get_attack_defs():
    """Attack definitions with type classification."""
    return [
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

def compute_per_attack_stats(timestamps, combined, attack_defs):
    """Compute detection rate per attack and per attack type."""
    ts_series = pd.to_datetime(timestamps)
    attack_results = []
    for start_str, end_str, aid, atype, desc in attack_defs:
        mask = (ts_series >= pd.Timestamp(start_str)) & (ts_series <= pd.Timestamp(end_str))
        if mask.any():
            detected = combined[mask].any()
            attack_results.append((aid, atype, desc, bool(detected)))

    # Per-type summary
    type_stats = {}
    for atype in ['spoof', 'combo', 'actuator']:
        type_attacks = [r for r in attack_results if r[1] == atype]
        caught = sum(1 for r in type_attacks if r[3])
        total = len(type_attacks)
        type_stats[atype] = (caught, total)

    return attack_results, type_stats

def visualize(attack_df, timestep_actuals, timestep_preds, residuals,
                labels, thresholds, metrics, config, weighted_residual=None):
    signal_names = ['FIT101', 'LIT101', 'LIT301', 'MV101', 'P101', 'P102']
    colors = ['tab:blue', 'tab:orange', 'tab:brown', 'tab:green', 'tab:pink', 'tab:purple']
    attack_type_colors = {'spoof': 'red', 'combo': 'orange', 'actuator': 'gray'}
    n = len(timestep_preds)

    offset = config['cont_window'] - config['disc_window'] + 1
    timestamps = attack_df['timestamp'].values[offset:offset + n]
    ts_series = pd.to_datetime(timestamps)
    attack_defs = get_attack_defs()

    #Build combined detection array
    if weighted_residual is not None:
        combined = (weighted_residual >= thresholds.get('weighted', 0)).astype(int)
    else:
        combined = np.zeros(n, dtype=int)
        for i, name in enumerate(signal_names):
            combined |= (residuals[:, i] >= thresholds[name]).astype(int)

    #Per-attack stats
    attack_results, type_stats = compute_per_attack_stats(timestamps, combined, attack_defs)

    #Print per-attack results
    print("\nPer-attack detection:")
    for aid, atype, desc, detected in attack_results:
        status = "CAUGHT" if detected else "MISSED"
        print(f"  Attack {aid:2d} [{atype:8s}] {status}: {desc}")
    print(f"\nBy type: Spoof={type_stats['spoof'][0]}/{type_stats['spoof'][1]} "
          f"Combo={type_stats['combo'][0]}/{type_stats['combo'][1]} "
          f"Actuator={type_stats['actuator'][0]}/{type_stats['actuator'][1]}")

    # === DETAILED 4-PANEL PLOT ===
    fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True)

    #Panel 1: Continuous Actual v Predicted
    for i in [0, 1, 2]:
        axes[0].plot(timestamps, timestep_actuals[:, i], color=colors[i],
                     linestyle='-', label=f'{signal_names[i]} Actual', alpha=.8)
        axes[0].plot(timestamps, timestep_preds[:, i], color=colors[i],
                    linestyle='--', label=f'{signal_names[i]} Predicted', alpha=.8)
    for start_str, end_str, aid, atype, desc in attack_defs:
        s, e = pd.Timestamp(start_str), pd.Timestamp(end_str)
        if ts_series.min() <= s <= ts_series.max():
            axes[0].axvspan(s, e, color=attack_type_colors[atype], alpha=0.15)
    axes[0].set_ylabel('Normalized Value')
    axes[0].legend(loc='upper right', fontsize=8)
    axes[0].set_title('Continuous Signals: Actual (solid) v Predicted (dashed)')

    #Panel 2: Discrete Actual v Predicted
    for i in [3, 4, 5]:
        axes[1].plot(timestamps, timestep_actuals[:, i], color=colors[i],
                     linestyle='-', label=f'{signal_names[i]} Actual', alpha=.8)
        axes[1].plot(timestamps, timestep_preds[:, i], color=colors[i],
                    linestyle='--', label=f'{signal_names[i]} Predicted', alpha=.8)
    for start_str, end_str, aid, atype, desc in attack_defs:
        s, e = pd.Timestamp(start_str), pd.Timestamp(end_str)
        if ts_series.min() <= s <= ts_series.max():
            axes[1].axvspan(s, e, color=attack_type_colors[atype], alpha=0.15)
    axes[1].set_ylabel('State')
    axes[1].legend(loc='upper right', fontsize=8)
    axes[1].set_title('Discrete Signals: Actual (solid) v Predicted (dashed)')

    #Panel 3: Weighted Residual
    if weighted_residual is not None:
        axes[2].plot(timestamps, weighted_residual, color='tab:blue', alpha=0.7, label='Weighted Residual')
        axes[2].axhline(y=thresholds.get('weighted', 0), color='red', linestyle='--', alpha=0.7, label=f'Threshold={thresholds.get("weighted", 0):.4f}')
    else:
        per_signal = np.abs(timestep_actuals - timestep_preds)
        for i in range(6):
            axes[2].plot(timestamps, per_signal[:, i], color=colors[i],
                         alpha=0.6, label=f'{signal_names[i]} Residual')
    for start_str, end_str, aid, atype, desc in attack_defs:
        s, e = pd.Timestamp(start_str), pd.Timestamp(end_str)
        if ts_series.min() <= s <= ts_series.max():
            axes[2].axvspan(s, e, color=attack_type_colors[atype], alpha=0.2)
    axes[2].set_ylabel('Weighted |Residual|')
    axes[2].legend(loc='upper right', fontsize=8)
    axes[2].set_title('Weighted Residual (continuous-heavy)')

    #Panel 4: Detection v Ground Truth (color-coded)
    det = (weighted_residual >= thresholds.get('weighted', 0)).astype(int) if weighted_residual is not None else combined
    axes[3].fill_between(timestamps, det, alpha=0.3, color='blue', label='Detections')
    for start_str, end_str, aid, atype, desc in attack_defs:
        s, e = pd.Timestamp(start_str), pd.Timestamp(end_str)
        if ts_series.min() <= s <= ts_series.max():
            axes[3].axvspan(s, e, color=attack_type_colors[atype], alpha=0.3)
    axes[3].set_ylabel('Attack')
    handles = [plt.Rectangle((0,0),1,1, color=c, alpha=0.3) for c in ['red','orange','gray','blue']]
    axes[3].legend(handles, ['Spoof', 'Combo', 'Actuator', 'Detection'], loc='upper right', fontsize=8)
    axes[3].set_title('Ground Truth v Detection')

    #Stats footer
    total_normal = (labels == 0).sum()
    far = metrics['FP'] / total_normal * 100 if total_normal > 0 else 0
    type_text = (f"Spoof={type_stats['spoof'][0]}/{type_stats['spoof'][1]} | "
                 f"Combo={type_stats['combo'][0]}/{type_stats['combo'][1]} | "
                 f"Actuator={type_stats['actuator'][0]}/{type_stats['actuator'][1]}")
    metrics_text = (f"FAR={far:.2f}% | AUC={metrics['roc_auc']:.3f} | "
                    f"Threshold={metrics['threshold']:.3f} | {type_text}")
    fig.text(.5, .01, metrics_text, ha='center', fontsize=9, style='italic')

    plt.tight_layout(rect=[0, .03, 1, 1])
    detail_path = config['plot_save_path'].replace('.png', '_detailed.png')
    plt.savefig(detail_path, dpi=150)
    plt.close()
    print(f"Detailed plot saved to {detail_path}")

    # === CLEAN RESULTS PLOT (single panel) ===
    fig, ax = plt.subplots(1, 1, figsize=(16, 4))

    #Detection overlay
    det_clean = (weighted_residual >= thresholds.get('weighted', 0)).astype(int) if weighted_residual is not None else combined
    ax.fill_between(timestamps, det_clean, alpha=0.25, color='blue', label='Detections')

    #Color-coded attack windows with labels
    for start_str, end_str, aid, atype, desc in attack_defs:
        s, e = pd.Timestamp(start_str), pd.Timestamp(end_str)
        if ts_series.min() <= s <= ts_series.max():
            ax.axvspan(s, e, color=attack_type_colors[atype], alpha=0.35)
            mid = s + (e - s) / 2
            ax.annotate(f'A{aid}', xy=(mid, 0.85), fontsize=7, ha='center',
                       fontweight='bold', color='black',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    ax.set_ylabel('Attack / Detection')
    ax.set_ylim(-0.05, 1.1)
    handles = [plt.Rectangle((0,0),1,1, color=c, alpha=0.35) for c in ['red','orange','gray','blue']]
    ax.legend(handles, ['Spoof', 'Combo', 'Actuator', 'Detection'], loc='upper left', fontsize=9)
    ax.set_title('Attack Detection Results by Type')

    #Footer with per-type stats and metrics
    total_normal = (labels == 0).sum()
    far_clean = metrics['FP'] / total_normal * 100 if total_normal > 0 else 0
    footer = (f"Spoof: {type_stats['spoof'][0]}/{type_stats['spoof'][1]} detected | "
              f"Combo: {type_stats['combo'][0]}/{type_stats['combo'][1]} | "
              f"Actuator: {type_stats['actuator'][0]}/{type_stats['actuator'][1]} | "
              f"FAR={far_clean:.2f}% | AUC={metrics['roc_auc']:.3f}")
    fig.text(.5, .01, footer, ha='center', fontsize=10, style='italic')

    plt.tight_layout(rect=[0, .05, 1, 1])
    results_path = config['plot_save_path'].replace('.png', '_results.png')
    plt.savefig(results_path, dpi=150)
    plt.close()
    print(f"Results plot saved to {results_path}")

def detect(config):
    print("[1/6] Loading data...")
    normal_df, attack_df = load_swat_p1(config['normal_path'], config['attack_path'])
    normal_df, attack_df, _ = normalize(normal_df, attack_df)

    print("[2/6] Creating windows...")
    test_samples = create_windows(attack_df.reset_index(drop=True),
                                        config['cont_signals'], config['disc_signals'],
                                        config['cont_window'], config['disc_window'],
                                        config['window_skip'])

    print("[3/6] Loading model...")
    model, device = load_model(config)

    print("[4/6] Running inference...")
    timestep_preds, timestep_actuals = run_inference(model, test_samples, config, device)

    residuals = compute_residuals(timestep_preds, timestep_actuals)
    signal_weights = {
        'FIT101': .0,
        'LIT101': .8,
        'LIT301': 0,
        'MV101': 0,
        'P101': 0,
        'P102': .2,
    }
    per_signal_residual = np.abs(timestep_preds - timestep_actuals)
    print("Per-signal mean residual:")
    signal_names = ['FIT101', 'LIT101', 'LIT301', 'MV101', 'P101', 'P102']
    for i, name in enumerate(signal_names):
        print(f"  {name}: mean={per_signal_residual[:, i].mean():.4f}, max={per_signal_residual[:,i].max():.4f}, "
              f"pct>0.5={np.mean(per_signal_residual[:, i] > 0.5):.2%}")

    print("[5/6] Evaluating...")
    labels = build_ground_truth(attack_df.reset_index(drop=True), config)
    n = len(timestep_preds)
    labels = labels[:n]

    normal_mask = labels[:len(residuals)] == 0
    normal_std = np.array([residuals[normal_mask, i].std() for i in range(6)])
    normal_std = np.where(normal_std == 0, 1.0, normal_std)
    print("Normal-state residual std per signal:")
    for i, name in enumerate(signal_names):
        print(f"  {name}: std={normal_std[i]:.4f}")
    normalized_residuals = residuals / normal_std[None, :]

    weights = np.array([signal_weights[s] for s in signal_names])
    weighted_residual = (normalized_residuals * weights[None, :]).sum(axis=1)

    offset = config['cont_window'] - config['disc_window'] + 1
    timestamps_for_labels = attack_df.reset_index(drop=True)['timestamp'].values[offset:offset + n]
    ts_series_labels = pd.to_datetime(timestamps_for_labels)
    spoof_combo_labels = np.zeros(n, dtype=int)
    for start_str, end_str, aid, atype, desc in get_attack_defs():
        if atype in ['spoof', 'combo']:
            mask = (ts_series_labels >= pd.Timestamp(start_str)) & (ts_series_labels <= pd.Timestamp(end_str))
            spoof_combo_labels[mask] = 1
    print(f"  Spoof+combo attack timesteps: {spoof_combo_labels.sum()}")

    spoof_combo_defs = [(s, e, aid, atype, desc) for s, e, aid, atype, desc in get_attack_defs() if atype in ['spoof', 'combo']]
    candidates = np.linspace(0, 15, 2000)
    best_thresh = candidates[0]
    best_fp = float('inf')
    for thresh in candidates:
        preds_binary = (weighted_residual >= thresh).astype(int)
        all_caught = True
        for start_str, end_str, aid, atype, desc in spoof_combo_defs:
            mask = (ts_series_labels >= pd.Timestamp(start_str)) & (ts_series_labels <= pd.Timestamp(end_str))
            if mask.any() and not preds_binary[mask].any():
                all_caught = False
                break
        if all_caught:
            fp = preds_binary[labels == 0].sum()
            if fp < best_fp:
                best_fp = fp
                best_thresh = thresh
    print(f"  Optimal threshold={best_thresh:.4f} (catches all spoof+combo, FP={best_fp})")

    combined = (weighted_residual >= best_thresh).astype(int)

    tn, fp, fn, tp = confusion_matrix(labels, combined, labels=[0, 1]).ravel()
    metrics = {
        'precision': precision_score(labels, combined, zero_division=0),
        'recall': recall_score(labels, combined, zero_division=0),
        'f1': f1_score(labels, combined, zero_division=0),
        'FP_count': int(best_fp),
        'roc_auc': roc_auc_score(labels, weighted_residual) if labels.sum() > 0 else float('nan'),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn),
        'threshold': best_thresh,
    }

    print("[6/6] Results:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

    visualize(attack_df.reset_index(drop=True), timestep_actuals,
                    timestep_preds, residuals, labels,
                    {'weighted': best_thresh}, metrics, config,
                    weighted_residual=weighted_residual)

    return metrics

if __name__ == '__main__':
    config = {
        #Data
        'normal_path': '../swat_a1_a2_normal_clean.csv',
        'attack_path': '../swat_a1_a2_attack_clean.csv',

        #Signals
        'cont_signals': ['FIT101', 'LIT101', 'LIT301'],
        'disc_signals': ['MV101', 'P101', 'P102'],

        #Windowing
        'cont_window': 900,
        'disc_window': 30,
        'window_skip': 29,

        #Model architecture
        'n_cont': 3,
        'n_disc': 3,
        'd_model': 80,
        'n_heads': 4,
        'num_layers_cont': 2,
        'num_layers_disc': 2,
        'dim_feedforward': 40,
        'dropout': 0.1,

        'k1': 0.191173,
        'k2': 0.471988,
        'k3': 0.471988,
        'plc_high_thresh': 0.962,
        'plc_low_thresh': 0.026,
        'p101_on_thres': 0.983,
        'p101_off_thresh': 0.138,
        'lit301_high_thresh': 0.937,
        'lit301_low_thresh': 0.047,

        'batch_size': 64,
        'min_signal_f1': 0.30,
        'model_path': 'models/v13_unconstrained.pt',
        'plot_save_path': 'plots/v13_unconstrained_withP102.png',
    }

    os.makedirs('plots', exist_ok=True)
    results = detect(config)
