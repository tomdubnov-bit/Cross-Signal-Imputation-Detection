import os
from preprocessor import load_swat_p1, normalize, create_windows, SWaTDataset
from z2n_train import train_z2n


config = {
    'normal_path': '../swat_a1_a2_normal_clean.csv',
    'attack_path': '../swat_a1_a2_attack_clean.csv',

    'cont_signals': ['FIT101', 'LIT101', 'LIT301'],
    'disc_signals': ['MV101', 'P101', 'P102'],

    # Windowing
    'cont_window': 900,
    'disc_window': 30,
    'window_skip': 50,

    # Model architecture
    'n_cont': 3,
    'n_disc': 3,
    'd_model': 80,
    'n_heads': 4,
    'num_layers_cont': 2,
    'num_layers_disc': 2,
    'dim_feedforward': 40,
    'dropout': 0.1,

    'lr': 1e-4,
    'weight_decay': 1e-4,
    'batch_size': 32,
    'n_epochs': 50,

    #Lagrangian Constraint Params
    'mu_init': 0.1,
    'max_lagrangian_iters': 1,
    'k1': 0.191173, #inflow coeff
    'k2': 0.471988, #outflow coeff
    'k3': 0.471988,
    'plc_high_thresh': 0.962, #normalized 805mm
    'plc_low_thresh': 0.026, #normalized 495mm
    'p101_on_thres': 0.983,
    'p101_off_thresh': 0.138,
    'lit301_high_thresh': 0.937,
    'lit301_low_thresh': 0.047,

    'emd_weight_disc': 0.3,
    'save_model_path': 'models/v13_unconstrained.pt'
}

normal, attack = load_swat_p1(config['normal_path'], config['attack_path'])
normal, attack, stats = normalize(normal, attack)

train_samples = create_windows(normal,
                                 config['cont_signals'], config['disc_signals'],
                                 config['cont_window'], config['disc_window'],
                                 config['window_skip'])
test_samples = create_windows(attack,
                              config['cont_signals'], config['disc_signals'],
                              config['cont_window'], config['disc_window'],
                              config['window_skip'])

print(f"Train windows: {len(train_samples)}, Test windows: {len(test_samples)}")

train_dataset = SWaTDataset(train_samples)
test_dataset = SWaTDataset(test_samples)
os.makedirs(os.path.dirname(config['save_model_path']), exist_ok=True)
model = train_z2n(config, train_dataset, test_dataset)
