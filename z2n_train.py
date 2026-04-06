import torch
import torch.optim as optim
import numpy as np
import os
from torch.utils.data import DataLoader
from transformer import DualBranchTransformer
from utils import EarlyStopper, constrained_train_epoch

def train_z2n(config, train_dataset, test_dataset):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("Initialize model")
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

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)

    n_constraints = 1
    lambdas = [0.0] * n_constraints
    mu = config.get('mu_init', 1.0)

    for lag_iter in range(config.get('max_lagrangian_iters', 10)):
        print(f"\n=== Lagrangian Iteration {lag_iter} | mu={mu:.3f} | lambdas={[f'{l:.4f}' for l in lambdas]} ===")

        optimizer = optim.AdamW(model.parameters(),
                                 lr=config['lr'], weight_decay=config['weight_decay'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer)
        early_stopper = EarlyStopper(patience=5, min_delta=.0001)

        for epoch in range(config['n_epochs']):
            print(f"Epoch {epoch}")
            train_loss, val_loss = constrained_train_epoch(
                model, train_loader, test_loader,
                optimizer, scheduler, device,
                lambdas, mu, config
            )
            if early_stopper.early_stop(val_loss):
                print(f"Early stopping at epoch {epoch}")
                break

        avg_violations = estimate_violations(model, train_loader, device, config)
        print(f" Avg violations: {[f'{v:.6f}' for v in avg_violations]}")
        for i in range(n_constraints):
            lambdas[i] = lambdas[i] + mu * avg_violations[i]
        mu *= 1.5

    torch.save(model.state_dict(), config['save_model_path'])
    print(f"Model saved to {config['save_model_path']}")
    return model


def estimate_violations(model, data_loader, device, config):
    from utils import compute_constraint_violations
    model.eval()
    sums = None
    count = 0
    with torch.no_grad():
        for cont_inp, disc_inp, cont_out, disc_out in data_loader:
            cont_inp = cont_inp.float().to(device)
            disc_inp = disc_inp.float().to(device)

            predicted = model(cont_inp, disc_inp)
            violations = compute_constraint_violations(predicted, cont_inp, config, model)
            batch_means = [v.mean().item() for v in violations]
            if sums is None:
                sums = batch_means
            else:
                sums = [s + b for s, b in zip(sums, batch_means)]
            count += 1
    return [s / count for s in sums]
