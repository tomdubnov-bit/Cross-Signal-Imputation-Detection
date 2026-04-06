import gurobipy as gp
from gurobipy import GRB
from multiprocessing import Pool
from functools import partial
import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = np.inf

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False

def mass_balance_violation(pred, inp, model):
    delta_level = pred[:, 1, :] - inp[:, 1, -pred.size(2):]
    expected_change = model.k1 * inp[:, 0, -pred.size(2):] - model.k2 * pred[:, 4, :] - model.k3 * pred[:, 5, :]
    return delta_level - expected_change

def actuator_sensor_violation(pred):
    mv_closed = 1.0 - pred[:, 3, :]
    flow = pred[:, 0, :]
    return mv_closed * flow

def bounds_violation(pred):
    lower = torch.relu(-pred[:, 1, :])
    upper = torch.relu(pred[:, 1, :] - 1.0)
    return lower + upper

def plc_transition_violation(pred, config):
    lit101 = pred[:, 1, :]
    mv101 = pred[:, 3, :]
    p101 = pred[:, 4, :]
    lit301 = pred[:, 2, :]

    mv101_high_violation = torch.relu(lit101 - config['plc_high_thresh']) * mv101
    mv101_low_violation = torch.relu(config['plc_low_thresh'] - lit101) * (1 - mv101)
    p101_high_violation = torch.relu(lit301 - config['lit301_high_thresh']) * p101
    p101_low_violation = torch.relu(config['lit301_low_thresh'] - lit301) * (1 - p101)

    return mv101_high_violation + mv101_low_violation + p101_high_violation + p101_low_violation

def compute_constraint_violations(pred, inp_cont, config, model):
    violations = []
    #violations.append(mass_balance_violation(pred, inp_cont, model))
    violations.append(plc_transition_violation(pred, config))
    return violations

def lagrangian_loss(mse_loss, violations, lambdas, mu):
    total = mse_loss
    for lam, g, in zip(lambdas, violations):
        g_mean = g.mean()
        total = total + lam * g_mean + (mu/2) * (g_mean ** 2)
    return total

def emd_loss(predicted, labels):
    pred_sorted, _ = torch.sort(predicted, dim=2)
    label_sorted, _ = torch.sort(labels, dim=2)
    return torch.mean(torch.abs(pred_sorted - label_sorted))

def constrained_train_epoch(model, train_loader, val_loader,
                            optimizer, scheduler, device,
                            lambdas, mu, config):
    criterion = nn.MSELoss()
    model.train()
    train_loss = 0
    train_count = 0

    for cont_inp, disc_inp, cont_out, disc_out in train_loader:
        cont_inp = cont_inp.float().to(device)
        disc_inp = disc_inp.float().to(device)
        cont_out = cont_out.float().to(device)
        disc_out = disc_out.float().to(device)

        optimizer.zero_grad()
        predicted = model(cont_inp, disc_inp)

        cont_labels = cont_out[:, :, -predicted.size(2):]
        labels = torch.cat([cont_labels, disc_out], dim=1)

        mse = criterion(predicted, labels)
        emd_disc = emd_loss(predicted[:, 3:, :], labels[:, 3:, :])

        combined_loss = mse + config['emd_weight_disc'] * emd_disc

        # violations = compute_constraint_violations(predicted, cont_inp, config, model)
        # loss = lagrangian_loss(combined_loss, violations, lambdas, mu)
        loss = combined_loss

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_count += 1
    
    val_loss = evaluate(model, val_loader, criterion, device)
    train_loss = train_loss / train_count
    print(f"Training Loss {train_loss:.6f} Validation Loss {val_loss:.6f}")
    scheduler.step(train_loss)
    return train_loss, val_loss

def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0
    total_count = 0
    with torch.no_grad():
        for cont_inp, disc_inp, cont_out, disc_out in data_loader:
            cont_inp = cont_inp.float().to(device)
            disc_inp = disc_inp.float().to(device)
            cont_out = cont_out.float().to(device)
            disc_out = disc_out.float().to(device)

            predicted = model(cont_inp, disc_inp)
            cont_labels = cont_out[:, :, -predicted.size(2):]
            labels = torch.cat([cont_labels, disc_out], dim=1)

            loss = criterion(predicted, labels)
            total_loss += loss.item()
            total_count += 1
    return total_loss / total_count if total_count > 0 else 0

def cem_correct_timestep(t, preds, config):
    model = gp.Model("cem")
    model.Params.LogToConsole = 0

    #Continuous variables
    fit = model.addVar(lb=0.0, name="FIT101")
    lit = model.addVar(lb=-GRB.INFINITY, name="LIT101")
    lit301 = model.addVar(lb=-GRB.INFINITY, name="LIT301")

    #Binary variables for discrete signals
    mv = model.addVar(vtype=GRB.BINARY, name="MV101")
    p1 = model.addVar(vtype=GRB.BINARY, name="P101")
    p2 = model.addVar(vtype=GRB.BINARY, name="P102")

    corrected = [fit, lit, lit301, mv, p1, p2]
    predicted = preds[t]

    #Constraint: Mass balance
    #if t>0:
    #    lit_prev = preds[t-1, 1]
    #    model.addConstr(
    #        lit - lit_prev == config['k1']*fit - config['k2']*p1 - config['k3']*p2,
    #        "mass_balance"
    #    )

    #Constraint: PLC transition logic
    if t>0:
        lit_level = preds[t-1, 1]
        lit301_level = preds[t-1, 2]
        if lit_level > config['plc_high_thresh']:
            model.addConstr(mv == 0, "plc_high")
        if lit_level < config['plc_low_thresh']:
            model.addConstr(mv == 1, "plc_low")
        if lit301_level > config['lit301_high_thresh']:
            model.addConstr(p1 == 0, "plc_p101_off")
        if lit301_level < config['lit301_low_thresh']:
            model.addConstr(p1 == 1, "plc_p101_on")

    #Objective: minimize L1 distance from transformer prediction
    abs_vars = []
    for i, (var, pred_val) in enumerate(zip(corrected, predicted)):
        abs_v = model.addVar(name=f"abs_{i}")
        model.addConstr(abs_v >= var - pred_val)
        model.addConstr(abs_v >= pred_val - var)
        abs_vars.append(abs_v)
    
    model.setObjective(gp.quicksum(abs_vars), GRB.MINIMIZE)
    model.optimize()

    if model.status == GRB.OPTIMAL:
        return np.array([v.X for v in corrected])
    else:
        return predicted

def _cem_worker(t, preds, config):
    return cem_correct_timestep(t, preds, config)

def apply_cem(timestep_preds, config, n_workers=8):
    corrected = np.copy(timestep_preds)
    n = len(timestep_preds)

    worker = partial(_cem_worker, preds=timestep_preds, config=config)
    with Pool(n_workers) as pool:
        results = pool.map(worker, range(n))

    for t, result in enumerate(results):
        corrected[t] = result
    return corrected