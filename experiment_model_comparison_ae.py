"""Deterministic CPU Autoencoder for the development model comparison."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.model_selection import train_test_split

from experiment_feature_scaling import _preprocessor
from preprocess import BASE_FEATURES


@dataclass(frozen=True)
class AESettings:
    """CPU reconstruction model and early stopping settings."""
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 10
    learning_rate: float = 0.001
    validation_fraction: float = 0.2


def _fit_network(x, settings, seed, validation=None, epochs=None):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    train = torch.as_tensor(x, dtype=torch.float32)
    val = torch.as_tensor(validation, dtype=torch.float32) if validation is not None else None
    d = train.shape[1]
    net = nn.Sequential(nn.Linear(d, 8), nn.ReLU(), nn.Linear(8, 4), nn.ReLU(),
                        nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, d))
    optimizer = torch.optim.Adam(net.parameters(), lr=settings.learning_rate)
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, stale = float("inf"), 0, 0
    history = []
    for epoch in range(1, (epochs if epochs is not None else settings.max_epochs) + 1):
        loss_sum = 0.0
        for positions in torch.randperm(len(train), generator=generator).split(settings.batch_size):
            batch = train[positions]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(batch), batch)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
        if val is not None:
            with torch.no_grad():
                value = float(nn.functional.mse_loss(net(val), val))
        else:
            value = None
        loss_mean = loss_sum / len(train)
        if not np.isfinite(loss_mean) or (value is not None and not np.isfinite(value)):
            raise ValueError("Autoencoder produced nonfinite training or validation loss")
        history.append((epoch, loss_mean, value))
        if value is not None:
            if value < best:
                best, best_epoch, stale = value, epoch, 0
            else:
                stale += 1
                if stale == settings.patience:
                    break
    return net, best_epoch, history


def fit_autoencoder(train, held, variant, seed, split_seed, settings=AESettings()):
    """Choose epochs inside training, refit all eligible training rows, then score held rows.

    Inputs contain process variables and Type only. The caller supplies the eligible
    training population. Raise ValueError for infeasible validation or nonfinite losses.
    Return per-feature squared errors, feature names, history, and timings.
    """
    import torch

    start = perf_counter()
    positions = np.arange(len(train))
    fit, validation = train_test_split(positions, test_size=settings.validation_fraction,
                                       random_state=split_seed)
    prep = _preprocessor(variant)
    fit_matrix = prep.fit_transform(train.iloc[fit][BASE_FEATURES])
    check_matrix = prep.transform(train.iloc[validation][BASE_FEATURES])
    _, best_epoch, early = _fit_network(fit_matrix, settings, seed, validation=check_matrix)

    final = _preprocessor(variant)
    fitted = final.fit_transform(train[BASE_FEATURES])
    network, _, refit = _fit_network(fitted, settings, seed, epochs=best_epoch)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    evaluated = final.transform(held[BASE_FEATURES]).astype(np.float32)
    with torch.no_grad():
        predicted = network(torch.from_numpy(evaluated)).numpy()
    errors = np.square(evaluated.astype(np.float64) - predicted.astype(np.float64))
    if not np.isfinite(errors).all():
        raise ValueError("Autoencoder produced nonfinite held-out errors")
    history = [dict(phase=phase, epoch=epoch, mse=mse, validation_mse=val,
                    best_epoch=best_epoch, train_rows=rows, validation_rows=n_val)
               for phase, entries, rows, n_val in (
                   ("early_stop", early, len(fit), len(validation)),
                   ("refit", refit, len(train), 0))
               for epoch, mse, val in entries]
    names = final.named_steps["columns"].get_feature_names_out()
    return errors, names, history, fit_seconds, perf_counter() - start


def contribution_ratios(errors):
    """Normalize squared errors within each observation, assigning zeros for exact matches."""
    total = errors.sum(axis=1, keepdims=True)
    return np.divide(errors, total, out=np.zeros_like(errors), where=total != 0)
