import pickle
from collections.abc import Iterable

import numpy as np
import pandas as pd
import torch
from botorch.utils.transforms import unnormalize
from torch import Tensor

from .geometry import analyze_results


def objective_transform(TorAvg, TorRippleRms, objective_fallback=None):
    if pd.isnull(TorAvg):
        if objective_fallback is None:
            raise ValueError("At least one of TorAvg and objective_fallback must be non-null.")
        torque_fallback, ripple_fallback = objective_fallback
        return objective_transform(torque_fallback, ripple_fallback)
    else:
        return TorAvg, -TorRippleRms / 100


def objective(Xs: Tensor, *args, **kwargs) -> Tensor:
    vals = [objective_single(X, *args, **kwargs) for X in Xs]
    return torch.stack(vals, dim=0)


def objective_single(X: Tensor, design, generator, bounds, num_cores, current_setpoint: tuple[float, ...], **kwargs) -> Tensor:
    X = unnormalize(X, bounds)
    params = generator.X_to_params(X.numpy())

    generator.set_parameters(params)
    barriers = generator.generate_barriers()
    barriers = generator.split_barriers(barriers)

    design.add_rotor()

    for barrier in barriers:
        design.add_rotor_barrier(barrier)

    # Compute the torque
    try:
        outputs = design.compute(*current_setpoint, num_cores=num_cores)
        TorAvg, _, TorRippleRms = analyze_results(outputs["Moving1.Torque"])
    except Exception:
        TorAvg, TorRippleRms = np.nan, np.nan

    # Delete the rotor
    design.delete_rotor()

    f1, f2 = objective_transform(TorAvg, TorRippleRms, **kwargs)
    return torch.tensor([f1, f2])


def _init_points(root, method, y_fn):
    results = pd.read_csv(f"{root}/metadata.csv")
    results = results[~results["T"].isnull()]
    results = results[results["method"] == method]
    results["path"] = [f"{root}/design_{row['method']}_{row['design']}.pkl" for _, row in results.iterrows()]

    Xs, Ys = [], []
    for _, r in results.iterrows():
        with open(r["path"], "rb") as f:
            params = pickle.load(f)

        X = []
        for x in params:
            if isinstance(x, Iterable):
                for y in x:
                    X.append(y)
            else:
                X.append(x)
        Y = y_fn(r)

        Xs.append(torch.Tensor(X))
        Ys.append(torch.Tensor(Y))

    return torch.stack(Xs), torch.stack(Ys)


def init_points(root, method):
    return _init_points(root, method, lambda r: objective_transform(r["T"], r["ripple"]))


def init_points_current(root, method):  # with _current means for geometry+currents optimization
    return _init_points(root, method, lambda r: objective_transform_current(r["loss"], r["T"], r["ripple"], r["voltage"]))


def current_peak(current, harmonics, n_points=720):  # h(theta)*i_s
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    waveform = np.zeros_like(theta)
    for k, h in enumerate(harmonics):
        d, q = current[2 * k], current[2 * k + 1]
        waveform += d * np.cos(h * theta) - q * np.sin(h * theta)
    return np.max(np.abs(waveform))


def joule_loss(current, n_phases, Rstat):
    return (n_phases / 2) * Rstat * float(np.sum(np.asarray(current) ** 2))


def objective_transform_current(loss, TorAvg, TorRippleRms, V_peak=np.nan, objective_fallback=None):
    if pd.isnull(TorAvg):
        if objective_fallback is None:
            raise ValueError("At least one of TorAvg and objective_fallback must be non-null.")
        loss_fallback, torque_fallback, ripple_fallback, voltage_fallback = objective_fallback
        return objective_transform_current(loss_fallback, torque_fallback, ripple_fallback, voltage_fallback)
    else:
        return -loss, TorAvg, -TorRippleRms / 100, V_peak
