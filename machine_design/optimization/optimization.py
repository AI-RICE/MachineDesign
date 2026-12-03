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


def objective_single(X: Tensor, design, generator, bounds, NUM_CORES, **kwargs) -> Tensor:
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
        Tor = design.compute(NUM_CORES=NUM_CORES)
        TorAvg, _, TorRippleRms = analyze_results(Tor)
    except Exception:
        TorAvg, TorRippleRms = np.nan, np.nan

    # Delete the rotor
    design.delete_rotor()

    f1, f2 = objective_transform(TorAvg, TorRippleRms, **kwargs)
    return torch.tensor([f1, f2])


def init_points(root, method):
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
        Y = objective_transform(r["T"], r["ripple"])

        Xs.append(torch.Tensor(X))
        Ys.append(torch.Tensor(Y))

    return torch.stack(Xs), torch.stack(Ys)


def current_peak(current, harmonics, n_points=720):  # h(theta)*i_s
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    waveform = np.zeros_like(theta)
    for k, h in enumerate(harmonics):
        d, q = current[2 * k], current[2 * k + 1]
        waveform += d * np.cos(h * theta) - q * np.sin(h * theta)
    return np.max(np.abs(waveform))


def current_inequality_constraints(harmonics, i_max, bounds, current_n, n_points=720):
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    columns = [trig(h * theta) for h in harmonics for trig in (np.cos, lambda t: -np.sin(t))]
    a = torch.from_numpy(np.column_stack(columns))

    indices = torch.arange(bounds.shape[1] - current_n, bounds.shape[1])
    lb, ub = bounds[0, indices], bounds[1, indices]
    a_scaled, offset = a * (ub - lb), a @ lb
    return [c for row, off in zip(a_scaled, offset) for c in ((indices, row, float(-i_max - off)), (indices, -row, float(off - i_max)))]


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


def objective_current(Xs: Tensor, *args, **kwargs) -> Tensor:
    vals = [objective_single_current(X, *args, **kwargs) for X in Xs]
    return torch.stack(vals, dim=0)


def objective_single_current(X: Tensor, design, generator, current_n, bounds, NUM_CORES, harmonics, **kwargs) -> Tensor:
    # current_n means number of current, 3f is 2, 5f is 4
    X = unnormalize(X, bounds)
    barrier_X, current_X = X[:-current_n], X[-current_n:]
    current = np.zeros(2 * len(harmonics))
    current[:current_n] = current_X.numpy()

    params = generator.X_to_params(barrier_X.numpy())

    generator.set_parameters(params)
    barriers = generator.generate_barriers()
    barriers = generator.split_barriers(barriers)

    design.add_rotor()

    for barrier in barriers:
        design.add_rotor_barrier(barrier)

    # Compute the torque and peak voltage
    try:
        out = design.compute(*current, NUM_CORES=NUM_CORES)
        TorAvg, _, TorRippleRms = analyze_results(out["Moving1.Torque"])
        if len(harmonics) == 1:
            V_components = np.array([np.mean(out["V_d"]), np.mean(out["V_q"])])
        else:
            V_components = np.array([np.mean(out["V_d1"]), np.mean(out["V_q1"]), np.mean(out["V_d3"]), np.mean(out["V_q3"])])
        V_peak = current_peak(V_components, harmonics)
    except Exception:
        TorAvg, TorRippleRms, V_peak = np.nan, np.nan, np.nan

    # Delete the rotor
    design.delete_rotor()

    loss = joule_loss(current, design.geometry.n_phases, design.computation.Rstat)
    f1, f2, f3, f4 = objective_transform_current(loss, TorAvg, TorRippleRms, V_peak, **kwargs)
    return torch.tensor([f1, f2, f3, f4])


def init_points_current(root, method):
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
        Y = objective_transform_current(r["loss"], r["T"], r["ripple"], r["voltage"])

        Xs.append(torch.Tensor(X))
        Ys.append(torch.Tensor(Y))

    return torch.stack(Xs), torch.stack(Ys)
