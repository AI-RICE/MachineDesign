import numpy as np
import torch
from botorch.utils.transforms import unnormalize
from torch import Tensor

from machine_design.optimization import analyze_results, current_peak, joule_loss, objective_transform_current


def current_inequality_constraints(harmonics, i_max, bounds, current_n, n_points=720):
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    columns = [trig(h * theta) for h in harmonics for trig in (np.cos, lambda t: -np.sin(t))]
    a = torch.from_numpy(np.column_stack(columns))

    indices = torch.arange(bounds.shape[1] - current_n, bounds.shape[1])
    lb, ub = bounds[0, indices], bounds[1, indices]
    a_scaled, offset = a * (ub - lb), a @ lb
    return [c for row, off in zip(a_scaled, offset) for c in ((indices, row, float(-i_max - off)), (indices, -row, float(off - i_max)))]


def objective_current(Xs: Tensor, *args, **kwargs) -> Tensor:
    vals = [objective_single_current(X, *args, **kwargs) for X in Xs]
    return torch.stack(vals, dim=0)


def objective_single_current(X: Tensor, design, generator, current_n, bounds, num_cores, harmonics, **kwargs) -> Tensor:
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
        out = design.compute(*current, num_cores=num_cores)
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

    loss = joule_loss(current, design.geometry.winding.n_phases, design.computation.Rstat)
    f1, f2, f3, f4 = objective_transform_current(loss, TorAvg, TorRippleRms, V_peak, **kwargs)
    return torch.tensor([f1, f2, f3, f4])
