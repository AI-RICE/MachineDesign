import importlib
import os

import numpy as np
import torch
from botorch.utils.transforms import normalize
from optimization_nominal import objective_current

from machine_design.config import load_config
from machine_design.designs import load_design
from machine_design.optimization import HacklGenerator_SixLambdas

torch.set_default_dtype(torch.float64)

config = load_config()
aedt_version = config["aedt_version"]
num_cores = config["num_cores"]

r_stator_end = 0.7
offset = 0.7 / 2
current_scale = 0.6  # according to PR79
i_max_3f = 2.0
i_max_5f = current_scale * i_max_3f
current_bounds = np.array([[-i_max_5f] * 2, [i_max_5f] * 2])
v_max = 510
f_oper = 30.0  # Hz, decrease f to ensure case 1/2/3 stay inside MTPA_0 at t_target=4.0Nm

module = importlib.import_module("motors.synrm_5f_60s")
Computation, Geometry = module.Computation, module.Geometry
geometry = Geometry()
current_n = 2  # case2, id1,iq1, id3=iq3=0
harmonics = [1, 3]

project_name = "SynRM_5f_nominal_30Hz_case2_zerotest"
design_name = "Design01"
path_data = os.path.join(os.getcwd(), "data")
os.makedirs(path_data, exist_ok=True)
file_name_aedt = f"{path_data}/{project_name}.aedt"

computation = Computation(geometry, f=f_oper)
design = load_design(file_name_aedt, project_name, design_name, aedt_version, geometry, computation)
generator = HacklGenerator_SixLambdas(design, r_stator_end, offset=offset)

bounds = torch.from_numpy(np.hstack([np.vstack(generator.bounds), current_bounds]))

# case1(3f) best feasible: loss=24.9, TorAvg=4.22, ripple=6.8%, V=378V
geom = [  # geometry
    7.3217,
    22.0889,
    34.1323,
    14.0900,
    25.4778,
    37.6019,
    0.2377,
    0.3429,
    0.4429,
    0.2880,
    0.3849,
    0.4631,
]

id1_3f, iq1_3f = 0.8659, 0.8404  # currents

X_raw = torch.tensor(geom + [id1_3f * current_scale, iq1_3f * current_scale], dtype=torch.float64)
X_norm = normalize(X_raw.unsqueeze(0), bounds)

objective_fallback = (40, 1.0, 40.0, 1000.0)

Y = objective_current(X_norm, design, generator, current_n, bounds, num_cores, harmonics, objective_fallback=objective_fallback)
loss, TorAvg, ripple, V_peak = -Y[0, 0].item(), Y[0, 1].item(), -Y[0, 2].item() * 100, Y[0, 3].item()

print(f"loss={loss:.3f}, TorAvg={TorAvg:.3f} Nm, ripple={ripple:.3f}%, V_peak={V_peak:.3f} V")
print("feasible for case2:", TorAvg >= 4.0 and ripple <= 10.0 and V_peak <= v_max)

design.close_project()
