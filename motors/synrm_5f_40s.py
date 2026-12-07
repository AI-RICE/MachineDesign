"""Anchor `synrm_5f_40s`: 5-phase synchronous reluctance machine, 40 stator slots.

Derives from `synrm_3f_36s`, overriding only the slotting and winding it needs for five
phases. Excitation is dq1 + dq3.
"""

import numpy as np
from ansys.aedt.core import Maxwell2d
from ansys.aedt.core.visualization.post.solution_data import SolutionData

from machine_design.designs.computation import ComputationBase
from machine_design.generic.transforms import electrical_angle, inductance_rows_to_dq, to_dq, voltage_from_flux, voltage_phases_from_flux

from .synrm_3f_36s import Geometry as BaseGeometry
from .synrm_3f_36s import Stator as BaseStator
from .synrm_3f_36s import Winding as BaseWinding


class Stator(BaseStator):
    def set_params(self) -> None:
        super().set_params()
        self.params["StatorSlots"] = "40"
        self.params["StatorBs1"] = "3.0mm"
        self.params["StatorBs2"] = "4.3mm"


class Winding(BaseWinding):
    n_phases = 5

    def set_params(self) -> None:
        super().set_params()
        self.params["WindingNc"] = "113/WindingLayers"


class Geometry(BaseGeometry):
    def create_stator(self) -> None:
        self.stator = Stator()

    def create_winding(self) -> None:
        self.winding = Winding()


class Computation(ComputationBase):
    def set_oper_params(self) -> None:
        self.RotSign = 1
        self.Rstat = 19.0
        self.Lew = 0.0
        self.oper_params = {
            "Id1": "0.0A",
            "Iq1": "0.0A",
            "Id3": "0.0A",
            "Iq3": "0.0A",
            "epsI1": "atan2(Iq1,Id1)",  # current angle, 1st harmonic
            "epsI3": "atan2(Iq3,Id3)",  # current angle, 1st harmonic
            "Im1": "sqrt(Id1^2+Iq1^2)",
            "Im3": "sqrt(Id3^2+Iq3^2)",
            "Nper": "1/10",  # number of included periods
        }
        self.set_common_oper_params()

    def assign_stator_coils(self, m2d: Maxwell2d) -> None:
        # Excitations
        m = self.geometry.winding.n_phases
        phase_currents = [f"Im1 * cos(w*Time-{360 * k / m}deg+epsI1-pi)+Im3*cos(3*(w*Time-{360 * k / m}deg)+epsI3-pi)" for k in range(m)]
        self.assign_phase_windings(m2d, phase_currents)

    def inductance_computation(self, m2d: Maxwell2d) -> None:
        m2d.change_inductance_computation(compute_transient_inductance=True, incremental_matrix=True)

    def set_variables(self, m2d: Maxwell2d, Id1: float, Iq1: float, Id3: float, Iq3: float) -> None:
        self.Id1, self.Iq1, self.Id3, self.Iq3 = Id1, Iq1, Id3, Iq3
        m2d.variable_manager["Id1"] = f"{Id1}A"
        m2d.variable_manager["Iq1"] = f"{Iq1}A"
        m2d.variable_manager["Id3"] = f"{Id3}A"
        m2d.variable_manager["Iq3"] = f"{Iq3}A"

    def extract_results(self, solutions: SolutionData) -> dict[str, np.ndarray]:
        # SI units
        # Ansys raw field vars: Moving1.Position, Moving1.Torque, flux_phases, vind_phases, current_phases, L_raw
        # Computed with Python: theta_el, Flux_d1/q1/d3/q3, I_d1/q1/d3/q3, V_d1/q1/d3/q3, L_d1/q1/d3/q3, Flux_e_d1/q1/d3/q3
        position = self.extract_expression(solutions, "Moving1.Position")
        torque = self.extract_expression(solutions, "Moving1.Torque")

        theta_el = electrical_angle(position, np.deg2rad(self.InitPos), self.geometry.rotor.pole_pairs, self.RotSign, degrees=False)

        flux_phases, _, current_phases, L_raw = self.extract_phase_results(solutions)

        Flux_d1, Flux_q1 = to_dq(flux_phases, theta_el, harmonic=1)
        Flux_d3, Flux_q3 = to_dq(flux_phases, theta_el, harmonic=3)

        I_d1, I_q1 = to_dq(current_phases, theta_el, harmonic=1)
        I_d3, I_q3 = to_dq(current_phases, theta_el, harmonic=3)

        V_d1, V_q1 = voltage_from_flux(Flux_d1, Flux_q1, theta_el, self.Id1, self.Iq1, self.Rstat, self.w, harmonic=1, Lew=self.Lew)
        V_d3, V_q3 = voltage_from_flux(Flux_d3, Flux_q3, theta_el, self.Id3, self.Iq3, self.Rstat, self.w, harmonic=3, Lew=self.Lew)

        V_phases = voltage_phases_from_flux(flux_phases, current_phases, theta_el, self.Rstat, self.w, self.Lew)

        L_d1_row, L_q1_row = inductance_rows_to_dq(L_raw, theta_el, harmonic=1, n_phases=self.geometry.winding.n_phases)
        L_d3_row, L_q3_row = inductance_rows_to_dq(L_raw, theta_el, harmonic=3, n_phases=self.geometry.winding.n_phases)

        Ld1, Ld1q1 = to_dq(L_d1_row, theta_el, harmonic=1)
        Lq1d1, Lq1 = to_dq(L_q1_row, theta_el, harmonic=1)
        Ld1d3, Ld1q3 = to_dq(L_d1_row, theta_el, harmonic=3)
        Lq1d3, Lq1q3 = to_dq(L_q1_row, theta_el, harmonic=3)
        Ld3d1, Ld3q1 = to_dq(L_d3_row, theta_el, harmonic=1)
        Lq3d1, Lq3q1 = to_dq(L_q3_row, theta_el, harmonic=1)
        Ld3, Ld3q3 = to_dq(L_d3_row, theta_el, harmonic=3)
        Lq3d3, Lq3 = to_dq(L_q3_row, theta_el, harmonic=3)

        Flux_e_d1 = Flux_d1 - (Ld1 * I_d1 + Ld1q1 * I_q1 + Ld1d3 * I_d3 + Ld1q3 * I_q3)
        Flux_e_q1 = Flux_q1 - (Lq1d1 * I_d1 + Lq1 * I_q1 + Lq1d3 * I_d3 + Lq1q3 * I_q3)
        Flux_e_d3 = Flux_d3 - (Ld3d1 * I_d1 + Ld3q1 * I_q1 + Ld3 * I_d3 + Ld3q3 * I_q3)
        Flux_e_q3 = Flux_q3 - (Lq3d1 * I_d1 + Lq3q1 * I_q1 + Lq3d3 * I_d3 + Lq3 * I_q3)

        # Torque_dq = self.geometry.winding.n_phases / 2 * self.geometry.rotor.pole_pairs * ((Flux_d1 * I_q1 - Flux_q1 * I_d1) + 3 * (Flux_d3 * I_q3 - Flux_q3 * I_d3))

        out = {
            "V_d1": V_d1,
            "V_q1": V_q1,
            "V_d3": V_d3,
            "V_q3": V_q3,
            "Flux_d1": Flux_d1,
            "Flux_q1": Flux_q1,
            "Flux_d3": Flux_d3,
            "Flux_q3": Flux_q3,
            "I_d1": I_d1,
            "I_q1": I_q1,
            "I_d3": I_d3,
            "I_q3": I_q3,
            "Ld1": Ld1,
            "Ld1q1": Ld1q1,
            "Lq1": Lq1,
            "Ld1d3": Ld1d3,
            "Ld1q3": Ld1q3,
            "Lq1d3": Lq1d3,
            "Lq1q3": Lq1q3,
            "Ld3": Ld3,
            "Ld3q3": Ld3q3,
            "Lq3": Lq3,
            "Flux_e_d1": Flux_e_d1,
            "Flux_e_q1": Flux_e_q1,
            "Flux_e_d3": Flux_e_d3,
            "Flux_e_q3": Flux_e_q3,
            "theta_el": theta_el,
            "Moving1.Torque": torque,
            "V_phases": V_phases,
            "I_phases": current_phases,
        }

        return out
