"""Anchor `synrm_3f_36s`: 3-phase synchronous reluctance machine, 36 stator slots."""

import numpy as np
from ansys.aedt.core import Maxwell2d
from ansys.aedt.core.modeler.modeler_2d import Modeler2D

from machine_design.designs.computation import ComputationBase
from machine_design.designs.geometry import GeometryBase
from machine_design.designs.rotor import RotorBase
from machine_design.designs.stator import StatorBase
from machine_design.designs.winding import WindingBase
from machine_design.generic.transforms import to_dq, voltage_from_flux, voltage_phases_from_flux


class Rotor(RotorBase):
    def set_rotor_params(self):
        self.rotor_params = {
            "Airgap": "0.225mm",
            "RotorDiaGap": "StatorDiaGap-2*Airgap",
            "RotorDiaYoke": "25mm",
            "RotorPoles": "4",
        }

    def set_rot_points(self):
        self.rot_points = [
            ["RotorDiaYoke/2*cos(360deg/SymmetryFactor)", "RotorDiaYoke/2*sin(360deg/SymmetryFactor)", "0mm"],
            ["RotorDiaYoke/2*cos(360deg/(2*SymmetryFactor))", "RotorDiaYoke/2*sin(360deg/(2*SymmetryFactor))", "0mm"],
            ["RotorDiaYoke/2", "0mm", "0mm"],
            ["RotorDiaGap/2", "0mm", "0mm"],
            ["(RotorDiaGap/2)*cos(360deg/(2*SymmetryFactor))", "(RotorDiaGap/2)*sin(360deg/(2*SymmetryFactor))", "0mm"],
            ["(RotorDiaGap/2)*cos(360deg/SymmetryFactor)", "(RotorDiaGap/2)*sin(360deg/SymmetryFactor)", "0mm"],
        ]


class Stator(StatorBase):
    def set_slot_params(self):
        self.slot_params = {
            "StatorDiaGap": "79mm",
            "StatorDiaYoke": "125mm",
            "StatorSlots": "36",
            "StatorSlotType": "3",
            "StatorSkew": "0deg",
            "StatorHs0": "0.95mm",
            "StatorHs1": "0.31mm",
            "StatorHs2": "8.24mm",
            "StatorBs0": "2.2mm",
            "StatorBs1": "3.37mm",
            "StatorBs2": "4.8mm",
            "StatorRs": "1.5mm",
            "SetAngle": "10deg",
        }

    def set_udp_par_list_stator(self):
        self.udp_par_list_stator = [
            ["DiaGap", "StatorDiaGap"],
            ["DiaYoke", "StatorDiaYoke"],
            ["Length", "0mm"],
            ["Skew", "StatorSkew"],
            ["Slots", "StatorSlots"],
            ["SlotType", "StatorSlotType"],
            ["Hs0", "StatorHs0"],
            ["Hs01", "0mm"],
            ["Hs1", "StatorHs1"],
            ["Hs2", "StatorHs2"],
            ["Bs0", "StatorBs0"],
            ["Bs1", "StatorBs1"],
            ["Bs2", "StatorBs2"],
            ["Rs", "StatorRs"],
            ["FilletType", "0"],
            ["HalfSlot", "0"],
            ["SegAngle", "0deg"],
            ["LenRegion", "0mm"],
            ["InfoCore", "0"],
        ]

    def build_stator_core(self, m2d: Maxwell2d):
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        stator_id = modeler.create_udp(
            dll="RMxprt/SlotCore.dll",
            parameters=self.udp_par_list_stator,
            library="syslib",
            name="Stator",
            # SolveInside="True",
        )
        stator_id.material_name = self.geometry.Fe

        return stator_id


class Winding(WindingBase):
    def set_winds_params(self):
        self.n_phases = 3
        self.wind_params = {
            "WindingLayers": "1",
            "WindingParallelPaths": "1",
            "WindingCoilPitch": "9",  # coil pitch in slots
            "WindingSlotLiner": "0.3mm",
            "WindingSpaceLayers": "0.2mm",
            "WindingNc": "68/WindingLayers",  # turns per coil
        }

    def build_stator_coils(self, m2d: Maxwell2d):
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        id_coils = []
        for i_layer in range(int(self.wind_params["WindingLayers"])):
            coil_id = modeler.create_rectangle(
                origin=[f"StatorDiaGap/2+StatorHs0+StatorHs1+WindingSlotLiner+{i_layer}*((StatorHs2+StatorRs/2-2*WindingSlotLiner-(WindingLayers-1)*WindingSpaceLayers)/WindingLayers+WindingSpaceLayers)", "-(StatorBs1/2-WindingSlotLiner)", 0],
                sizes=["(StatorHs2+StatorRs/2-2*WindingSlotLiner-(WindingLayers-1)*WindingSpaceLayers)/WindingLayers", "StatorBs1-2*WindingSlotLiner", 0],
                name=f"Coil{i_layer}",
                material="copper",
            )

            modeler.rotate(assignment=coil_id, axis="Z", angle="360deg/StatorSlots/2")
            coil_id.duplicate_around_axis(axis="Z", angle="360deg/StatorSlots", clones="StatorSlots/RotorPoles", create_new_objects=True)
            id_coils += modeler.get_objects_w_string(string_name=f"Coil{i_layer}", case_sensitive=True)

        return id_coils


class Geometry(GeometryBase):
    def set_iron(self):
        self.Fe = "Cogent Power - M350-50A, B-H at 50Hz"

    def set_stator(self):
        self.stator = Stator(self)

    def set_winding(self):
        self.winding = Winding(self)

    def set_mod_params(self):
        self.mod_params = {
            "StackLength": "85mm",
            "ModelLength": "85mm",
            "SymmetryFactor": "RotorPoles",
        }

    def set_rotor(self):
        self.rotor = Rotor(self)

    def build_stator(self, m2d: Maxwell2d) -> None:
        self._push_stator_variables(m2d)
        shaft_id, region_id, band_id = self._build_vacuum_regions(m2d)
        self._assign_rotor_motion(m2d)
        stator_id = self.stator.build_stator_core(m2d)
        id_coils = self.winding.build_stator_coils(m2d)
        self._split_for_symmetry(m2d, [stator_id, shaft_id, region_id, band_id])
        self._assign_boundary_conditions(m2d)
        self._assign_stator_mesh(m2d, stator_id, id_coils)

        # core loss
        m2d.set_core_losses("Stator", core_loss_on_field=False)

        self.stator.stator_id = stator_id
        self.shaft_id = shaft_id
        self.region_id = region_id
        self.band_id = band_id
        self.winding.id_coils = id_coils

    def _assign_rotor_motion(self, m2d: Maxwell2d) -> None:
        m2d.assign_rotate_motion(
            assignment="Band",
            coordinate_system="Global",
            axis="Z",
            positive_movement=True,
            start_position="InitPos",
            angular_velocity="RotSpeed",
            has_rotation_limits=False,
        )

    def _assign_stator_mesh(self, m2d: Maxwell2d, stator_id, id_coils) -> None:
        m2d.mesh.assign_length_mesh(
            assignment=id_coils,
            inside_selection=True,
            maximum_length=3,
            maximum_elements=None,
            name="coils",
        )
        m2d.mesh.assign_length_mesh(
            assignment=stator_id,
            inside_selection=True,
            maximum_length=3,
            maximum_elements=None,
            name="stator",
        )


class Computation(ComputationBase):
    def set_oper_params(self):
        f = self.f  # [Hz]
        RotSpeed = 60 * f / self.geometry.rotor.PolePairs  # [rpm]
        w = 2 * np.pi * f
        self.Rstat = 11.4
        self.Lew = 0.0
        self.w = w
        self.oper_params = {
            "Id": "0.0A",
            "Iq": "0.0A",
            "epsI": "atan2(Iq,Id)",  # current angle
            "Im": "sqrt(Id^2+Iq^2)",
            "w": f"{w}Hz",
            "RotSpeed": f"{RotSpeed}rpm",
            "Nper": "1/6",  # number of included periods
            "PointPer": "101",  # number of time points per period
        }
        self.set_initpos()

    def assign_stator_coils(self, m2d: Maxwell2d) -> None:
        # Excitations
        m = self.geometry.winding.n_phases
        phase_currents = [f"Im * cos(w*Time-{360 * k / m}deg+epsI)" for k in range(m)]
        self.assign_phase_windings(m2d, phase_currents)

    def inductance_computation(self, m2d: Maxwell2d) -> None:
        m2d.change_inductance_computation(compute_transient_inductance=True, incremental_matrix=False)

    def set_variables(self, m2d: Maxwell2d, Id, Iq):
        self.Id, self.Iq = Id, Iq
        m2d.variable_manager["Id"] = f"{Id}A"
        m2d.variable_manager["Iq"] = f"{Iq}A"

    def extract_results(self, solutions):
        # SI units
        # Ansys raw field vars: Moving1.Position, Moving1.Torque, flux_phases, vind_phases, current_phases, L_raw
        # Computed with Python: theta_el, Flux_d/q, I_d/q, V_d/q, L_d/q, Irms
        position = self.extract_expression(solutions, "Moving1.Position")
        torque = self.extract_expression(solutions, "Moving1.Torque")

        theta_el = (position - np.deg2rad(self.InitPos)) * self.geometry.rotor.PolePairs

        flux_phases, _, current_phases, L_raw = self.extract_phase_results(solutions)

        Flux_d, Flux_q = to_dq(flux_phases, theta_el, harmonic=1)
        I_d, I_q = to_dq(current_phases, theta_el, harmonic=1)

        V_d, V_q = voltage_from_flux(Flux_d, Flux_q, theta_el, self.Id, self.Iq, self.Rstat, self.w, harmonic=1, Lew=self.Lew)
        # V_d/V_q are one sample shorter than other fields since it drops t=0.

        V_phases = voltage_phases_from_flux(flux_phases, current_phases, theta_el, self.Rstat, self.w, self.Lew)

        L_d_row = np.zeros((len(position), self.geometry.winding.n_phases))
        L_q_row = np.zeros((len(position), self.geometry.winding.n_phases))
        for i, L_row in enumerate(L_raw):
            L_d_row[:, i], L_q_row[:, i] = (v * m for v, m in zip(to_dq(L_row, theta_el, harmonic=1), (self.geometry.winding.n_phases / 2, -self.geometry.winding.n_phases / 2)))

        L_d, _ = to_dq(L_d_row, theta_el, harmonic=1)
        _, L_q_raw = to_dq(L_q_row, theta_el, harmonic=1)
        L_q = -L_q_raw

        Irms = np.sqrt(I_d**2 + I_q**2) / np.sqrt(2)

        out = {
            "V_d": V_d,
            "V_q": V_q,
            "Flux_d": Flux_d,
            "Flux_q": Flux_q,
            "I_d": I_d,
            "I_q": I_q,
            "L_d": L_d,
            "L_q": L_q,
            "Irms": Irms,
            "theta_el": theta_el,
            "Moving1.Torque": torque,
            "V_phases": V_phases,
            "I_phases": current_phases,
        }

        return out
