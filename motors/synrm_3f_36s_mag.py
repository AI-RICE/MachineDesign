"""Anchor `synrm_3f_36s`: 3-phase synchronous reluctance machine, 36 stator slots."""

from machine_design.designs.rotor import Magnets
from motors.synrm_3f_36s import Computation as Computation3f36s
from motors.synrm_3f_36s import Geometry as Geometry3f36s
from motors.synrm_3f_36s import Rotor as Rotor3f36s

__all__ = ["Geometry", "Computation", "Rotor"]


class Rotor(Rotor3f36s):
    def create_magnets(self) -> None:
        self.magnets = Magnets(
            material="NdFeb",
            permeability=1.05,
            conductivity=0,
            density=7500,
            coercivity=900000,
            coercivity_dir=(1.0, 0.0, 0.0),
        )


class Geometry(Geometry3f36s):
    def create_rotor(self) -> None:
        self.rotor = Rotor()


class Computation(Computation3f36s):
    pass
