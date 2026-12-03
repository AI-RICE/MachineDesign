"""Anchor `synrm_3f_36s`: 3-phase synchronous reluctance machine, 36 stator slots."""

from ansys.aedt.core import Maxwell2d

from machine_design.designs.rotor import Magnets
from motors.synrm_3f_36s import Computation as Computation3f36s
from motors.synrm_3f_36s import Geometry as Geometry3f36s
from motors.synrm_3f_36s import Rotor as Rotor3f36s

__all__ = ["Geometry", "Computation", "Rotor"]


class Rotor(Rotor3f36s):
    def create_magnets(self) -> None:
        props = dict(permeability=1.05, conductivity=0, density=7500, coercivity=900000, coercivity_dir=(1.0, 0.0, 0.0))
        self.magnets = Magnets(material="NdFeb", props=props)


class Geometry(Geometry3f36s):
    def create_rotor(self):
        self.rotor = Rotor()

    def build_model(self, m2d: Maxwell2d) -> None:
        super().build_model(m2d)
        magnets = self.rotor.magnets
        assert magnets is not None
        self._create_material(m2d, magnets.material, **magnets.props)


class Computation(Computation3f36s):
    pass
