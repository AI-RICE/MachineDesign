from abc import ABC, abstractmethod

import numpy as np
from ansys.aedt.core import Maxwell2d
from ansys.aedt.core.modeler.modeler_2d import Modeler2D

from .params import DEFAULT_IRON, RotorParams, check_required_params
from .units import mm_to_float


class RotorBase(ABC):
    params: RotorParams
    iron: str = DEFAULT_IRON
    rot_points: list
    magnets: "Magnets | None"

    def __init__(self) -> None:
        self.obj = None
        self.set_params()
        check_required_params(self.params, RotorParams.__required_keys__, self)
        self.set_rot_points()
        self.create_magnets()

    @abstractmethod
    def set_params(self) -> None: ...

    def set_rot_points(self) -> None:
        self.rot_points = [
            ["RotorDiaYoke/2*cos(360deg/SymmetryFactor)", "RotorDiaYoke/2*sin(360deg/SymmetryFactor)", "0mm"],
            ["RotorDiaYoke/2*cos(360deg/(2*SymmetryFactor))", "RotorDiaYoke/2*sin(360deg/(2*SymmetryFactor))", "0mm"],
            ["RotorDiaYoke/2", "0mm", "0mm"],
            ["RotorDiaGap/2", "0mm", "0mm"],
            ["(RotorDiaGap/2)*cos(360deg/(2*SymmetryFactor))", "(RotorDiaGap/2)*sin(360deg/(2*SymmetryFactor))", "0mm"],
            ["(RotorDiaGap/2)*cos(360deg/SymmetryFactor)", "(RotorDiaGap/2)*sin(360deg/SymmetryFactor)", "0mm"],
        ]

    def create_magnets(self) -> None:
        self.magnets = None

    @property
    def pole_pairs(self) -> int:
        return int(self.params["RotorPoles"]) // 2

    @property
    def r_min(self) -> float:
        return mm_to_float(self.params["RotorDiaYoke"]) / 2

    @property
    def r_max(self) -> float:
        return mm_to_float(self.params["RotorDiaGap"]) / 2

    def build(self, m2d: Maxwell2d) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        obj = modeler.create_polyline(points=self.rot_points, segment_type=["Arc", "Line", "Arc"], cover_surface=True, name="Rotor")
        self.obj = obj
        obj.material_name = self.iron

    def add_barrier(self, m2d: Maxwell2d, barrier_points: np.ndarray, segment_type: str | list[str] | None = None) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        # Round it for Ansys
        barrier_points = np.round(barrier_points, 6)

        # Potentially add the z axis
        if barrier_points.shape[1] == 2:
            barrier_points = np.hstack((barrier_points, np.zeros((len(barrier_points), 1))))

        # Convert them into a string format and interpolate
        points_str = [[str(y) for y in x] for x in barrier_points]
        barrier = modeler.create_polyline(points=points_str, segment_type=segment_type, cover_surface=True, name="Barrier")

        # Remove the barrier
        self.obj.subtract(barrier)
        modeler.delete(barrier)

    def add_magnet(self, m2d: Maxwell2d, magnet_points: np.ndarray | list[np.ndarray], segment_type: str | list[str] | None = None) -> None:
        magnets = self.magnets
        assert magnets is not None, f"{type(self).__name__} has no magnets"
        magnets.add(m2d, magnet_points, segment_type=segment_type)

    def delete(self, m2d: Maxwell2d) -> None:
        assert isinstance(m2d.modeler, Modeler2D)
        m2d.modeler.delete(self.obj)
        self.obj = None
        if self.magnets is not None:
            self.magnets.delete(m2d)


class Magnets:
    def __init__(
        self,
        material: str,
        permeability: float | None = None,
        conductivity: float | None = None,
        density: float | None = None,
        coercivity: float | None = None,
        coercivity_dir: tuple[float, float, float] = (1.0, 0.0, 0.0),
    ) -> None:
        self.material = material
        self.permeability = permeability
        self.conductivity = conductivity
        self.density = density
        self.coercivity = coercivity
        self.coercivity_dir = coercivity_dir
        self.objects = []
        self.coordinate_systems = []

    def create_material(self, m2d: Maxwell2d) -> None:
        if m2d.materials.checkifmaterialexists(self.material):
            return

        props = [self.permeability, self.conductivity, self.density, self.coercivity]
        if any(value is None for value in props):
            raise ValueError(f"Material {self.material} does not exist, give all of permeability, conductivity, density and coercivity")

        mat = m2d.materials.add_material(self.material)
        mat.permeability = self.permeability
        mat.conductivity = self.conductivity
        mat.mass_density = self.density
        mat.set_magnetic_coercivity(value=self.coercivity, x=self.coercivity_dir[0], y=self.coercivity_dir[1], z=self.coercivity_dir[2])

    def add(self, m2d: Maxwell2d, magnet_points: np.ndarray | list[np.ndarray], segment_type: str | list[str] | None = None) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        if isinstance(magnet_points, (list, tuple)):
            magnet_points = np.concatenate([np.asarray(m) for m in magnet_points], axis=0)

        magnet_points = np.round(np.asarray(magnet_points), 6)

        center = magnet_points[:, :2].mean(axis=0)
        if np.linalg.norm(center) < 1e-10:
            return
        cs_angle_deg = np.degrees(np.arctan2(center[1], center[0]))

        if magnet_points.shape[1] == 2:
            magnet_points = np.hstack((magnet_points, np.zeros((len(magnet_points), 1))))

        self.create_material(m2d)

        points_str = [[str(y) for y in x] for x in magnet_points]
        magnet = modeler.create_polyline(points=points_str, segment_type=segment_type, close_surface=True, cover_surface=True, name="Magnet")
        self.objects.append(magnet)

        self.assign_cs(m2d, magnet, cs_angle_deg)
        magnet.material_name = self.material
        magnet.solve_inside = True
        magnet.color = (255, 0, 0)
        magnet.transparency = 0.0

        modeler.set_working_coordinate_system("Global")

    def delete(self, m2d: Maxwell2d) -> None:
        if self.objects:
            m2d.modeler.delete(self.objects)
        self.objects = []

        # Delete after the magnets, which reference them
        for cs in self.coordinate_systems:
            cs.delete()
        self.coordinate_systems = []

    def _create_cs(self, m2d: Maxwell2d, name: str, angle_deg: float) -> None:
        cs = m2d.modeler.create_coordinate_system(
            origin=[0, 0, 0],
            name=name,
            mode="axis",
            x_pointing=[float(np.cos(np.radians(angle_deg))), float(np.sin(np.radians(angle_deg))), 0],
            y_pointing=[float(-np.sin(np.radians(angle_deg))), float(np.cos(np.radians(angle_deg))), 0],
        )
        self.coordinate_systems.append(cs)

    def assign_cs(self, m2d: Maxwell2d, magnet_name: str, angle_deg: float) -> None:
        cs_name = f"CS_{magnet_name}"
        self._create_cs(m2d, cs_name, angle_deg)
        m2d.modeler[magnet_name].part_coordinate_system = cs_name
