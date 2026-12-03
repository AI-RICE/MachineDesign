import numpy as np
from ansys.aedt.core import Maxwell2d
from ansys.aedt.core.modeler.modeler_2d import Modeler2D

from machine_design.designs.reserved_variables import check_no_reserved_variable_names
from machine_design.designs.rotor import Magnets
from machine_design.optimization.geometry import rotate
from motors.synrm_3f_36s import Computation as Computation3f36s
from motors.synrm_3f_36s import Geometry as Geometry3f36s
from motors.synrm_3f_36s import Rotor as Rotor3f36s

__all__ = ["Geometry", "Computation", "Rotor"]

# for now only one template is used - PMCore


class Rotor(Rotor3f36s):
    def __init__(self) -> None:
        super().__init__()
        self.set_template_params()
        check_no_reserved_variable_names({f"Rotor{k}": v for k, v in self.template_params.items()})

    def create_magnets(self) -> None:
        props = dict(permeability=1.05, conductivity=0, density=7500, coercivity=900000, coercivity_dir=(1.0, 0.0, 0.0))
        self.magnets = Magnets(material="NdFeb", props=props)

    def set_template_params(self):
        self.template_params = {
            "PoleType": "5",
            "Embrace": "0.8",
            "ThickMag": "4mm",
            "WidthMag": "28mm",
            "Offset": "0mm",
            "Bridge": "1mm",
            "Rib": "0mm",
        }

    def _udp_par_list_rotor(self, info_core: str) -> list[list[str]]:
        return [
            ["DiaGap", "RotorDiaGap"],
            ["DiaYoke", "RotorDiaYoke"],
            ["Length", "0mm"],
            ["Poles", "RotorPoles"],
            *[[name, f"Rotor{name}"] for name in self.template_params],
            ["LenRegion", "0mm"],
            ["InfoCore", info_core],
        ]

    def build_rotor(self, m2d: Maxwell2d) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        for k, v in self.template_params.items():
            m2d[f"Rotor{k}"] = v

        rotor_id = modeler.create_udp(dll="RMxprt/PMCore.dll", parameters=self._udp_par_list_rotor("0"), library="syslib", name="Rotor")
        modeler.purge_history([rotor_id.name])

        magnets_id = modeler.create_circle(origin=[0, 0, 0], radius="RotorDiaGap/2", is_covered=True, name="Magnet")
        shaft_tmp = modeler.create_circle(origin=[0, 0, 0], radius="RotorDiaYoke/2", is_covered=True, name="ShaftTmp")
        modeler.subtract(blank_list=[magnets_id], tool_list=[shaft_tmp], keep_originals=False)
        modeler.subtract(blank_list=[magnets_id], tool_list=[rotor_id], keep_originals=True)
        magnet_ids = modeler.separate_bodies(assignment=magnets_id.name) or [magnets_id]

        slivers = [m.name for m in magnet_ids if m.faces[0].area < 1e-3]
        if slivers:
            modeler.delete(slivers)
        magnet_ids = [m for m in magnet_ids if m.name not in slivers]

        x, y, _ = magnet_ids[0].faces[0].center
        pole_pitch = 360 / (2 * self.PolePairs)
        delta = (pole_pitch / 2 - np.degrees(np.arctan2(y, x))) % pole_pitch
        names = [rotor_id.name] + [m.name for m in magnet_ids]

        if not np.isclose(delta, 0.0) and not np.isclose(delta, pole_pitch):
            modeler.rotate(assignment=names, axis="Z", angle=f"{delta}deg")

        modeler.set_working_coordinate_system("Section")
        modeler.split(assignment=names, plane="ZX", sides="NegativeOnly")
        modeler.set_working_coordinate_system("Global")
        modeler.split(assignment=names, plane="ZX", sides="PositiveOnly")

        rotor_id.material_name = self.iron
        self.rotor_id = rotor_id
        magnets = self.magnets
        assert magnets is not None
        magnets.magnet_ids = [modeler[m.name] for m in magnet_ids if m.name in modeler.object_names]

        for mag in magnets.magnet_ids:
            mx, my, _ = mag.faces[0].center
            magnets.assign_cs(m2d, mag.name, float(np.degrees(np.arctan2(my, mx))))
            mag.material_name = magnets.material
            mag.solve_inside = True
            mag.color = (255, 0, 0)
            mag.transparency = 0.0

        modeler.set_working_coordinate_system("Global")

    def read_magnet_points(self) -> np.ndarray:
        assert self.magnets is not None
        assert len(self.magnets.magnet_ids) == 1
        pts = np.array([v.position[:2] for v in self.magnets.magnet_ids[0].vertices], dtype=float)
        center = pts.mean(axis=0)
        order = np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
        return pts[order]

    def read_magnet_rectangle(self) -> np.ndarray:
        pts = self.read_magnet_points()
        x_local, y_local = rotate(pts[:, 0], pts[:, 1], 90 - 180 / (2 * self.PolePairs))
        return np.array([np.min(y_local), np.ptp(y_local), np.ptp(x_local)])

class Geometry(Geometry3f36s):
    def create_rotor(self):
        self.rotor = Rotor()

    def build_model(self, m2d: Maxwell2d) -> None:
        super().build_model(m2d)
        magnets = self.rotor.magnets
        assert magnets is not None
        self._create_material(m2d, magnets.material, **magnets.props)

    def build_rotor(self, m2d: Maxwell2d) -> None:
        super().build_rotor(m2d)
        self.reassign_motion_setup(m2d)

    def reassign_motion_setup(self, m2d: Maxwell2d) -> None:
        motions = [b.name for b in m2d.boundaries if b.type == "Band"]
        if motions:
            m2d.omodelsetup.DeleteMotionSetup(motions)
        self._assign_rotor_motion(m2d)


class Computation(Computation3f36s):
    pass
