import numpy as np
from ansys.aedt.core import Maxwell2d
from ansys.aedt.core.modeler.modeler_2d import Modeler2D

from machine_design.designs.reserved_variables import check_no_reserved_variable_names
from machine_design.designs.rotor import Magnets
from machine_design.designs.units import mm_to_float
from machine_design.optimization.geometry import rotate
from motors.synrm_3f_36s import Computation as Computation3f36s
from motors.synrm_3f_36s import Geometry as Geometry3f36s
from motors.synrm_3f_36s import Rotor as Rotor3f36s

__all__ = ["Geometry", "Computation", "Rotor"]

# for now only one template is used - PMCore


class Rotor(Rotor3f36s):
    def __init__(self, template_params: dict[str, str] | None = None) -> None:
        self.fill_length = 1.0
        self.fill_thickness = 1.0
        super().__init__()
        self.set_template_params()
        self.update_template_params(template_params or {})
        check_no_reserved_variable_names({f"Rotor{k}": v for k, v in self.template_params.items()})

    def update_template_params(self, values: dict[str, str]) -> None:
        unknown = set(values) - set(self.template_params)
        if unknown:
            raise KeyError(f"Unknown template parameters {sorted(unknown)}, allowed {list(self.template_params)}")
        self.template_params.update(values)

    def sample_params(
        self,
        template_bounds: dict[str, tuple[tuple[float, float], str]],
        width_mag_ratio: tuple[float, float],
        fill_length: tuple[float, float],
        fill_thickness: tuple[float, float],
    ) -> dict[str, str]:
        values = {name: np.round(np.random.uniform(*bounds), 4) for name, (bounds, _) in template_bounds.items()}
        chord = 2 * (self.r_max - values["Bridge"]) * np.sin(values["Embrace"] * np.pi / (2 * self.pole_pairs))
        values["WidthMag"] = np.round(np.random.uniform(*width_mag_ratio) * chord, 4)
        units = {name: unit for name, (_, unit) in template_bounds.items()} | {"WidthMag": "mm"}
        template_params = {name: f"{value}{units[name]}" for name, value in values.items()}
        self.update_template_params(template_params)
        self.fill_length = np.round(np.random.uniform(*fill_length), 4)
        self.fill_thickness = np.round(np.random.uniform(*fill_thickness), 4)
        return template_params

    def create_magnets(self) -> None:
        self.magnets = Magnets(
            material="NdFeb",
            permeability=1.05,
            conductivity=0,
            density=7500,
            coercivity=900000,
            coercivity_dir=(1.0, 0.0, 0.0),
        )

    def set_template_params(self) -> None:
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

    def build(self, m2d: Maxwell2d) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        for k, v in self.template_params.items():
            m2d[f"Rotor{k}"] = v

        rotor = modeler.create_udp(dll="RMxprt/PMCore.dll", parameters=self._udp_par_list_rotor("0"), library="syslib", name="Rotor")
        modeler.purge_history([rotor.name])

        magnet_ring = modeler.create_circle(origin=[0, 0, 0], radius="RotorDiaGap/2", is_covered=True, name="Magnet")
        shaft_tmp = modeler.create_circle(origin=[0, 0, 0], radius="RotorDiaYoke/2", is_covered=True, name="ShaftTmp")
        modeler.subtract(blank_list=[magnet_ring], tool_list=[shaft_tmp], keep_originals=False)
        modeler.subtract(blank_list=[magnet_ring], tool_list=[rotor], keep_originals=True)
        magnet_parts = modeler.separate_bodies(assignment=magnet_ring.name) or [magnet_ring]

        slivers = [m.name for m in magnet_parts if m.faces[0].area < 1e-3]
        if slivers:
            modeler.delete(slivers)
        magnet_parts = [m for m in magnet_parts if m.name not in slivers]

        x, y, _ = magnet_parts[0].faces[0].center
        pole_pitch = 360 / (2 * self.pole_pairs)
        delta = (pole_pitch / 2 - np.degrees(np.arctan2(y, x))) % pole_pitch
        names = [rotor.name] + [m.name for m in magnet_parts]

        if not np.isclose(delta, 0.0) and not np.isclose(delta, pole_pitch):
            modeler.rotate(assignment=names, axis="Z", angle=f"{delta}deg")

        modeler.set_working_coordinate_system("Section")
        modeler.split(assignment=names, plane="ZX", sides="NegativeOnly")
        modeler.set_working_coordinate_system("Global")
        modeler.split(assignment=names, plane="ZX", sides="PositiveOnly")

        rotor.material_name = self.iron
        self.obj = rotor
        magnets = self.magnets
        assert magnets is not None
        magnets.create_material(m2d)
        magnets.objects = [modeler[m.name] for m in magnet_parts if m.name in modeler.object_names]

        for mag in magnets.objects:
            mx, my, _ = mag.faces[0].center
            magnets.assign_cs(m2d, mag.name, float(np.degrees(np.arctan2(my, mx))))
            mag.material_name = magnets.material
            mag.solve_inside = True
            mag.color = (255, 0, 0)
            mag.transparency = 0.0

        modeler.set_working_coordinate_system("Global")

        if self.fill_length < 1.0 or self.fill_thickness < 1.0:
            self.shrink_magnet(m2d)

    def shrink_magnet(self, m2d: Maxwell2d) -> None:
        magnets = self.magnets
        assert magnets is not None

        angle = 90 - 180 / (2 * self.pole_pairs)
        thick_mag = mm_to_float(self.template_params["ThickMag"])
        thickness = self.fill_thickness * thick_mag

        rectangles = []
        for mag in magnets.objects:
            pts = np.array([v.position[:2] for v in mag.vertices], dtype=float)
            x_local, y_local = rotate(pts[:, 0], pts[:, 1], angle)
            width = self.fill_length * np.ptp(x_local)
            x_c = (np.min(x_local) + np.max(x_local)) / 2
            y_0 = np.min(y_local) + (thick_mag - thickness) / 2

            x_rect = np.array([x_c - width / 2, x_c + width / 2, x_c + width / 2, x_c - width / 2])
            y_rect = np.array([y_0, y_0, y_0 + thickness, y_0 + thickness])
            rectangles.append(np.column_stack(rotate(x_rect, y_rect, -angle)))

        magnets.delete(m2d)
        for rectangle in rectangles:
            magnets.add(m2d, rectangle)

    def read_magnet_points(self) -> np.ndarray:
        assert self.magnets is not None
        assert len(self.magnets.objects) == 1
        pts = np.array([v.position[:2] for v in self.magnets.objects[0].vertices], dtype=float)
        center = pts.mean(axis=0)
        order = np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
        return pts[order]

    def read_magnet_rectangle(self) -> np.ndarray:
        pts = self.read_magnet_points()
        x_local, y_local = rotate(pts[:, 0], pts[:, 1], 90 - 180 / (2 * self.pole_pairs))
        return np.array([np.min(y_local), np.ptp(y_local), np.ptp(x_local)])


class Geometry(Geometry3f36s):
    rotor: Rotor

    def __init__(self, template_params: dict[str, str] | None = None) -> None:
        self.template_params = template_params
        super().__init__()

    def create_rotor(self) -> None:
        self.rotor = Rotor(self.template_params)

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
