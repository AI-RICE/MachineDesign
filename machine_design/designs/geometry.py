from abc import ABC, abstractmethod

from ansys.aedt.core import Maxwell2d
from ansys.aedt.core.modeler.modeler_2d import Modeler2D

from .reserved_variables import check_no_reserved_variable_names
from .rotor import RotorBase
from .stator import StatorBase
from .winding import WindingBase


class GeometryBase(ABC):
    rotor: RotorBase
    stator: StatorBase
    winding: WindingBase

    def __init__(self) -> None:
        self.create_stator()
        self.create_winding()
        self.create_rotor()
        self.set_mod_params()
        check_no_reserved_variable_names(self.stator.stator_params, self.winding.wind_params, self.rotor.rotor_params, self.mod_params)

    @abstractmethod
    def create_rotor(self): ...

    @abstractmethod
    def create_stator(self): ...

    @abstractmethod
    def create_winding(self): ...

    @abstractmethod
    def set_mod_params(self): ...

    def build_model(self, m2d: Maxwell2d) -> None:
        self._push_variables(m2d)
        self._build_vacuum_regions(m2d)
        self._assign_rotor_motion(m2d)
        self.stator.build_stator_core(m2d)
        self.winding.build_stator_coils(m2d)
        self._split_for_symmetry(m2d, [self.stator.stator_id, self.shaft_id, self.region_id, self.band_id])
        self._assign_boundary_conditions(m2d)
        self._assign_stator_mesh(m2d)

        # core loss
        m2d.set_core_losses("Stator", core_loss_on_field=False)

        m2d.modeler.fit_all()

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

    def _assign_stator_mesh(self, m2d: Maxwell2d) -> None:
        m2d.mesh.assign_length_mesh(
            assignment=self.winding.id_coils,
            inside_selection=True,
            maximum_length=3,
            maximum_elements=None,
            name="coils",
        )
        m2d.mesh.assign_length_mesh(
            assignment=self.stator.stator_id,
            inside_selection=True,
            maximum_length=3,
            maximum_elements=None,
            name="stator",
        )

    def build_rotor(self, m2d: Maxwell2d) -> None:
        if self.rotor.rotor_id is not None:
            raise RuntimeError("Rotor already built, call delete_rotor first")
        self.rotor.build_rotor(m2d)

    def _set_appearance(self, obj, color, transparency: float) -> None:
        obj.color = color
        obj.transparency = transparency

    def set_appearances(self, m2d: Maxwell2d) -> None:
        for item in [self.shaft_id, self.region_id, self.band_id]:
            self._set_appearance(item, (0, 255, 255), 0.95)
        self._set_appearance(self.stator.stator_id, (192, 192, 192), 0.0)
        for name in self.winding.id_coils:
            self._set_appearance(m2d.modeler[name], (255, 128, 0), 0.0)
        self._set_appearance(self.rotor.rotor_id, (192, 192, 192), 0.0)

    def _push_variables(self, m2d: Maxwell2d) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        modeler.model_units = "mm"
        params_list = [self.stator.stator_params, self.winding.wind_params, self.rotor.rotor_params, self.mod_params]
        for params in params_list:
            for k, v in params.items():
                m2d[k] = v

    def _build_vacuum_regions(self, m2d: Maxwell2d) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        self.region_id = modeler.create_circle(
            origin=[0, 0, 0],
            radius="StatorDiaYoke/2",
            # num_sides="SegAngle",
            is_covered=True,
            name="Region",
        )
        self.band_id = modeler.create_circle(
            origin=[0, 0, 0],
            radius="(StatorDiaGap + RotorDiaGap)/4",
            # num_sides="mapping_angle",
            is_covered=True,
            name="Band",
        )
        self.shaft_id = modeler.create_circle(
            origin=[0, 0, 0],
            radius="RotorDiaYoke/2",
            is_covered=True,
            name="Shaft",
        )

    def _split_for_symmetry(self, m2d: Maxwell2d, object_list) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        modeler.create_coordinate_system(
            origin=[0, 0, 0],
            reference_cs="Global",
            name="Section",
            mode="axis",
            x_pointing=["cos(360deg/SymmetryFactor)", "sin(360deg/SymmetryFactor)", 0],
            y_pointing=["-sin(360deg/SymmetryFactor)", "cos(360deg/SymmetryFactor)", 0],
        )
        modeler.set_working_coordinate_system("Section")
        modeler.split(assignment=object_list, plane="ZX", sides="NegativeOnly")
        modeler.set_working_coordinate_system("Global")
        modeler.split(assignment=object_list, plane="ZX", sides="PositiveOnly")

    def _assign_boundary_conditions(self, m2d: Maxwell2d) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        # Symmetrical boundary conditions
        pos_1 = "StatorDiaGap/4"
        id_bc_1 = modeler.get_edgeid_from_position(position=[pos_1, 0, 0], assignment="Region")
        id_bc_2 = modeler.get_edgeid_from_position(
            position=[
                pos_1 + "*cos((360deg/SymmetryFactor))",
                pos_1 + "*sin((360deg/SymmetryFactor))",
                0,
            ],
            assignment="Region",
        )
        m2d.assign_master_slave(
            independent=id_bc_1,
            dependent=id_bc_2,
            reverse_master=True,
            reverse_slave=False,
            same_as_master=False,
            boundary="Symmetry",
        )
        # Zero vector potential
        pos_2 = "(StatorDiaYoke/2)"
        id_bc_az = modeler.get_edgeid_from_position(
            position=[
                pos_2 + "*cos((360deg/SymmetryFactor/2))",
                pos_2 + "*sin((360deg/SymmetryFactor)/2)",
                0,
            ],
            assignment="Region",
        )
        m2d.assign_vector_potential(assignment=id_bc_az, vector_value=0, boundary="A0")

    def _create_material(
        self,
        m2d: Maxwell2d,
        name: str,
        permeability: float,
        conductivity: float,
        density: float,
        coercivity: float | None = None,
        coercivity_dir: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        # TODO: fix optional variables and move where it belongs
        if name.lower() in m2d.materials.material_keys:
            return m2d.materials[name]

        mat = m2d.materials.add_material(name)
        mat.permeability = permeability
        mat.conductivity = conductivity
        mat.mass_density = density

        if coercivity is not None:
            mat.set_magnetic_coercivity(value=coercivity, x=coercivity_dir[0], y=coercivity_dir[1], z=coercivity_dir[2])

        return mat
