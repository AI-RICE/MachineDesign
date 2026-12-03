from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ansys.aedt.core import Maxwell2d
from ansys.aedt.core.modeler.modeler_2d import Modeler2D

from .params import RectangleWindingParams, WindingParams, check_required_params

if TYPE_CHECKING:
    from .geometry import GeometryBase


class WindingBase(ABC):
    wind_params: WindingParams
    n_phases: int

    def __init__(self, geometry: "GeometryBase") -> None:
        self.geometry = geometry
        self.set_winds_params()
        check_required_params(self.wind_params, WindingParams.__required_keys__, self)
        if not hasattr(self, "n_phases"):
            raise ValueError(f"{type(self).__name__} must set n_phases")

    @abstractmethod
    def set_winds_params(self): ...

    @abstractmethod
    def build_stator_coils(self, m2d: Maxwell2d): ...


class RectangleWinding(WindingBase):
    wind_params: RectangleWindingParams

    def __init__(self, geometry: "GeometryBase") -> None:
        super().__init__(geometry)
        check_required_params(self.wind_params, RectangleWindingParams.__required_keys__, self)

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
