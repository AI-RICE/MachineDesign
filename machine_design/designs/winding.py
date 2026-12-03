from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ansys.aedt.core import Maxwell2d

from .params import WindingParams, check_required_params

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
