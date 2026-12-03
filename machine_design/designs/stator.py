from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ansys.aedt.core import Maxwell2d

from .params import DEFAULT_IRON, StatorParams, check_required_params

if TYPE_CHECKING:
    from .geometry import GeometryBase


class StatorBase(ABC):
    stator_params: StatorParams
    iron: str = DEFAULT_IRON

    def __init__(self, geometry: "GeometryBase") -> None:
        self.geometry = geometry
        self.set_stator_params()
        check_required_params(self.stator_params, StatorParams.__required_keys__, self)
        self.set_udp_par_list_stator()

    @abstractmethod
    def set_stator_params(self): ...

    @abstractmethod
    def set_udp_par_list_stator(self): ...

    @abstractmethod
    def build_stator_core(self, m2d: Maxwell2d): ...
