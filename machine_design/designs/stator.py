from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ansys.aedt.core import Maxwell2d

if TYPE_CHECKING:
    from .geometry import GeometryBase


class StatorBase(ABC):
    def __init__(self, geometry: "GeometryBase") -> None:
        self.geometry = geometry
        self.set_slot_params()
        self.set_udp_par_list_stator()

    @abstractmethod
    def set_slot_params(self): ...

    @abstractmethod
    def set_udp_par_list_stator(self): ...

    @abstractmethod
    def build_stator_core(self, m2d: Maxwell2d): ...
