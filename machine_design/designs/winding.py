from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ansys.aedt.core import Maxwell2d

if TYPE_CHECKING:
    from .geometry import GeometryBase


class WindingBase(ABC):
    def __init__(self, geometry: "GeometryBase") -> None:
        self.geometry = geometry
        self.set_winds_params()

    @abstractmethod
    def set_winds_params(self): ...

    @abstractmethod
    def build_stator_coils(self, m2d: Maxwell2d): ...
