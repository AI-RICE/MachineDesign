"""Anchor `synrm_3f_60s`: 3-phase synchronous reluctance machine, 60 stator slots."""

from .synrm_3f_36s import Computation
from .synrm_3f_36s import Geometry as BaseGeometry
from .synrm_3f_36s import Stator as BaseStator
from .synrm_3f_36s import Winding as BaseWinding

__all__ = ["Computation", "Geometry", "Stator", "Winding"]


class Stator(BaseStator):
    def set_params(self) -> None:
        super().set_params()
        self.params["StatorSlots"] = "60"
        self.params["StatorBs0"] = "1.5mm"
        self.params["StatorBs1"] = "2.0mm"
        self.params["StatorBs2"] = "2.85mm"
        self.params["StatorRs"] = "1.0mm"


class Winding(BaseWinding):
    def set_params(self) -> None:
        super().set_params()
        self.params["WindingCoilPitch"] = "15"  # full pitch over one pole (60/4)


class Geometry(BaseGeometry):
    def create_stator(self) -> None:
        self.stator = Stator()

    def create_winding(self) -> None:
        self.winding = Winding()
