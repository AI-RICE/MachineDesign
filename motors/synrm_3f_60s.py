"""Anchor `synrm_3f_60s`: 3-phase synchronous reluctance machine, 60 stator slots."""

from .synrm_3f_36s import Computation
from .synrm_3f_36s import Geometry as BaseGeometry
from .synrm_3f_36s import Stator as BaseStator
from .synrm_3f_36s import Winding as BaseWinding

__all__ = ["Computation", "Geometry", "Stator", "Winding"]


class Stator(BaseStator):
    def set_slot_params(self):
        super().set_slot_params()
        self.slot_params["StatorSlots"] = "60"
        self.slot_params["StatorBs0"] = "1.5mm"
        self.slot_params["StatorBs1"] = "2.0mm"
        self.slot_params["StatorBs2"] = "2.85mm"
        self.slot_params["StatorRs"] = "1.0mm"
        self.slot_params["SetAngle"] = "6deg"


class Winding(BaseWinding):
    def set_winds_params(self):
        super().set_winds_params()
        self.wind_params["WindingCoilPitch"] = "15"  # full pitch over one pole (60/4)


class Geometry(BaseGeometry):
    def set_stator(self):
        self.stator = Stator(self)

    def set_winding(self):
        self.winding = Winding(self)
