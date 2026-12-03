"""Anchor `synrm_5f_60s`: 5-phase synchronous reluctance machine, 60 stator slots.

Derives from `synrm_5f_40s`, overriding only the slotting and winding it needs for five
phases. Excitation is dq1 + dq3.
"""

from .synrm_5f_40s import Computation
from .synrm_5f_40s import Geometry as BaseGeometry
from .synrm_5f_40s import Stator as BaseStator
from .synrm_5f_40s import Winding as BaseWinding

__all__ = ["Computation", "Geometry", "Stator", "Winding"]


class Stator(BaseStator):
    def set_slot_params(self):
        super().set_slot_params()
        self.slot_params["Bs0"] = "1.5mm"
        self.slot_params["Bs1"] = "2.0mm"
        self.slot_params["Bs2"] = "2.85mm"
        self.slot_params["Rs"] = "1.0mm"
        self.slot_params["SetAngle"] = "6deg"


class Winding(BaseWinding):
    def set_winds_params(self):
        super().set_winds_params()
        self.wind_params["CoilPitch"] = "15"


class Geometry(BaseGeometry):
    def set_stator(self):
        self.stator = Stator(self)

    def set_winding(self):
        self.winding = Winding(self)

    def set_geom_params(self):
        super().set_geom_params()
        self.geom_params["SlotNumber"] = "60"
