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
    def set_stator_params(self):
        super().set_stator_params()
        self.stator_params["StatorSlots"] = "60"
        self.stator_params["StatorBs0"] = "1.5mm"
        self.stator_params["StatorBs1"] = "2.0mm"
        self.stator_params["StatorBs2"] = "2.85mm"
        self.stator_params["StatorRs"] = "1.0mm"
        self.stator_params["SetAngle"] = "6deg"


class Winding(BaseWinding):
    def set_winds_params(self):
        super().set_winds_params()
        self.wind_params["WindingCoilPitch"] = "15"


class Geometry(BaseGeometry):
    def set_stator(self):
        self.stator = Stator(self)

    def set_winding(self):
        self.winding = Winding(self)
