from ansys.aedt.core import Maxwell2d
from ansys.aedt.core.modeler.modeler_2d import Modeler2D

from .stator import StatorBase

# Parameters of the RMxprt templates, in the order the templates define them
SLOT_CORE_PARAMS = ("DiaGap", "DiaYoke", "Length", "Skew", "Slots", "SlotType", "Hs0", "Hs01", "Hs1", "Hs2", "Bs0", "Bs1", "Bs2", "Rs", "FilletType", "HalfSlot", "SegAngle", "LenRegion", "InfoCore")

# Values fixed in a 2D model
SLOT_CORE_FIXED = {"Length": "0mm", "Hs01": "0mm", "FilletType": "0", "HalfSlot": "0", "SegAngle": "0deg", "LenRegion": "0mm", "InfoCore": "0"}


def template_parameters(names: tuple[str, ...], prefix: str, values: dict[str, str]) -> list[list[str]]:
    return [[name, values.get(name, f"{prefix}{name}")] for name in names]


class SlotCoreStator(StatorBase):
    def set_udp_par_list_stator(self) -> None:
        self.udp_par_list_stator = template_parameters(SLOT_CORE_PARAMS, "Stator", SLOT_CORE_FIXED)

    def build_stator_core(self, m2d: Maxwell2d) -> None:
        modeler = m2d.modeler
        assert isinstance(modeler, Modeler2D)

        stator_id = modeler.create_udp(dll="RMxprt/SlotCore.dll", parameters=self.udp_par_list_stator, library="syslib", name="Stator")
        stator_id.material_name = self.iron
        self.stator_id = stator_id
