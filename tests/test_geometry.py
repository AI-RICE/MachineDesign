import pytest

from machine_design.designs.geometry import GeometryBase
from machine_design.designs.rotor import RotorBase
from machine_design.designs.stator import StatorBase
from machine_design.designs.winding import WindingBase


class _DummyStator(StatorBase):
    def set_slot_params(self):
        self.slot_params = self.geometry._slot_params

    def set_udp_par_list_stator(self):
        pass

    def build_stator_core(self, m2d):
        pass


class _DummyWinding(WindingBase):
    def set_winds_params(self):
        self.n_phases = 3
        self.wind_params = self.geometry._wind_params

    def build_stator_coils(self, m2d):
        pass


class _DummyRotor(RotorBase):
    def set_rotor_params(self):
        self.rotor_params = self.geometry._rotor_params


class _DummyGeometry(GeometryBase):
    def __init__(self, rotor_params, wind_params, slot_params, mod_params):
        self._rotor_params = rotor_params
        self._wind_params = wind_params
        self._slot_params = slot_params
        self._mod_params = mod_params
        super().__init__()

    def set_iron(self):
        pass

    def set_stator(self):
        self.stator = _DummyStator(self)

    def set_winding(self):
        self.winding = _DummyWinding(self)

    def set_mod_params(self):
        self.mod_params = self._mod_params

    def set_rotor(self):
        self.rotor = _DummyRotor(self)

    def build_stator(self, m2d):
        pass


ROTOR_PARAMS = {"Airgap": "0.2mm", "RotorDiaGap": "StatorDiaGap-2*Airgap", "RotorDiaYoke": "25mm", "RotorPoles": "4"}
WIND_PARAMS = {"WindingLayers": "1", "WindingCoilPitch": "9", "WindingNc": "10", "WindingParallelPaths": "1"}
SLOT_PARAMS = {
    "StatorDiaGap": "80mm",
    "StatorDiaYoke": "125mm",
    "StatorSlots": "36",
    "StatorSlotType": "3",
    "StatorHs0": "1mm",
    "StatorHs1": "1mm",
    "StatorHs2": "8mm",
    "StatorBs0": "2mm",
    "StatorBs1": "3mm",
    "StatorBs2": "4mm",
    "StatorRs": "1mm",
}
MOD_PARAMS = {"StackLength": "85mm", "SymmetryFactor": "RotorPoles"}


def _make_geometry(
    rotor_params: dict | None = None,
    wind_params: dict | None = None,
    slot_params: dict | None = None,
    mod_params: dict | None = None,
) -> _DummyGeometry:
    return _DummyGeometry(
        {**ROTOR_PARAMS, **(rotor_params or {})},
        {**WIND_PARAMS, **(wind_params or {})},
        {**SLOT_PARAMS, **(slot_params or {})},
        {**MOD_PARAMS, **(mod_params or {})},
    )


def test_no_reserved_names_does_not_raise():
    _make_geometry()


def test_reserved_name_in_rotor_params_raises():
    with pytest.raises(ValueError, match="Distance"):
        _make_geometry(rotor_params={"Distance": "80mm"})


def test_reserved_name_in_mod_params_raises():
    with pytest.raises(ValueError, match="Time"):
        _make_geometry(mod_params={"Time": "1s"})


def test_reserved_name_check_is_case_insensitive():
    with pytest.raises(ValueError, match="z"):
        _make_geometry(slot_params={"z": "1mm"})


def test_missing_required_param_raises():
    rotor_params = dict(ROTOR_PARAMS)
    del rotor_params["Airgap"]
    with pytest.raises(ValueError, match="Airgap"):
        _DummyGeometry(rotor_params, WIND_PARAMS, SLOT_PARAMS, MOD_PARAMS)
