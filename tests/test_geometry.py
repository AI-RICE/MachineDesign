import pytest

from machine_design.designs.geometry import GeometryBase
from machine_design.designs.rotor import RotorBase
from machine_design.designs.stator import StatorBase
from machine_design.designs.winding import WindingBase


class _DummyStator(StatorBase):
    def __init__(self, params):
        self._params = params
        super().__init__()

    def set_stator_params(self):
        self.stator_params = self._params

    def set_udp_par_list_stator(self):
        pass

    def build(self, m2d):
        pass


class _DummyWinding(WindingBase):
    def __init__(self, params):
        self._params = params
        super().__init__()

    def set_winding_params(self):
        self.n_phases = 3
        self.winding_params = self._params

    def build(self, m2d):
        pass


class _DummyRotor(RotorBase):
    def __init__(self, params):
        self._params = params
        super().__init__()

    def set_rotor_params(self):
        self.rotor_params = self._params


class _DummyGeometry(GeometryBase):
    def __init__(self, rotor_params, winding_params, stator_params, mod_params):
        self._rotor_params = rotor_params
        self._winding_params = winding_params
        self._stator_params = stator_params
        self._mod_params = mod_params
        super().__init__()

    def create_stator(self):
        self.stator = _DummyStator(self._stator_params)

    def create_winding(self):
        self.winding = _DummyWinding(self._winding_params)

    def set_mod_params(self):
        self.mod_params = self._mod_params

    def create_rotor(self):
        self.rotor = _DummyRotor(self._rotor_params)

    def build_model(self, m2d):
        pass


ROTOR_PARAMS = {"RotorDiaGap": "79.6mm", "RotorDiaYoke": "25mm", "RotorPoles": "4"}
WINDING_PARAMS = {"WindingLayers": "1", "WindingCoilPitch": "9", "WindingNc": "10", "WindingParallelPaths": "1"}
STATOR_PARAMS = {
    "StatorDiaGap": "80mm",
    "StatorDiaYoke": "125mm",
    "StatorSlots": "36",
    "StatorSlotType": "3",
    "StatorSkew": "0deg",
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
    winding_params: dict | None = None,
    stator_params: dict | None = None,
    mod_params: dict | None = None,
) -> _DummyGeometry:
    return _DummyGeometry(
        {**ROTOR_PARAMS, **(rotor_params or {})},
        {**WINDING_PARAMS, **(winding_params or {})},
        {**STATOR_PARAMS, **(stator_params or {})},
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
        _make_geometry(stator_params={"z": "1mm"})


def test_missing_required_param_raises():
    rotor_params = dict(ROTOR_PARAMS)
    del rotor_params["RotorDiaGap"]
    with pytest.raises(ValueError, match="RotorDiaGap"):
        _DummyGeometry(rotor_params, WINDING_PARAMS, STATOR_PARAMS, MOD_PARAMS)
