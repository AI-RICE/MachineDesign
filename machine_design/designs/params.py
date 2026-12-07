from collections.abc import Mapping
from typing import TypedDict

DEFAULT_IRON = "Cogent Power - M350-50A, B-H at 50Hz"


class StatorParams(TypedDict):
    StatorDiaGap: str
    StatorDiaYoke: str
    StatorSlots: str
    StatorSlotType: str
    StatorSkew: str
    StatorHs0: str
    StatorHs1: str
    StatorHs2: str
    StatorBs0: str
    StatorBs1: str
    StatorBs2: str
    StatorRs: str


class WindingParams(TypedDict):
    WindingLayers: str
    WindingCoilPitch: str
    WindingNc: str
    WindingParallelPaths: str


class RectangleWindingParams(WindingParams):
    WindingSlotLiner: str
    WindingSpaceLayers: str


class RotorParams(TypedDict):
    RotorDiaGap: str
    RotorDiaYoke: str
    RotorPoles: str


def check_required_params(params: Mapping[str, object], required_keys: frozenset[str], owner: object) -> None:
    missing = sorted(name for name in required_keys if name not in params)
    if missing:
        raise ValueError(f"{type(owner).__name__} is missing required parameters: {missing}")
