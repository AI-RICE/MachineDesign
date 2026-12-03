from collections.abc import Mapping
from typing import TypedDict


class StatorParams(TypedDict):
    DiaStatorGap: str
    DiaStatorYoke: str
    SlotNumber: str
    SlotType: str
    Hs0: str
    Hs1: str
    Hs2: str
    Bs0: str
    Bs1: str
    Bs2: str
    Rs: str


class WindingParams(TypedDict):
    Layers: str
    CoilPitch: str
    Nc: str
    ParallelPaths: str


class RotorParams(TypedDict):
    DiaShaft: str
    Airgap: str
    Poles: str


def check_required_params(params: Mapping[str, object], required_keys: frozenset[str], owner: object) -> None:
    missing = sorted(name for name in required_keys if name not in params)
    if missing:
        raise ValueError(f"{type(owner).__name__} is missing required parameters: {missing}")
