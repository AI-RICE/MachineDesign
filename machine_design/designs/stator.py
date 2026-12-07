from abc import ABC, abstractmethod

from ansys.aedt.core import Maxwell2d

from .params import DEFAULT_IRON, StatorParams, check_required_params


class StatorBase(ABC):
    params: StatorParams
    iron: str = DEFAULT_IRON

    def __init__(self) -> None:
        self.set_params()
        check_required_params(self.params, StatorParams.__required_keys__, self)
        self.set_udp_par_list()

    @abstractmethod
    def set_params(self) -> None: ...

    @abstractmethod
    def set_udp_par_list(self) -> None: ...

    @abstractmethod
    def build(self, m2d: Maxwell2d) -> None: ...
