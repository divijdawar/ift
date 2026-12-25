"""Universal transport parameters shared across all materials and interfaces."""

from dataclasses import asdict, dataclass
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any

_DEFAULT_PARAMS_FILE = Path(__file__).with_name("default_params.json")

def _validate_param(value: Any, name: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number.")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite.") from error
    if not math.isfinite(number) or number < 0.0 or (number == 0.0 and not allow_zero):
        requirement = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {requirement}.")
    return number

@dataclass(frozen=True)
class UniversalParams:
    """Three universal dimensionless constants governing interfacial transport.

    c_eta: Scale on the effective roughness/mismatch length in p(omega).
    c_k: Scale on the excess interfacial stiffness K_excess in omega_K.
    alpha_inel: Dimensionless 3-phonon inelastic coupling strength.
    """

    c_eta: float = 1.0
    c_k: float = 1.0
    alpha_inel: float = 0.25

    def __post_init__(self) -> None:
        object.__setattr__(self, "c_eta", _validate_param(self.c_eta, "c_eta", allow_zero=True))
        object.__setattr__(self, "c_k", _validate_param(self.c_k, "c_k", allow_zero=False))
        object.__setattr__(self, "alpha_inel", _validate_param(self.alpha_inel, "alpha_inel", allow_zero=True))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UniversalParams":
        allowed = {"c_eta", "c_k", "alpha_inel"}
        if not isinstance(data, dict) or not set(data).issubset(allowed):
            raise ValueError("Parameter dictionary may contain only c_eta, c_k, and alpha_inel.")
        return cls(**data)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "UniversalParams":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

def load_default_params() -> UniversalParams:
    """Load packaged calibrated parameters if present, else baseline defaults."""
    if _DEFAULT_PARAMS_FILE.is_file():
        return UniversalParams.load(_DEFAULT_PARAMS_FILE)
    return UniversalParams()
