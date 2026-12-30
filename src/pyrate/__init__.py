"""PyRate: readable Python orchestration with native C++17 kinetics kernels.

Public API layers
-----------------
- **Domain models**: :class:`Atom`, :class:`ElectronicState`, :class:`HinderedRotor`,
  :class:`Species`, :class:`PathPoint`, :class:`ReactionPath`,
  :class:`TunnelingProfile`, :class:`Reaction`, :class:`CalculationOptions`.
- **Input & Polyrate compatibility**: :func:`load_input`, :func:`load_toml`,
  :func:`parse_toml_data`, :func:`load_legacy`, :func:`parse_legacy_text`,
  :func:`legacy_to_calculation`, :class:`LoadedCalculation`, :class:`LegacyInput`.
- **Thermodynamics & state counting**: :func:`partition_components`,
  :func:`molecular_partition_function`, :func:`standard_gibbs_energy_kj_mol`,
  :func:`zero_point_energy_kj_mol`, :func:`normal_modes`,
  :func:`vibrational_density_of_states`, :func:`vibrational_sum_of_states`,
  :func:`rovibrational_sum_of_states`.
- **Rate theories & tunneling**: :func:`calculate_rates`,
  :func:`conventional_tst_rate_si`, :func:`cvt_rate_si`, :func:`cus_rate_si`,
  :func:`muvt_and_us_rates_si`, :func:`reaction_equilibrium_constants`,
  :func:`transition_state_wigner_kappa`, :func:`cag_kappa`,
  :func:`path_tunneling_profile`, :func:`profile_wkb_kappa`,
  :func:`profile_transmission_probability`, :func:`profile_muomt_kappa`,
  :func:`reaction_eckart_kappa`.

Public inputs use explicit chemical units (``kJ mol^-1``, ``cm^-1``, ``amu``,
``Å``, ``Pa``), while numerical hotspots run in SI units through ``pyrate._kernels``
or an identical pure-Python fallback when ``PYRATE_DISABLE_NATIVE=1`` is set or no
C++17 toolchain was present at install time.
"""

from __future__ import annotations

from .calculation import CalculationResult, RateRow, calculate_rates
from .input import (
    LoadedCalculation,
    legacy_to_calculation,
    load_input,
    load_toml,
    parse_toml_data,
)
from .legacy import LegacyInput, LegacyParseError, load_legacy, parse_legacy_text
from .models import (
    Atom,
    CalculationOptions,
    ElectronicState,
    HinderedRotor,
    PathPoint,
    Reaction,
    ReactionPath,
    Species,
    TunnelingProfile,
)
from .native import HAS_NATIVE, backend_info
from .normal_modes import NormalModeResult, normal_modes
from .partition import (
    PartitionComponents,
    molecular_partition_function,
    partition_components,
    standard_gibbs_energy_kj_mol,
    zero_point_energy_kj_mol,
)
from .rates import (
    CusRate,
    CvtRate,
    conventional_tst_rate_si,
    cus_rate_si,
    cvt_rate_si,
    muvt_and_us_rates_si,
    reaction_equilibrium_constants,
)
from .states import (
    rovibrational_sum_of_states,
    vibrational_density_of_states,
    vibrational_sum_of_states,
)
from .tunneling import (
    cag_kappa,
    path_tunneling_profile,
    profile_muomt_kappa,
    profile_transmission_probability,
    profile_wkb_kappa,
    reaction_eckart_kappa,
    transition_state_wigner_kappa,
)

__version__ = "0.2.0"

__all__ = [
    "Atom",
    "CalculationOptions",
    "CalculationResult",
    "CusRate",
    "CvtRate",
    "ElectronicState",
    "HAS_NATIVE",
    "HinderedRotor",
    "LegacyInput",
    "LegacyParseError",
    "LoadedCalculation",
    "NormalModeResult",
    "PartitionComponents",
    "PathPoint",
    "RateRow",
    "Reaction",
    "ReactionPath",
    "Species",
    "TunnelingProfile",
    "__version__",
    "backend_info",
    "cag_kappa",
    "calculate_rates",
    "conventional_tst_rate_si",
    "cus_rate_si",
    "cvt_rate_si",
    "legacy_to_calculation",
    "load_input",
    "load_legacy",
    "load_toml",
    "molecular_partition_function",
    "muvt_and_us_rates_si",
    "normal_modes",
    "parse_legacy_text",
    "parse_toml_data",
    "partition_components",
    "path_tunneling_profile",
    "profile_muomt_kappa",
    "profile_transmission_probability",
    "profile_wkb_kappa",
    "reaction_eckart_kappa",
    "reaction_equilibrium_constants",
    "rovibrational_sum_of_states",
    "standard_gibbs_energy_kj_mol",
    "transition_state_wigner_kappa",
    "vibrational_density_of_states",
    "vibrational_sum_of_states",
    "zero_point_energy_kj_mol",
]
