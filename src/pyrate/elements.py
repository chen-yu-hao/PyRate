"""Atomic numbers, element symbols, and atomic/isotopic masses for PyRate."""

from __future__ import annotations

import re

# Complete IUPAC periodic table (Z = 1..118).
SYMBOL_BY_ATOMIC_NUMBER: dict[int, str] = {
    1: "H",
    2: "He",
    3: "Li",
    4: "Be",
    5: "B",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    10: "Ne",
    11: "Na",
    12: "Mg",
    13: "Al",
    14: "Si",
    15: "P",
    16: "S",
    17: "Cl",
    18: "Ar",
    19: "K",
    20: "Ca",
    21: "Sc",
    22: "Ti",
    23: "V",
    24: "Cr",
    25: "Mn",
    26: "Fe",
    27: "Co",
    28: "Ni",
    29: "Cu",
    30: "Zn",
    31: "Ga",
    32: "Ge",
    33: "As",
    34: "Se",
    35: "Br",
    36: "Kr",
    37: "Rb",
    38: "Sr",
    39: "Y",
    40: "Zr",
    41: "Nb",
    42: "Mo",
    43: "Tc",
    44: "Ru",
    45: "Rh",
    46: "Pd",
    47: "Ag",
    48: "Cd",
    49: "In",
    50: "Sn",
    51: "Sb",
    52: "Te",
    53: "I",
    54: "Xe",
    55: "Cs",
    56: "Ba",
    57: "La",
    58: "Ce",
    59: "Pr",
    60: "Nd",
    61: "Pm",
    62: "Sm",
    63: "Eu",
    64: "Gd",
    65: "Tb",
    66: "Dy",
    67: "Ho",
    68: "Er",
    69: "Tm",
    70: "Yb",
    71: "Lu",
    72: "Hf",
    73: "Ta",
    74: "W",
    75: "Re",
    76: "Os",
    77: "Ir",
    78: "Pt",
    79: "Au",
    80: "Hg",
    81: "Tl",
    82: "Pb",
    83: "Bi",
    84: "Po",
    85: "At",
    86: "Rn",
    87: "Fr",
    88: "Ra",
    89: "Ac",
    90: "Th",
    91: "Pa",
    92: "U",
    93: "Np",
    94: "Pu",
    95: "Am",
    96: "Cm",
    97: "Bk",
    98: "Cf",
    99: "Es",
    100: "Fm",
    101: "Md",
    102: "No",
    103: "Lr",
    104: "Rf",
    105: "Db",
    106: "Sg",
    107: "Bh",
    108: "Hs",
    109: "Mt",
    110: "Ds",
    111: "Rg",
    112: "Cn",
    113: "Nh",
    114: "Fl",
    115: "Mc",
    116: "Lv",
    117: "Ts",
    118: "Og",
}

ATOMIC_NUMBERS: dict[str, int] = {
    **{sym: z for z, sym in SYMBOL_BY_ATOMIC_NUMBER.items()},
    "D": 1,
    "T": 1,
}

# Conventional IUPAC atomic weights (or representative longest-lived isotope masses
# for elements without a standard atomic weight), in unified atomic mass units (Da).
ATOMIC_MASSES_AMU: dict[str, float] = {
    "H": 1.00784,
    "D": 2.01410177812,
    "T": 3.01604928199,
    "He": 4.002602,
    "Li": 6.94,
    "Be": 9.0121831,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998403163,
    "Ne": 20.1797,
    "Na": 22.98976928,
    "Mg": 24.305,
    "Al": 26.9815385,
    "Si": 28.085,
    "P": 30.973761998,
    "S": 32.06,
    "Cl": 35.45,
    "Ar": 39.948,
    "K": 39.0983,
    "Ca": 40.078,
    "Sc": 44.955908,
    "Ti": 47.867,
    "V": 50.9415,
    "Cr": 51.9961,
    "Mn": 54.938044,
    "Fe": 55.845,
    "Co": 58.933194,
    "Ni": 58.6934,
    "Cu": 63.546,
    "Zn": 65.38,
    "Ga": 69.723,
    "Ge": 72.630,
    "As": 74.921595,
    "Se": 78.971,
    "Br": 79.904,
    "Kr": 83.798,
    "Rb": 85.4678,
    "Sr": 87.62,
    "Y": 88.90584,
    "Zr": 91.224,
    "Nb": 92.90637,
    "Mo": 95.95,
    "Tc": 97.90721,
    "Ru": 101.07,
    "Rh": 102.90550,
    "Pd": 106.42,
    "Ag": 107.8682,
    "Cd": 112.414,
    "In": 114.818,
    "Sn": 118.710,
    "Sb": 121.760,
    "Te": 127.60,
    "I": 126.90447,
    "Xe": 131.293,
    "Cs": 132.90545196,
    "Ba": 137.327,
    "La": 138.90547,
    "Ce": 140.116,
    "Pr": 140.90766,
    "Nd": 144.242,
    "Pm": 144.91276,
    "Sm": 150.36,
    "Eu": 151.964,
    "Gd": 157.25,
    "Tb": 158.92535,
    "Dy": 162.500,
    "Ho": 164.93033,
    "Er": 167.259,
    "Tm": 168.93422,
    "Yb": 173.045,
    "Lu": 174.9668,
    "Hf": 178.486,
    "Ta": 180.94788,
    "W": 183.84,
    "Re": 186.207,
    "Os": 190.23,
    "Ir": 192.217,
    "Pt": 195.084,
    "Au": 196.966569,
    "Hg": 200.592,
    "Tl": 204.38,
    "Pb": 207.2,
    "Bi": 208.98040,
    "Po": 208.98243,
    "At": 209.98715,
    "Rn": 222.01758,
    "Fr": 223.01973,
    "Ra": 226.02541,
    "Ac": 227.02775,
    "Th": 232.0377,
    "Pa": 231.03588,
    "U": 238.02891,
    "Np": 237.04817,
    "Pu": 244.06420,
    "Am": 243.06138,
    "Cm": 247.07035,
    "Bk": 247.07031,
    "Cf": 251.07959,
    "Es": 252.08298,
    "Fm": 257.09511,
    "Md": 258.09843,
    "No": 259.10100,
    "Lr": 266.120,
    "Rf": 267.122,
    "Db": 268.126,
    "Sg": 269.128,
    "Bh": 270.133,
    "Hs": 277.152,
    "Mt": 278.156,
    "Ds": 281.165,
    "Rg": 282.169,
    "Cn": 285.177,
    "Nh": 286.183,
    "Fl": 289.190,
    "Mc": 290.196,
    "Lv": 293.204,
    "Ts": 294.211,
    "Og": 294.214,
}


# Polyrate 2023 default monoisotopic masses (from interface.F `data ams`),
# in unified atomic mass units (12C = 12.0 amu), extended with IUPAC fallback
# for heavy elements absent from legacy `data ams`.
POLYRATE_ATOMIC_MASSES_AMU: dict[str, float] = {
    **ATOMIC_MASSES_AMU,
    "H": 1.007825,
    "D": 2.01400,
    "T": 3.01605,
    "He": 4.00260,
    "Li": 7.01600,
    "Be": 9.01218,
    "B": 11.00931,
    "C": 12.0,
    "N": 14.00307,
    "O": 15.99491,
    "F": 18.99840,
    "Ne": 19.99244,
    "Na": 22.9898,
    "Mg": 23.98504,
    "Al": 26.98153,
    "Si": 27.97693,
    "P": 30.97376,
    "S": 31.97207,
    "Cl": 34.96885,
    "Ar": 39.96238,
    "K": 38.96371,
    "Ca": 39.96259,
    "Sc": 44.95592,
    "Ti": 47.94795,
    "V": 50.9440,
    "Cr": 51.9405,
    "Mn": 54.9381,
    "Fe": 55.9349,
    "Co": 58.9332,
    "Ni": 57.9353,
    "Cu": 62.9298,
    "Zn": 63.9291,
    "Ga": 68.9257,
    "Ge": 73.9219,
    "As": 74.9216,
    "Se": 79.9165,
    "Br": 78.9183,
    "Kr": 83.9115,
    "Rb": 84.9117,
    "Sr": 87.9056,
    "Y": 88.9054,
    "Zr": 89.9043,
    "Nb": 92.9060,
    "Mo": 97.9055,
    "Ru": 101.9037,
    "Rh": 102.9048,
    "Pd": 105.9032,
    "Ag": 106.90509,
    "Cd": 113.9036,
    "In": 114.9041,
    "Sn": 119.9022,
    "Sb": 120.9038,
    "Te": 129.9067,
    "I": 126.9044,
    "Xe": 131.9042,
    "Cs": 132.90545196,
    "Ba": 137.327,
    "La": 138.90547,
    "Ce": 140.116,
    "W": 183.84,
    "Pt": 195.084,
    "Au": 196.966569,
    "Hg": 200.592,
    "Pb": 207.2,
}

# Explicit nuclide mass table (AME2020) for isotopic substitution (e.g. 1H, 2H, 13C, 18O, 37Cl).
ISOTOPE_MASSES_AMU: dict[str, float] = {
    "1H": 1.00782503223,
    "2H": 2.01410177812,
    "3H": 3.01604928199,
    "3He": 3.0160293201,
    "4He": 4.00260325413,
    "6Li": 6.0151228874,
    "7Li": 7.0160034366,
    "9Be": 9.012183065,
    "10B": 10.01293695,
    "11B": 11.00930536,
    "12C": 12.0,
    "13C": 13.00335483507,
    "14C": 14.0032419884,
    "14N": 14.00307400443,
    "15N": 15.00010889888,
    "16O": 15.99491461957,
    "17O": 16.99913175650,
    "18O": 17.99915961286,
    "19F": 18.99840316273,
    "20Ne": 19.9924401762,
    "21Ne": 20.993846685,
    "22Ne": 21.991385114,
    "23Na": 22.9897692820,
    "24Mg": 23.985041697,
    "25Mg": 24.985836976,
    "26Mg": 25.982592968,
    "27Al": 26.98153853,
    "28Si": 27.97692653465,
    "29Si": 28.97649466490,
    "30Si": 29.973770136,
    "31P": 30.97376199842,
    "32S": 31.9720711744,
    "33S": 32.9714589098,
    "34S": 33.967867004,
    "36S": 35.96708071,
    "35Cl": 34.968852682,
    "37Cl": 36.965902602,
    "36Ar": 35.967545105,
    "38Ar": 37.96273211,
    "40Ar": 39.9623831237,
    "39K": 38.9637064864,
    "41K": 40.9618252579,
    "40Ca": 39.962590863,
    "54Fe": 53.93960899,
    "56Fe": 55.93493633,
    "57Fe": 56.93539284,
    "58Ni": 57.93534241,
    "60Ni": 59.93078588,
    "63Cu": 62.92959772,
    "65Cu": 64.92778970,
    "64Zn": 63.92914201,
    "79Br": 78.9183376,
    "81Br": 80.9162897,
    "127I": 126.9044719,
}

_ISOTOPE_RE = re.compile(r"^(\d+)([A-Za-z]{1,2})$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_ALPHA_PREFIX_RE = re.compile(r"^([A-Za-z]{1,2})")


def _symbol_from_atomic_number(z: int, original: str | int) -> str:
    try:
        return SYMBOL_BY_ATOMIC_NUMBER[z]
    except KeyError as exc:
        raise ValueError(
            f"atomic number must be between 1 and 118, got {z} from {original!r}"
        ) from exc


def canonical_symbol(label: str | int) -> str:
    """Convert an element symbol, atomic number, or labelled atom to a canonical symbol."""

    if isinstance(label, bool):
        raise ValueError(f"invalid atom label {label!r}")
    if isinstance(label, int):
        return _symbol_from_atomic_number(label, label)
    if not isinstance(label, str):
        raise ValueError(f"atom label must be a string or integer atomic number, got {label!r}")

    stripped = label.strip()
    if not stripped:
        raise ValueError(f"atom label cannot be empty ({label!r})")
    if _INT_RE.fullmatch(stripped):
        return _symbol_from_atomic_number(int(stripped), label)

    upper = stripped.upper()
    if upper in {"D", "T"}:
        return upper

    iso_match = _ISOTOPE_RE.match(stripped)
    if iso_match:
        letters = iso_match.group(2)
        sym = letters[0].upper() + letters[1:].lower()
        if sym in {"D", "T"}:
            return "H"
        if sym not in ATOMIC_NUMBERS:
            raise ValueError(f"unknown element symbol {sym!r} in isotope label {label!r}")
        return sym

    match = _ALPHA_PREFIX_RE.match(stripped)
    if not match:
        raise ValueError(f"cannot infer element from atom label {label!r}")
    letters = match.group(1)
    symbol = letters[0].upper() + letters[1:].lower()
    if symbol not in ATOMIC_NUMBERS and len(symbol) == 2:
        # Labels such as HA or OW are commonly atom names rather than two-letter elements.
        one_letter = symbol[0]
        if one_letter in ATOMIC_NUMBERS:
            symbol = one_letter
    return symbol


def atomic_number(label: str | int) -> int:
    """Return the integer atomic number Z (1..118) for a symbol, isotope, or atomic number."""

    symbol = canonical_symbol(label)
    try:
        return ATOMIC_NUMBERS[symbol]
    except KeyError as exc:
        raise ValueError(f"unknown chemical element for atom label {label!r}") from exc


def atomic_mass_amu(label: str | int, *, mass_convention: str = "iupac") -> float:
    """Return the default mass for an element, atomic number, isotope, or labelled atom.

    Parameters
    ----------
    label:
        Element symbol (``"C"``), atomic number (``6`` or ``"6"``), atom label (``"Cl1"``),
        or isotope symbol (``"13C"``, ``"37Cl"``).
    mass_convention:
        ``"iupac"`` for standard atomic weights or ``"polyrate"`` for Polyrate 2023
        monoisotopic reference masses.
    """

    if not isinstance(mass_convention, str):
        raise ValueError(
            f"mass_convention must be 'iupac' or 'polyrate', got {mass_convention!r}"
        )
    convention = mass_convention.strip().lower()
    if convention == "polyrate":
        table = POLYRATE_ATOMIC_MASSES_AMU
    elif convention == "iupac":
        table = ATOMIC_MASSES_AMU
    else:
        raise ValueError(
            f"mass_convention must be 'iupac' or 'polyrate', got {mass_convention!r}"
        )

    if isinstance(label, bool):
        raise ValueError(f"invalid atom label {label!r}")
    if isinstance(label, str):
        stripped = label.strip()
        if not stripped:
            raise ValueError(f"atom label cannot be empty ({label!r})")
        if not _INT_RE.fullmatch(stripped):
            iso_match = _ISOTOPE_RE.match(stripped)
            if iso_match:
                mass_num = iso_match.group(1)
                letters = iso_match.group(2)
                elem = letters[0].upper() + letters[1:].lower()
                if elem not in ATOMIC_NUMBERS:
                    raise ValueError(
                        f"unknown element symbol {elem!r} in isotope label {label!r}"
                    )
                iso_key = f"{mass_num}{elem}"
                if iso_key in ISOTOPE_MASSES_AMU:
                    if convention == "polyrate" and iso_key == "2H":
                        return POLYRATE_ATOMIC_MASSES_AMU["D"]
                    if convention == "polyrate" and iso_key == "3H":
                        return POLYRATE_ATOMIC_MASSES_AMU["T"]
                    return ISOTOPE_MASSES_AMU[iso_key]
                raise ValueError(
                    f"no built-in mass for isotope {stripped!r}; provide mass_amu explicitly"
                )

    symbol = canonical_symbol(label)
    try:
        return table[symbol]
    except KeyError as exc:
        raise ValueError(
            f"no built-in mass for {label!r}; provide mass_amu explicitly"
        ) from exc
