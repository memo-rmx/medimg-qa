"""ACR TI-RADS (2017) point calculator, rule-based.

Reference: Tessler FN et al., "ACR Thyroid Imaging, Reporting and Data
System (TI-RADS): White Paper of the ACR TI-RADS Committee", J Am Coll
Radiol 2017;14:587-595.

Features not supplied are reported as ``not_assessed`` and contribute 0
points, so the resulting level is a *lower bound* (``complete=False``). This
is a QA/support aid: the final category is the radiologist's.
"""

from __future__ import annotations

from typing import Any

COMPOSITION = {
    "cystic": 0, "almost_completely_cystic": 0, "spongiform": 0,
    "mixed_cystic_solid": 1,
    "solid": 2, "almost_completely_solid": 2,
}
ECHOGENICITY = {
    "anechoic": 0,
    "hyperechoic": 1, "isoechoic": 1,
    "hypoechoic": 2,
    "very_hypoechoic": 3,
}
SHAPE = {"wider_than_tall": 0, "taller_than_wide": 3}
MARGIN = {
    "smooth": 0, "ill_defined": 0,
    "lobulated": 2, "irregular": 2,
    "extrathyroidal_extension": 3,
}
#: Echogenic foci are additive (several may be present).
ECHOGENIC_FOCI = {
    "none": 0, "large_comet_tail": 0,
    "macrocalcifications": 1,
    "peripheral_rim": 2,
    "punctate": 3,
}

#: TR level -> (FNA if max diameter >= cm, follow-up if >= cm); None = not indicated.
RECOMMENDATIONS = {
    1: (None, None),
    2: (None, None),
    3: (2.5, 1.5),
    4: (1.5, 1.0),
    5: (1.0, 0.5),
}

_CATEGORIES = {"composition": COMPOSITION, "echogenicity": ECHOGENICITY, "shape": SHAPE, "margin": MARGIN}


def level_for_points(points: int) -> int:
    """ACR chart: 0 -> TR1, 2 -> TR2, 3 -> TR3, 4-6 -> TR4, >=7 -> TR5.

    1 point is not listed in the ACR chart; it is mapped conservatively to TR2.
    """
    if points <= 0:
        return 1
    if points <= 2:
        return 2
    if points == 3:
        return 3
    if points <= 6:
        return 4
    return 5


def score(features: dict[str, Any], max_diameter_cm: float | None = None) -> dict[str, Any]:
    """Score a nodule from ACR lexicon features.

    ``features`` keys: ``composition``, ``echogenicity``, ``shape``,
    ``margin`` (single values from the dicts above) and ``echogenic_foci``
    (a value or list of values). Unknown values raise ``ValueError``.
    """
    breakdown: dict[str, Any] = {}
    not_assessed: list[str] = []
    notes: list[str] = []
    total = 0

    composition = features.get("composition")
    for name, table in _CATEGORIES.items():
        value = features.get(name)
        if value is None:
            not_assessed.append(name)
            breakdown[name] = {"value": None, "points": 0}
            continue
        if value not in table:
            raise ValueError(f"unknown {name} {value!r}; expected one of {sorted(table)}")
        pts = table[value]
        if name == "echogenicity" and composition in ("cystic", "almost_completely_cystic"):
            pts = 0  # ACR: cystic nodules get 0 for echogenicity
            notes.append("cystic composition: echogenicity scored 0 (ACR)")
        breakdown[name] = {"value": value, "points": pts}
        total += pts

    foci = features.get("echogenic_foci")
    if foci is None:
        not_assessed.append("echogenic_foci")
        breakdown["echogenic_foci"] = {"value": None, "points": 0}
    else:
        foci_list = [foci] if isinstance(foci, str) else list(foci)
        for f in foci_list:
            if f not in ECHOGENIC_FOCI:
                raise ValueError(f"unknown echogenic_foci {f!r}; expected one of {sorted(ECHOGENIC_FOCI)}")
        pts = sum(ECHOGENIC_FOCI[f] for f in set(foci_list))
        breakdown["echogenic_foci"] = {"value": sorted(set(foci_list)), "points": pts}
        total += pts

    if composition == "spongiform":
        notes.append("spongiform composition: no further points are added for other features (ACR)")
        total = 0
        level = 1
    else:
        level = level_for_points(total)
    if total == 1 and composition != "spongiform":
        notes.append("1 point is not in the ACR chart; mapped conservatively to TR2")

    recommendation = "not assessed (no size)"
    fna_cm, fu_cm = RECOMMENDATIONS[level]
    if max_diameter_cm is not None:
        if fna_cm is not None and max_diameter_cm >= fna_cm:
            recommendation = f"FNA (TR{level}, >= {fna_cm} cm)"
        elif fu_cm is not None and max_diameter_cm >= fu_cm:
            recommendation = f"follow-up (TR{level}, >= {fu_cm} cm)"
        else:
            recommendation = "no FNA/follow-up by size criteria"

    return {
        "points": total,
        "tirads_level": level,
        "tirads": f"TR{level}",
        "complete": not not_assessed,
        "not_assessed": not_assessed,
        "breakdown": breakdown,
        "max_diameter_cm": max_diameter_cm,
        "recommendation": recommendation,
        "notes": notes,
    }
