"""Pure geometric measurements on radiograph landmarks (numpy-free, stdlib only).

Coordinates are image pixels ``[x, y]`` with y pointing down (DICOM/array
convention). Distances become millimetres only when a pixel spacing is given.
These functions are deterministic and model-agnostic: landmarks may come from
a landmark model (``adapters.rx_models.LandmarkAdapter``) or from manual
annotations in a ``*.landmarks.json`` sidecar.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

Point = Sequence[float]

#: AASCE / SpineWeb dataset-16 vertebra order (17 vertebrae, 4 corners each).
THORACOLUMBAR_LEVELS = [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]


def _angle_deg(p: Point, q: Point) -> float:
    """Orientation of segment p->q in degrees, folded into (-90, 90]."""
    a = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
    while a <= -90:
        a += 180
    while a > 90:
        a -= 180
    return a


def _line_diff(a: float, b: float) -> float:
    """Unsigned angle between two undirected lines given their orientations."""
    d = abs(a - b) % 180
    return min(d, 180 - d)


def cobb_severity(angle: float) -> str:
    if angle < 10:
        return "none (<10°)"
    if angle < 25:
        return "mild (10-25°)"
    if angle < 40:
        return "moderate (25-40°)"
    return "severe (≥40°)"


def cobb_angle(vertebrae: Sequence[Sequence[Point]], levels: Sequence[str] | None = None) -> dict[str, Any]:
    """Major Cobb angle from vertebral body corners.

    ``vertebrae`` lists vertebrae top to bottom, each as 4 corners in AASCE
    order ``[top-left, top-right, bottom-left, bottom-right]``. The Cobb angle
    is the largest angle between the superior endplate of an upper vertebra
    and the inferior endplate of a lower (or the same) vertebra.
    """
    if len(vertebrae) < 2:
        raise ValueError("need at least 2 vertebrae to measure a Cobb angle")
    if levels is None:
        levels = THORACOLUMBAR_LEVELS if len(vertebrae) == 17 else [f"V{i + 1}" for i in range(len(vertebrae))]
    if len(levels) != len(vertebrae):
        raise ValueError("levels and vertebrae must have the same length")
    upper, lower = [], []
    for corners in vertebrae:
        if len(corners) != 4:
            raise ValueError("each vertebra needs 4 corners [TL, TR, BL, BR]")
        tl, tr, bl, br = corners
        upper.append(_angle_deg(tl, tr))
        lower.append(_angle_deg(bl, br))

    best = (-1.0, 0, 0)
    for i in range(len(vertebrae)):
        for j in range(i, len(vertebrae)):
            ang = _line_diff(upper[i], lower[j])
            if ang > best[0]:
                best = (ang, i, j)
    angle, i, j = best
    return {
        "cobb_angle_deg": round(angle, 1),
        "upper_end_vertebra": levels[i],
        "lower_end_vertebra": levels[j],
        "severity": cobb_severity(angle),
        "endplate_tilts_deg": {
            lvl: {"superior": round(u, 1), "inferior": round(lo, 1)} for lvl, u, lo in zip(levels, upper, lower)
        },
    }


def _dist(p: Point, q: Point, spacing: Sequence[float] | None) -> float:
    dx = q[0] - p[0]
    dy = q[1] - p[1]
    if spacing:  # spacing = (row mm, col mm): y uses row spacing, x col spacing
        dy *= spacing[0]
        dx *= spacing[1]
    return math.hypot(dx, dy)


LEG_LANDMARKS = ["femoral_head_right", "knee_right", "ankle_right", "femoral_head_left", "knee_left", "ankle_left"]


def leg_length(landmarks: dict[str, Point], pixel_spacing_mm: Sequence[float] | None = None,
               threshold_mm: float = 20.0) -> dict[str, Any]:
    """Leg lengths (femoral head centre -> tibial plafond centre) and discrepancy.

    ``knee_*`` landmarks (knee joint centre) are optional and add femoral and
    tibial segment lengths. Without pixel spacing all values are in pixels
    and no clinical threshold is applied.
    """
    unit = "mm" if pixel_spacing_mm else "px"
    out: dict[str, Any] = {"unit": unit}
    lengths = {}
    for side in ("right", "left"):
        head, ankle = landmarks.get(f"femoral_head_{side}"), landmarks.get(f"ankle_{side}")
        if head is None or ankle is None:
            raise ValueError(f"missing femoral_head_{side} / ankle_{side} landmark")
        lengths[side] = _dist(head, ankle, pixel_spacing_mm)
        knee = landmarks.get(f"knee_{side}")
        if knee is not None:
            out[f"femur_{side}"] = round(_dist(head, knee, pixel_spacing_mm), 1)
            out[f"tibia_{side}"] = round(_dist(knee, ankle, pixel_spacing_mm), 1)
    diff = lengths["right"] - lengths["left"]
    out.update(
        {
            "length_right": round(lengths["right"], 1),
            "length_left": round(lengths["left"], 1),
            "discrepancy": round(abs(diff), 1),
            "shorter_side": None if abs(diff) < 1e-9 else ("right" if diff < 0 else "left"),
        }
    )
    out["flag"] = bool(pixel_spacing_mm) and abs(diff) >= threshold_mm
    out["threshold_mm"] = threshold_mm if pixel_spacing_mm else None
    return out


HIP_LANDMARKS = ["triradiate_right", "acetabular_roof_right", "triradiate_left", "acetabular_roof_left"]


def _vec_angle(u: Point, v: Point) -> float:
    dot = u[0] * v[0] + u[1] * v[1]
    norm = math.hypot(*u) * math.hypot(*v)
    if norm == 0:
        raise ValueError("degenerate landmarks (zero-length vector)")
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / norm))))


def acetabular_index(landmarks: dict[str, Point], threshold_deg: float = 30.0) -> dict[str, Any]:
    """Acetabular index per hip on an AP pelvis radiograph.

    Hilgenreiner's line joins both triradiate (Y) cartilages; for each hip the
    index is the angle between that line (pointing laterally) and the line from
    the ipsilateral triradiate cartilage to the lateral acetabular roof edge.
    """
    for name in HIP_LANDMARKS:
        if name not in landmarks:
            raise ValueError(f"missing {name} landmark")
    out: dict[str, Any] = {"threshold_deg": threshold_deg}
    for side, other in (("right", "left"), ("left", "right")):
        y_ipsi, y_contra = landmarks[f"triradiate_{side}"], landmarks[f"triradiate_{other}"]
        roof = landmarks[f"acetabular_roof_{side}"]
        lateral = (y_ipsi[0] - y_contra[0], y_ipsi[1] - y_contra[1])
        to_roof = (roof[0] - y_ipsi[0], roof[1] - y_ipsi[1])
        angle = _vec_angle(lateral, to_roof)
        out[f"acetabular_index_{side}_deg"] = round(angle, 1)
        out[f"flag_{side}"] = angle > threshold_deg
    out["asymmetry_deg"] = round(abs(out["acetabular_index_right_deg"] - out["acetabular_index_left_deg"]), 1)
    return out
