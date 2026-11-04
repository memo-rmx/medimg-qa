"""ECO (ultrasound) QA module entry points, wired from ``modules.py``.

Each function takes ``study_path`` plus the runner's ``output_dir``/``order``
options. Learned-model modules also compare against a value stated in the
report or order (``reported_tirads`` / ``reported_ef``), which is the QA /
second-opinion part: disagreements are listed under ``issues``.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

#: Absolute EF difference (percentage points) considered a discrepancy.
EF_TOLERANCE = 10.0


def _output_dir(opts: dict[str, Any], prefix: str) -> Path:
    return Path(opts.pop("output_dir", None) or tempfile.mkdtemp(prefix=prefix))


def _reported(opts: dict[str, Any], key: str) -> Any:
    order = opts.get("order") or {}
    return opts.get(key, order.get(key))


def run_technical_qa(study_path: Path, **opts: Any) -> dict[str, Any]:
    from . import eco_technical_qa

    return eco_technical_qa.run(study_path, order=opts.get("order"))


def parse_tirads(value: Any) -> int | None:
    """'TR4', 'TI-RADS 4', 4 -> 4."""
    if value is None:
        return None
    m = re.search(r"([1-5])", str(value))
    return int(m.group(1)) if m else None


def run_thyroid_tirads(study_path: Path, **opts: Any) -> dict[str, Any]:
    from ..adapters.thyroid_trfe import ThyroidTrfeAdapter

    output_dir = _output_dir(opts, "eco_tirads_")
    order = opts.pop("order", None) or {}
    reported = parse_tirads(opts.pop("reported_tirads", order.get("reported_tirads")))
    if "features" not in opts and order.get("tirads_features"):
        opts["features"] = order["tirads_features"]
    result = ThyroidTrfeAdapter().run(Path(study_path), output_dir, **opts)
    meta = dict(result.metadata)
    issues: list[str] = list(meta.get("flags", []))
    score = meta.get("tirads")
    if reported is not None and score:
        level = score["tirads_level"]
        if score["complete"] and level != reported:
            issues.append(f"TI-RADS discrepancy: report TR{reported}, computed TR{level}")
        elif not score["complete"] and level > reported:
            issues.append(f"report TR{reported} below computed lower bound TR{level}: possible under-call")
    meta.update(output_path=str(result.output_path), reported_tirads=reported, issues=issues)
    return meta


def run_echo_ef(study_path: Path, **opts: Any) -> dict[str, Any]:
    from ..adapters.echonet_dynamic import EchoNetDynamicAdapter

    output_dir = _output_dir(opts, "eco_ef_")
    order = opts.pop("order", None) or {}
    reported = opts.pop("reported_ef", order.get("reported_ef"))
    result = EchoNetDynamicAdapter().run(Path(study_path), output_dir, **opts)
    meta = dict(result.metadata)
    issues: list[str] = list(meta.get("flags", []))
    if reported is not None:
        reported = float(reported)
        diff = meta["ef_percent"] - reported
        if abs(diff) > EF_TOLERANCE:
            issues.append(
                f"EF discrepancy: report {reported:.0f}%, model {meta['ef_percent']:.0f}% "
                f"(diff {diff:+.0f} points > {EF_TOLERANCE:.0f})"
            )
        from ..adapters.echonet_dynamic import ef_category

        if ef_category(reported) != meta["ef_category"]:
            issues.append(f"EF category differs: report {ef_category(reported)}, model {meta['ef_category']}")
    meta.update(output_path=str(result.output_path), reported_ef=reported, issues=issues)
    return meta
