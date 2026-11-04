"""TC (CT) QA modules: lung nodules + follow-up, critical findings, CAC, BMD, RADAR.

``TC_IMPLEMENTATIONS`` is merged into ``medimg_kaggle.modules._IMPLEMENTATIONS``.
Each runner imports its heavy dependencies lazily.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable


def _lazy(mod: str) -> Callable[..., dict[str, Any]]:
    def _run(study_path: Path, **opts: Any) -> dict[str, Any]:
        import importlib

        opts.pop("order", None)  # runner passes the (unused here) order sidecar
        return importlib.import_module(f"{__name__}.{mod}").run(study_path, **opts)

    _run.__name__ = f"_run_tc_{mod}"
    return _run


TC_IMPLEMENTATIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "tc_lung_nodules": _lazy("lung_nodules"),
    "tc_critical": _lazy("critical"),
    "tc_cac": _lazy("cac"),
    "tc_bmd": _lazy("bmd"),
    "tc_radar_findings": _lazy("radar"),
}
