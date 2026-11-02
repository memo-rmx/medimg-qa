"""Optional MCP server exposing catalog browsing and Kaggle job submission.

Requires the `mcp` package (install with the `mcp` extra). The import is
lazy so the rest of this project works without it.
"""

from __future__ import annotations

from typing import Any

from .catalog import list_models as _list_models
from .jobs import generate_job, job_status as _job_status, push_job


def build_server() -> Any:
    """Construct the FastMCP server. Raises ImportError if `mcp` isn't installed."""
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("medimg-kaggle")

    @mcp.tool()
    def list_models() -> list[dict[str, Any]]:
        """List cataloged models (id, modality, task, upstream repo, license flags)."""
        return [
            {
                "id": entry["id"],
                "name": entry["name"],
                "modality": entry["modality"],
                "task": entry["task"],
                "upstream_repo": entry["upstream_repo"],
                "license_flags": entry["license_flags"],
            }
            for entry in _list_models()
        ]

    @mcp.tool()
    def submit_job(
        model_id: str,
        dataset: str,
        out_dir: str,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Generate a Kaggle job directory and optionally push it (dry_run defaults to True)."""
        job_dir = generate_job(model_id, dataset, out_dir)
        push_result = push_job(job_dir, dry_run=dry_run)
        return {"job_dir": str(job_dir), "push": push_result}

    @mcp.tool()
    def job_status(slug: str) -> dict[str, Any]:
        """Check a pushed Kaggle kernel's status."""
        return _job_status(slug)

    return mcp


def main() -> None:
    server = build_server()
    server.run()


if __name__ == "__main__":
    main()
