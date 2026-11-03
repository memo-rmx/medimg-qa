"""Command-line interface: `medimg-kaggle`."""

from __future__ import annotations

import argparse
import json
import sys

from .catalog import CatalogError, list_models
from .jobs import JobError, generate_job, job_status, push_job


def _cmd_list_models(args: argparse.Namespace) -> int:
    for entry in list_models():
        print(f"{entry['id']:<20} {entry['modality']:<20} {entry['name']}")
    return 0


def _cmd_list_modules(args: argparse.Namespace) -> int:
    from .modules import list_modules

    for m in list_modules():
        print(f"{m['id']:<26} {m['modality']:<7} {m['priority']:<3} {m['status']:<12} {','.join(m.get('models') or [])}")
    return 0


def _parse_opt_value(raw: str):
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def _parse_opts(pairs: list[str] | None) -> dict:
    opts: dict = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--opt expects key=value, got {pair!r}")
        opts[key] = _parse_opt_value(value)
    return opts


def _cmd_run_module(args: argparse.Namespace) -> int:
    """Run one QA module locally (same entry point the Kaggle runner uses)."""
    import contextlib
    import time

    from .modules import ModuleError, run_module

    opts = _parse_opts(args.opt)
    if args.out:
        opts["output_dir"] = args.out
    start = time.perf_counter()
    try:
        # Upstream tools (e.g. TotalSegmentator) print progress to stdout; keep
        # stdout for the JSON payload only.
        with contextlib.redirect_stdout(sys.stderr):
            result = run_module(args.module, args.input, **opts)
    except (ModuleError, NotImplementedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    payload = {"module": args.module, "input": args.input, "seconds": round(time.perf_counter() - start, 3), "result": result}
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _cmd_generate_job(args: argparse.Namespace) -> int:
    model = args.model
    if args.module and not model:
        from .modules import get_module

        models = get_module(args.module).get("models") or []
        model = models[0] if models else "totalsegmentator"
    if not model:
        raise SystemExit("generate-job needs --model or --module")
    out_dir = generate_job(model, args.dataset, args.out, title=args.title, module_id=args.module)
    print(f"generated job at {out_dir}")
    return 0


def _cmd_push_job(args: argparse.Namespace) -> int:
    result = push_job(args.job_dir, dry_run=not args.execute)
    print(json.dumps(result, indent=2))
    if result.get("dry_run"):
        print("(dry run: nothing was pushed; pass --execute to actually push)")
    return 0


def _cmd_job_status(args: argparse.Namespace) -> int:
    result = job_status(args.slug, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="medimg-kaggle")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-models", help="list cataloged models").set_defaults(func=_cmd_list_models)
    sub.add_parser("list-modules", help="list QA modules").set_defaults(func=_cmd_list_modules)

    p_run = sub.add_parser("run-module", help="run a QA module locally on one study and print JSON")
    p_run.add_argument("--module", required=True, help="QA module id, e.g. tc_organ_volumes or rx_chest")
    p_run.add_argument("--input", required=True, help="NIfTI/DICOM/PNG study path (or report .txt)")
    p_run.add_argument("--out", default=None, help="output directory (default: a temp dir)")
    p_run.add_argument(
        "--opt",
        action="append",
        metavar="KEY=VALUE",
        help="module option, repeatable (e.g. --opt fast=true --opt device=gpu)",
    )
    p_run.set_defaults(func=_cmd_run_module)

    p_gen = sub.add_parser("generate-job", help="generate a Kaggle job directory")
    p_gen.add_argument("--model", default=None, help="catalog model id")
    p_gen.add_argument("--module", default=None, help="QA module id (models/modules.yaml)")
    p_gen.add_argument("--dataset", required=True, help="Kaggle dataset slug, e.g. user/dataset")
    p_gen.add_argument("--out", required=True, help="job output directory, e.g. jobs/my-job")
    p_gen.add_argument("--title", default=None, help="Kaggle kernel title")
    p_gen.set_defaults(func=_cmd_generate_job)

    p_push = sub.add_parser("push-job", help="push a generated job directory to Kaggle")
    p_push.add_argument("job_dir", help="job directory created by generate-job")
    p_push.add_argument(
        "--execute",
        action="store_true",
        help="actually run `kaggle kernels push` (default is a dry run that prints the command)",
    )
    p_push.set_defaults(func=_cmd_push_job)

    p_status = sub.add_parser("job-status", help="check a pushed kernel's status")
    p_status.add_argument("slug", help="kernel slug, e.g. user/kernel-slug")
    p_status.add_argument("--dry-run", action="store_true", help="print the command without running it")
    p_status.set_defaults(func=_cmd_job_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (CatalogError, JobError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
