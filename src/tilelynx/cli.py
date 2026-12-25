import argparse
import json
import sys

from .sampling import MODES


def main():
    from . import __version__

    parser = argparse.ArgumentParser(
        description="TileLynx debugging tools for TileLang on NVIDIA H200"
    )
    parser.add_argument("--version", action="version", version=f"TileLynx {__version__}")
    commands = parser.add_subparsers(
        dest="command", required=True, metavar="{run,analyze,locate,attribute,report}"
    )
    run = commands.add_parser(
        "run", help="Capture source-selected runtime values and compiler evidence"
    )
    run.add_argument("driver")
    run.add_argument(
        "--source",
        help="Kernel source file (relative to cwd); defaults to config source relative to config directory",
    )
    run.add_argument("--monitor", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--timeout", type=int, default=240)
    run.add_argument("--sanitizer", choices=("racecheck", "synccheck"))
    run.add_argument(
        "--layout",
        action="store_true",
        help="Save inferred shared/fragment layouts and native plots (schema 3)",
    )
    run.add_argument(
        "--ir-provenance",
        action="store_true",
        help="Link source tile operations to three IR checkpoints (schema 3)",
    )
    analyze = commands.add_parser("analyze", help="Compare saved capture with a CPU reference")
    analyze.add_argument("capture")
    analyze.add_argument("--reference", required=True)
    analyze.add_argument("--output", required=True)
    locate = commands.add_parser(
        "locate", help="Locate anomalous elements in a saved global result tensor (schema 3)"
    )
    locate.add_argument("capture")
    locate.add_argument("--launch", type=int, required=True)
    locate.add_argument("--target", help="output:N or parameter:N; indices are zero-based")
    locate.add_argument("--list-targets", action="store_true")
    locate.add_argument(
        "--reference", help="Optional JSON tensor: shape, dtype, flat row-major values"
    )
    locate.add_argument("--atol", type=float, default=0.0)
    locate.add_argument("--rtol", type=float, default=0.0)
    locate.add_argument("--output")
    for command in (analyze, locate):
        command.add_argument(
            "--compare-mode",
            choices=MODES,
            default="full",
            help="Schema 3 tensors: full (default), sample up to 4096 elements, "
            "or fail-fast (sample first, then check the rest until a mismatch)",
        )
    replay = commands.add_parser(
        "attribute", help="Replay a trusted driver for one recorded output anomaly"
    )
    replay.add_argument("capture")
    replay.add_argument("--location", required=True)
    replay.add_argument(
        "--driver", required=True, help="Trusted original driver. This command executes it again."
    )
    replay.add_argument("--source", help="Original source file if separate from the driver")
    replay.add_argument(
        "--coordinate",
        nargs="+",
        type=int,
        help="Logical coordinates (default: first recorded anomaly)",
    )
    replay.add_argument("--capacity", type=int, default=64)
    replay.add_argument("--timeout", type=int, default=240)
    replay.add_argument("--output", required=True)
    commands.add_parser("_attribute_worker").add_argument("folder")
    report = commands.add_parser(
        "report", help="Generate an offline HTML report from a schema 3 capture"
    )
    report.add_argument("capture")
    report.add_argument("--analysis", help="Optional saved reference analysis directory")
    report.add_argument(
        "--location",
        action="append",
        default=[],
        help="Saved locate result directory; repeat for multiple matrices/launches",
    )
    report.add_argument(
        "--attribution",
        action="append",
        default=[],
        help="Verified replay for an attached --location",
    )
    report.add_argument("--output", required=True)
    report.add_argument(
        "--near-zero", type=float, default=1e-8, help="Sensitive-operation denominator threshold"
    )
    unified_worker = commands.add_parser("_unified_worker")
    unified_worker.add_argument("folder")
    argv = sys.argv[1:]
    separator = argv.index("--") if "--" in argv else len(argv)
    driver_args = argv[separator + 1 :]
    args = parser.parse_args(argv[:separator])
    if driver_args and args.command not in {"run", "attribute"}:
        parser.error("driver arguments after -- require run or attribute")
    if args.command == "_unified_worker":
        from .runtime.unified_capture import worker as unified_worker_run

        unified_worker_run(args.folder)
        return
    if args.command == "analyze":
        from .unified_analysis import analyze as analyze_capture

        result = analyze_capture(
            args.capture, args.reference, args.output, compare_mode=args.compare_mode
        )
        response = dict(status=result["status"], matched=result["matched"], output=args.output)
        if args.compare_mode != "full":
            response.update(
                compare_mode=args.compare_mode,
                checks=[r["tensor_check"] for r in result["launches"]],
            )
        print(json.dumps(response))
        if result["matched"] is None:
            raise SystemExit(3)
        if not result["matched"]:
            raise SystemExit(2)
        return
    if args.command == "locate":
        from .output_analysis.run import locate as locate_output, list_targets

        if args.list_targets:
            if (
                args.target
                or args.output
                or args.reference
                or args.atol
                or args.rtol
                or args.compare_mode != "full"
            ):
                parser.error("--list-targets cannot be combined with diagnosis options")
            print(json.dumps(list_targets(args.capture, args.launch), ensure_ascii=False, indent=2))
            return
        if args.target is None or args.output is None:
            parser.error("locate requires --target and --output, or --list-targets")
        result = locate_output(
            args.capture,
            args.output,
            launch=args.launch,
            target=args.target,
            reference=args.reference,
            atol=args.atol,
            rtol=args.rtol,
            compare_mode=args.compare_mode,
        )
        response = {k: result[k] for k in ("status", "outcome", "elements", "anomalies")}
        if args.compare_mode != "full":
            response.update(
                compare_mode=args.compare_mode,
                checked_elements=result["checked_elements"],
                scan_complete=result["scan_complete"],
                first_error=next(iter(result["preview"]), None),
            )
        print(json.dumps(response | dict(output=args.output)))
        if result["anomalies"]:
            raise SystemExit(2)
        if not result["scan_complete"]:
            raise SystemExit(3)
        return
    if args.command == "_attribute_worker":
        from .attribution.worker import worker as replay_worker

        replay_worker(args.folder)
        return
    if args.command == "attribute":
        from .attribution.run import attribute

        result = attribute(
            args.capture,
            args.location,
            args.driver,
            args.output,
            source=args.source,
            coordinates=args.coordinate,
            capacity=args.capacity,
            timeout=args.timeout,
            driver_args=driver_args,
        )
        print(
            json.dumps(
                dict(
                    reproduction=result["reproduction"],
                    coordinates=result["coordinates"],
                    status=result["writes"]["status"],
                    hits=result["writes"]["hits"],
                    output=args.output,
                )
            )
        )
        if result["writes"]["coverage"] != "complete" or result["reproduction"] == "not_reproduced":
            raise SystemExit(3)
        return
    if args.command == "report":
        from .reporting.render import generate

        result = generate(
            args.capture,
            args.output,
            args.analysis,
            args.near_zero,
            locations=args.location,
            attributions=args.attribution,
        )
        print(json.dumps(result))
        return
    from .runtime.unified_capture import run as capture

    result = capture(
        args.driver,
        args.monitor,
        args.output,
        args.timeout,
        args.sanitizer,
        source_path=args.source,
        driver_args=driver_args,
        layout=args.layout,
        ir_provenance=args.ir_provenance,
    )
    print(json.dumps(result, indent=2))
    if result.get("status") == "partial":
        raise SystemExit(3)
    if result["numerical_status"] == "failed":
        raise SystemExit(2)
