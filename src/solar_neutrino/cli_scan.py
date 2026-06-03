"""Command-line entry point for public parameter scans."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .parameter_scan import COMPONENT_PRESETS, SCAN_PARAMETERS, format_parameter_scan_summary, run_parameter_scan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="solar-neutrino-scan",
        description="Run a small solar-neutrino parameter scan and save standard outputs.",
    )
    add_scan_arguments(parser)
    return parser


def add_scan_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add public scan options to an argparse parser."""

    parser.add_argument("--component", choices=COMPONENT_PRESETS, required=True, help="Component preset to evaluate.")
    parser.add_argument("--scan", choices=SCAN_PARAMETERS, required=True, help="Oscillation parameter to scan.")
    parser.add_argument("--n-points", type=int, required=True, help="Number of grid points.")
    parser.add_argument("--min", dest="min_value", type=float, required=True, help="Minimum scanned value.")
    parser.add_argument("--max", dest="max_value", type=float, required=True, help="Maximum scanned value.")
    parser.add_argument("--s2-13", dest="s2_13", type=float, default=None, help="Fixed sin^2(theta13), unless scanned.")
    parser.add_argument("--tg", type=float, default=None, help="Fixed tan^2(theta12), unless scanned.")
    parser.add_argument("--deltam", type=float, default=None, help="Fixed Delta m^2_21, unless scanned.")
    parser.add_argument("--ff", type=float, default=1.0, help="Fixed B8 flux normalization. Default: 1.0.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    parser.add_argument("--progress", action="store_true", help="Print simple progress updates while evaluating scan points.")
    return parser


def run_scan_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser, *, program_name: str) -> int:
    """Run the public scan command from parsed arguments."""

    try:
        result = run_parameter_scan(
            component=args.component,
            scanned_parameter=args.scan,
            n_points=args.n_points,
            min_value=args.min_value,
            max_value=args.max_value,
            s2_13=args.s2_13,
            tg=args.tg,
            deltam=args.deltam,
            ff=args.ff,
            output_dir=args.output_dir,
            progress=args.progress,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.exit(status=2, message=f"{program_name}: error: {error}\n")
    print(format_parameter_scan_summary(result))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_scan_from_args(args, parser, program_name="solar-neutrino-scan")


if __name__ == "__main__":
    raise SystemExit(main())
