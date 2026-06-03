"""Command-line entry point for public solar fit workflows."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .solar_fit_runner import ATOMIC_FIT_COMPONENTS, FIT_COMPONENT_PRESETS, format_solar_fit_summary, run_solar_fit, values_from_range


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="solar-neutrino-fit",
        description="Run the supported solar-neutrino fit workflow and save standard outputs.",
    )
    add_fit_arguments(parser)
    return parser


def add_fit_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add public fit-workflow options to an argparse parser."""

    parser.add_argument(
        "--components",
        nargs="+",
        required=True,
        metavar="COMPONENTS",
        help=(
            "Component preset or comma-separated atomic components to evaluate. "
            f"Presets: {', '.join(FIT_COMPONENT_PRESETS)}. "
            f"Atomic components: {', '.join(ATOMIC_FIT_COMPONENTS)}. "
            "Example: --components sno,superk"
        ),
    )
    parser.add_argument("--s2-13-min", dest="s2_13_min", type=float, required=True)
    parser.add_argument("--s2-13-max", dest="s2_13_max", type=float, required=True)
    parser.add_argument("--s2-13-points", dest="s2_13_points", type=int, required=True)
    parser.add_argument("--tg-min", type=float, required=True)
    parser.add_argument("--tg-max", type=float, required=True)
    parser.add_argument("--tg-points", type=int, required=True)
    parser.add_argument("--deltam-min", type=float, required=True)
    parser.add_argument("--deltam-max", type=float, required=True)
    parser.add_argument("--deltam-points", type=int, required=True)
    parser.add_argument("--ff", type=float, default=1.0, help="Initial/fixed B8 flux normalization. Default: 1.0.")
    parser.add_argument("--minimize-b8", dest="minimize_b8", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--propagate-b8", dest="propagate_b8", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--minimize-sno", dest="minimize_sno", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--b8-max-steps", type=int, default=1, help="Maximum B8 stepping evaluations when minimization is enabled.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    parser.add_argument("--progress", action="store_true", help="Print simple progress updates while evaluating fit grid points.")
    return parser


def run_fit_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser, *, program_name: str) -> int:
    """Run the public fit command from parsed arguments."""

    try:
        result = run_solar_fit(
            components=args.components,
            s2_13_values=values_from_range(args.s2_13_min, args.s2_13_max, args.s2_13_points),
            tg_values=values_from_range(args.tg_min, args.tg_max, args.tg_points),
            deltam_values=values_from_range(args.deltam_min, args.deltam_max, args.deltam_points),
            ff=args.ff,
            minimize_b8=args.minimize_b8,
            propagate_b8_initial_ff=args.propagate_b8,
            minimize_sno=args.minimize_sno,
            b8_max_steps=args.b8_max_steps,
            output_dir=args.output_dir,
            progress=args.progress,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.exit(status=2, message=f"{program_name}: error: {error}\n")
    print(format_solar_fit_summary(result))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_fit_from_args(args, parser, program_name="solar-neutrino-fit")


if __name__ == "__main__":
    raise SystemExit(main())
