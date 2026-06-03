"""Unified command-line interface for public solar-neutrino workflows."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .cli_fit import add_fit_arguments, run_fit_from_args
from .cli_scan import add_scan_arguments, run_scan_from_args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="solar-neutrino",
        description="Run public solar-neutrino scans and fit workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_parser = subparsers.add_parser(
        "scan",
        help="Run a one-parameter scan and save results/scan.csv.",
        description="Run a one-parameter solar-neutrino scan and save standard outputs.",
    )
    add_scan_arguments(scan_parser)
    scan_parser.set_defaults(_handler=_run_scan)

    fit_parser = subparsers.add_parser(
        "fit",
        help="Run the full solar fit workflow over a grid.",
        description="Run the supported solar-neutrino fit workflow and save standard outputs.",
    )
    add_fit_arguments(fit_parser)
    fit_parser.set_defaults(_handler=_run_fit)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args._handler(args, parser)


def _run_scan(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    return run_scan_from_args(args, parser, program_name="solar-neutrino scan")


def _run_fit(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    return run_fit_from_args(args, parser, program_name="solar-neutrino fit")


if __name__ == "__main__":
    raise SystemExit(main())
