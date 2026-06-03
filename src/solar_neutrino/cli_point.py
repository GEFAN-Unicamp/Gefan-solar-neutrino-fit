"""Command-line entry points for solar-neutrino point evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from .sno_fit import SNOFitParameters
from .solar_driver import SolarDriverConfig, SolarDriverResult, evaluate_solar_point


DEFERRED_NOTES = (
    "SNO is not minimized; rsno is used only when explicit SNO parameters are supplied.",
    "Low-energy rbe7 is explicit when supplied; otherwise it is computed by the driver Be7 path.",
    "B8 normalization minimization is not performed.",
)

PYTHON_SNO_MINIMIZATION_NOTES = (
    "SNO is Python-minimized with SciPy/Nelder-Mead.",
    "Low-energy rbe7 is explicit when supplied; otherwise it is computed by the driver Be7 path.",
    "B8 normalization minimization is not performed.",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="solar-neutrino-point",
        description=(
            "Evaluate one solar-neutrino fit point."
        ),
    )
    parser.add_argument("--deltam", type=float, required=True, help="Solar mass splitting for this single point.")
    parser.add_argument("--tg", type=float, required=True, help="tan^2(theta12) for this single point.")
    parser.add_argument("--s2-13", dest="s2_13", type=float, required=True, help="sin^2(theta13) for this single point.")
    parser.add_argument("--ff", type=float, required=True, help="Explicit B8 flux normalization; no minimization is performed.")
    parser.add_argument(
        "--rbe7",
        type=float,
        default=None,
        help="Optional explicit Borexino Be7 prediction; otherwise the driver Be7 path computes it.",
    )
    parser.add_argument("--sno-c0", type=float, default=None, help="Explicit SNO c0 parameter; SNO is not minimized.")
    parser.add_argument("--sno-c1", type=float, default=None, help="Explicit SNO c1 parameter; SNO is not minimized.")
    parser.add_argument("--sno-c2", type=float, default=None, help="Explicit SNO c2 parameter; SNO is not minimized.")
    parser.add_argument("--sno-a0", type=float, default=None, help="Explicit SNO a0 parameter; SNO is not minimized.")
    parser.add_argument("--sno-a1", type=float, default=None, help="Explicit SNO a1 parameter; SNO is not minimized.")
    parser.add_argument(
        "--use-python-sno-minimization",
        action="store_true",
        help="Opt in to Python-only SNO minimization with SciPy/Nelder-Mead.",
    )
    parser.add_argument("--no-low-energy", action="store_true", help="Skip low-energy rates and chi-square.")
    parser.add_argument("--no-borexino-he", action="store_true", help="Skip Borexino high-energy rates and chi-square.")
    parser.add_argument("--no-sk-i", action="store_true", help="Skip SK-I rates and chi-square.")
    parser.add_argument("--no-sk-iii", action="store_true", help="Skip SK-III rates and chi-square.")
    parser.add_argument("--no-sk-iv", action="store_true", help="Skip SK-IV rates and chi-square.")
    parser.add_argument("--no-sno", action="store_true", help="Skip SNO component construction and explicit-input chi-square.")
    parser.add_argument("--json", action="store_true", help="Print deterministic machine-readable JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    sno_parameters = _parse_sno_parameters(args, parser)
    config = SolarDriverConfig(
        include_low_energy=not args.no_low_energy,
        include_borexino_high_energy=not args.no_borexino_he,
        include_superk_i=not args.no_sk_i,
        include_superk_iii=not args.no_sk_iii,
        include_superk_iv=not args.no_sk_iv,
        include_sno=not args.no_sno,
    )
    result = evaluate_solar_point(
        deltam=args.deltam,
        tg=args.tg,
        s2_13=args.s2_13,
        ff=args.ff,
        rbe7=args.rbe7,
        sno_parameters=sno_parameters,
        use_python_sno_minimization=args.use_python_sno_minimization,
        config=config,
    )
    if args.json:
        print(json.dumps(_result_to_json_dict(result), sort_keys=True, separators=(",", ":")))
    else:
        print(format_text_summary(result))
    return 0


def format_text_summary(result: SolarDriverResult) -> str:
    """Return deterministic text output for one driver result."""

    lines = [
        "solar-neutrino-point",
        "inputs:",
        f"  deltam = {result.deltam:.16g}",
        f"  tg = {result.tg:.16g}",
        f"  s2_13 = {result.s2_13:.16g}",
        f"  ff = {result.ff:.16g}",
        f"  rbe7 = {_format_optional_float(result.rbe7)}",
        "blocks:",
    ]
    for name, status in _block_status(result).items():
        lines.append(f"  {name} = {status}")
    lines.append("chi2_terms:")
    if result.included_chi2_terms:
        for name, value in sorted(result.included_chi2_terms.items()):
            lines.append(f"  {name} = {value:.16g}")
    else:
        lines.append("  none")
    lines.extend(
        [
            f"total_solar_chi2 = {result.total_solar_chi2:.16g}",
            "notes:",
        ]
    )
    lines.extend(f"  - {note}" for note in _notes(result))
    if result.sno is not None and result.sno.python_minimized and result.sno.pipeline is not None:
        metadata = _sno_minimization_metadata(result)
        lines.extend(
            [
                "sno_minimization:",
                "  enabled = True",
                f"  method = {metadata['sno_minimization_method']}",
                "  rsno_source = python_minimized",
            ]
        )
    return "\n".join(lines)


def _parse_sno_parameters(args: argparse.Namespace, parser: argparse.ArgumentParser) -> SNOFitParameters | None:
    values = [args.sno_c0, args.sno_c1, args.sno_c2, args.sno_a0, args.sno_a1]
    supplied = [value is not None for value in values]
    if any(supplied) and not all(supplied):
        parser.error("SNO parameters must be supplied together: --sno-c0 --sno-c1 --sno-c2 --sno-a0 --sno-a1")
    if not any(supplied):
        return None
    return SNOFitParameters(c0=args.sno_c0, c1=args.sno_c1, c2=args.sno_c2, a0=args.sno_a0, a1=args.sno_a1)


def _result_to_json_dict(result: SolarDriverResult) -> dict[str, Any]:
    payload = {
        "inputs": {
            "deltam": result.deltam,
            "tg": result.tg,
            "s2_13": result.s2_13,
            "ff": result.ff,
            "rbe7": result.rbe7,
        },
        "blocks": _block_status(result),
        "chi2_terms": {name: result.included_chi2_terms[name] for name in sorted(result.included_chi2_terms)},
        "total_solar_chi2": result.total_solar_chi2,
        "notes": list(_notes(result)),
    }
    if result.sno is not None and result.sno.python_minimized and result.sno.pipeline is not None:
        payload["sno_minimization"] = _sno_minimization_metadata(result)
    return payload


def _block_status(result: SolarDriverResult) -> dict[str, str]:
    return {
        "low_energy": _low_energy_status(result),
        "borexino_high_energy": "evaluated" if result.borexino_high_energy is not None else "skipped",
        "superk_i": "evaluated" if result.superk_i is not None else "skipped",
        "superk_iii": "evaluated" if result.superk_iii is not None else "skipped",
        "superk_iv": "evaluated" if result.superk_iv is not None else "skipped",
        "sno": _sno_status(result),
    }


def _low_energy_status(result: SolarDriverResult) -> str:
    if result.low_energy is None:
        return "skipped"
    if result.low_energy.chi2 is None:
        return "rates_only_no_chi2"
    return "evaluated"


def _sno_status(result: SolarDriverResult) -> str:
    if result.sno is None:
        return "skipped"
    if result.sno.pipeline is None:
        return "components_only_missing_explicit_rsno"
    if result.sno.python_minimized:
        return "python_minimized"
    return "explicit_rsno"


def _format_optional_float(value: float | None) -> str:
    return "None" if value is None else f"{value:.16g}"


def _notes(result: SolarDriverResult) -> tuple[str, ...]:
    if result.sno is not None and result.sno.python_minimized:
        return PYTHON_SNO_MINIMIZATION_NOTES
    return DEFERRED_NOTES


def _sno_minimization_metadata(result: SolarDriverResult) -> dict[str, Any]:
    if result.sno is None or result.sno.pipeline is None or not result.sno.python_minimized:
        return {
            "sno_minimization_enabled": False,
            "sno_minimization_method": None,
            "rsno_source": "explicit_input",
            "production_global_fit_enabled": False,
            "b8_minimization_enabled": False,
            "total_solar_chi_square_production_enabled": False,
        }
    fit = result.sno.pipeline.fit
    return {
        "sno_minimization_enabled": True,
        "sno_minimization_method": fit.optimizer_method,
        "replacement_role": fit.replacement_role,
        "accepted_python_replacement": fit.caveats["accepted_python_replacement"],
        "fortran_minfcn_objective_ported": fit.caveats["fortran_minfcn_objective_ported"],
        "replaces_minuit_migrad_operationally": fit.caveats["replaces_minuit_migrad_operationally"],
        "rsno_source": "python_minimized",
        "initial_parameters": fit.initial_parameters.as_array().tolist(),
        "fitted_parameters": fit.parameters.as_array().tolist(),
        "rsno": fit.rsno.tolist(),
        "initial_objective": fit.initial_objective,
        "final_objective": fit.final_objective,
        "optimizer_success": fit.success,
        "optimizer_message": fit.message,
        "nfev": fit.nfev,
        "nit": fit.nit,
        "production_global_fit_enabled": False,
        "b8_minimization_enabled": False,
        "total_solar_chi_square_production_enabled": False,
    }


if __name__ == "__main__":
    raise SystemExit(main())
