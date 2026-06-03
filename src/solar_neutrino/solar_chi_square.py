"""Solar chi-square component aggregation.

The original Fortran driver forms the solar chi-square as:

``chi2sk1 + chi2sk3 + chi2sk4 + chi2sno3f + chi2brx + chi2le``

inside the B8-normalization loop. This module makes the equivalent Python
bookkeeping explicit for the supported component terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

SOLAR_CHI2_TERM_ORDER = (
    "superk_i",
    "superk_iii",
    "superk_iv",
    "sno",
    "borexino_high_energy",
    "low_energy",
)


@dataclass(frozen=True)
class SolarChiSquareTerm:
    """Status and value for one solar chi-square component."""

    name: str
    status: str
    value: float | None
    source_status: str
    minimized_by_b8: bool
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "value": self.value,
            "source_status": self.source_status,
            "minimized_by_b8": self.minimized_by_b8,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class SolarChiSquareAggregation:
    """Deterministic solar component aggregation metadata."""

    term_order: tuple[str, ...]
    terms: tuple[SolarChiSquareTerm, ...]
    total: float
    active_term_count: int
    missing_or_deferred_term_count: int
    minimized_by_b8: bool
    caveats: dict[str, bool]

    def as_dict(self) -> dict[str, Any]:
        return {
            "term_order": list(self.term_order),
            "terms": [term.as_dict() for term in self.terms],
            "total": self.total,
            "active_term_count": self.active_term_count,
            "missing_or_deferred_term_count": self.missing_or_deferred_term_count,
            "minimized_by_b8": self.minimized_by_b8,
            "caveats": dict(self.caveats),
        }


def aggregate_solar_chi_square(
    chi2_terms: dict[str, float],
    block_status: dict[str, str],
    *,
    b8_minimization: dict[str, Any] | None = None,
) -> SolarChiSquareAggregation:
    """Aggregate currently available solar chi-square terms in Fortran order."""

    minimized_by_b8 = bool(b8_minimization and b8_minimization.get("enabled"))
    terms = tuple(
        _build_term(name, chi2_terms, block_status, minimized_by_b8=minimized_by_b8)
        for name in SOLAR_CHI2_TERM_ORDER
    )
    active_values = [term.value for term in terms if term.status == "active"]
    total = float(np.sum(active_values, dtype=np.float64)) if active_values else 0.0
    return SolarChiSquareAggregation(
        term_order=SOLAR_CHI2_TERM_ORDER,
        terms=terms,
        total=total,
        active_term_count=len(active_values),
        missing_or_deferred_term_count=sum(1 for term in terms if term.status != "active"),
        minimized_by_b8=minimized_by_b8,
        caveats={
            "solar_experiment_aggregation": True,
        },
    )


def _build_term(
    name: str,
    chi2_terms: dict[str, float],
    block_status: dict[str, str],
    *,
    minimized_by_b8: bool,
) -> SolarChiSquareTerm:
    if name in chi2_terms:
        value = float(chi2_terms[name])
        if not np.isfinite(value):
            raise ValueError(f"chi-square term {name!r} is non-finite")
        return SolarChiSquareTerm(
            name=name,
            status="active",
            value=value,
            source_status=block_status.get(name, "evaluated"),
            minimized_by_b8=minimized_by_b8,
            notes=(),
        )

    source_status = block_status.get(name, "unavailable")
    status, notes = _missing_status(source_status)
    return SolarChiSquareTerm(
        name=name,
        status=status,
        value=None,
        source_status=source_status,
        minimized_by_b8=False,
        notes=notes,
    )


def _sno_boundary_mode(
    aggregation: SolarChiSquareAggregation,
    use_python_sno_minimization: bool,
) -> str:
    sno_terms = [term for term in aggregation.terms if term.name == "sno"]
    sno_term = sno_terms[0] if sno_terms else None
    if use_python_sno_minimization:
        return "python_minimized_opt_in"
    if sno_term is not None and sno_term.status == "active":
        return "explicit_rsno_or_fixed_input"
    return "requires_explicit_rsno_or_python_minimization"


def _missing_status(source_status: str) -> tuple[str, tuple[str, ...]]:
    if source_status == "skipped":
        return "runtime_disabled", ("component disabled by scan/driver configuration",)
    if source_status in {"rates_only_missing_rbe7", "rates_only_no_chi2", "components_only_missing_explicit_rsno"}:
        return "missing_input", ("component was evaluated only partially because required explicit input was missing",)
    if source_status == "unavailable":
        return "unavailable", ("component is not available in this result",)
    return "deferred", (f"component status {source_status!r} is not aggregated",)
