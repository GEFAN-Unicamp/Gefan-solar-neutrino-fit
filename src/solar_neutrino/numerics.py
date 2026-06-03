"""Numerical compatibility helpers for legacy scientific routines.

Only the observed one-dimensional ``divdif``, multidimensional interpolation
``fint``, composite Simpson ``simps``, and matrix inversion ``rinv`` usage is
implemented here. This module does not implement minimization, oscillation
probabilities, detector rates, chi-square calculations, or Earth propagation.

The Fortran call shape used throughout the root code is:

```
value = divdif(y_values, x_values, n_points, x_query, order)
```

Observed ``order`` values are 1, 2, and 3. This module interprets that argument
as the local polynomial degree and uses ``order + 1`` nearest grid points.

The Fortran ``simps`` call shape used in root-level routines is:

```
integral = simps(values, lower_bound, upper_bound, n_intervals)
```

Observed root-level calls use even ``n_intervals`` values and arrays populated
from index ``0`` through ``n_intervals``. This module therefore implements only
the composite Simpson 1/3 rule on a uniform grid using the first
``n_intervals + 1`` values.

The Fortran ``fint`` call shape used in root-level routines is:

```
value = fint(n_dimensions, query, n_axis_points, packed_axes, values)
```

Observed active calls include multidimensional table lookup. This
implementation treats ``packed_axes`` as
consecutive axis grids and evaluates multilinear interpolation over arrays in
Fortran axis order.

The Fortran ``rinv`` call shape used in root-level routines is:

```
call rinv(n, matrix, leading_dimension, integer_workspace, ifail)
```

Observed calls invert covariance-like square matrices in place and then use the
overwritten matrix directly in quadratic chi-square sums. The integer workspace
is not read afterward, and ``ifail`` is not checked in the original routines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


SUPPORTED_DIVDIF_ORDERS = frozenset({1, 2, 3})


@dataclass(frozen=True)
class RInvResult:
    """Result of the constrained ``rinv`` compatibility helper."""

    inverse: np.ndarray
    ir: np.ndarray
    ifail: int


def divdif(
    y_values: np.ndarray,
    x_values: np.ndarray,
    n_points: int,
    x_query: float,
    order: int,
    *,
    allow_extrapolation: bool = False,
) -> float:
    """Evaluate a local divided-difference interpolation.

    Args:
        y_values: Function values corresponding to ``x_values``.
        x_values: One-dimensional strictly monotonic grid. Increasing and
            decreasing grids are both accepted because the Fortran code later
            interpolates probability arrays on decreasing energy grids.
        n_points: Number of leading entries to use, matching the third
            Fortran ``divdif`` argument.
        x_query: Interpolation coordinate.
        order: Observed Fortran order argument. Supported values are 1, 2, 3.
            This implementation treats it as polynomial degree and uses
            ``order + 1`` nearest grid nodes.
        allow_extrapolation: Disabled by default for deterministic boundary
            handling.

    Returns:
        Interpolated scalar value as ``float``.

    Raises:
        ValueError: If inputs are not one-dimensional, not monotonic, outside
            the supported order set, or would require extrapolation.

    Notes:
        The current choice is intentionally explicit and restricted to observed
        repository call patterns.
    """

    if order not in SUPPORTED_DIVDIF_ORDERS:
        raise ValueError(f"unsupported divdif order {order}; expected one of {sorted(SUPPORTED_DIVDIF_ORDERS)}")
    if n_points <= order:
        raise ValueError(f"n_points={n_points} is too small for order={order}")

    x = np.asarray(x_values, dtype=np.float64)[:n_points]
    y = np.asarray(y_values, dtype=np.float64)[:n_points]
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("divdif expects one-dimensional x and y arrays")
    if x.shape != y.shape:
        raise ValueError(f"x/y shape mismatch: {x.shape} != {y.shape}")
    if x.size != n_points:
        raise ValueError(f"requested n_points={n_points}, but only {x.size} points are available")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(x_query):
        raise ValueError("divdif inputs must be finite")

    x_sorted, y_sorted = _monotonic_sorted_xy(x, y)
    x_min = x_sorted[0]
    x_max = x_sorted[-1]
    if not allow_extrapolation and (x_query < x_min or x_query > x_max):
        raise ValueError(
            f"x_query={x_query} is outside [{x_min}, {x_max}]; "
            "extrapolation is disabled"
        )

    return _divdif_sorted_eval(
        y_sorted,
        x_sorted,
        n_points,
        x_query,
        order,
        allow_extrapolation=allow_extrapolation,
    )


def divdif_prechecked(
    y_values: np.ndarray,
    x_values: np.ndarray,
    n_points: int,
    x_query: float,
    order: int,
    *,
    allow_extrapolation: bool = False,
    increasing: bool = True,
) -> float:
    """Fast local interpolation for already-validated monotonic arrays.

    This helper preserves the same local Newton interpolation used by
    ``divdif`` but skips shape, dtype, finite-value, and monotonicity checks.
    Use it only for immutable cached tables or freshly validated probability
    grids whose axis direction is already known.
    """

    if increasing:
        return _divdif_sorted_eval(
            y_values,
            x_values,
            n_points,
            x_query,
            order,
            allow_extrapolation=allow_extrapolation,
        )
    return _divdif_sorted_eval(
        y_values[:n_points][::-1],
        x_values[:n_points][::-1],
        n_points,
        x_query,
        order,
        allow_extrapolation=allow_extrapolation,
    )


def _divdif_sorted_eval(
    y_sorted: np.ndarray,
    x_sorted: np.ndarray,
    n_points: int,
    x_query: float,
    order: int,
    *,
    allow_extrapolation: bool,
) -> float:
    node_count = order + 1
    x_min = x_sorted[0]
    x_max = x_sorted[n_points - 1]
    if not allow_extrapolation and (x_query < x_min or x_query > x_max):
        raise ValueError(
            f"x_query={x_query} is outside [{x_min}, {x_max}]; "
            "extrapolation is disabled"
        )

    insertion = int(np.searchsorted(x_sorted[:n_points], x_query, side="left"))
    if insertion < n_points and x_sorted[insertion] == x_query:
        return float(y_sorted[insertion])

    if node_count > n_points:
        raise ValueError("not enough grid points for requested interpolation order")
    start = insertion - node_count // 2
    start = max(0, min(start, n_points - node_count))
    stop = start + node_count
    return float(_newton_divided_difference_eval(x_sorted[start:stop], y_sorted[start:stop], x_query))


def simps(values: np.ndarray, lower_bound: float, upper_bound: float, n_intervals: int) -> float:
    """Composite Simpson integration compatible with observed Fortran calls.

    Args:
        values: One-dimensional array whose leading entries correspond to the
            uniform samples from ``lower_bound`` through ``upper_bound``.
            Observed Fortran arrays are commonly dimensioned ``0:n`` and passed
            as ``simps(array, a, b, n)``.
        lower_bound: Integration lower bound.
        upper_bound: Integration upper bound.
        n_intervals: Number of equal-width intervals. Only positive even counts
            are supported because all observed root-level calls use even counts.

    Returns:
        Composite Simpson 1/3 integral as ``float``.

    Raises:
        ValueError: If the input shape, bounds, interval count, or values are
            outside the observed supported patterns.

    Notes:
        The current implementation intentionally rejects odd interval counts
        rather than guessing an endpoint convention.
    """

    if not isinstance(n_intervals, int):
        raise ValueError("n_intervals must be an integer")
    if n_intervals <= 0:
        raise ValueError("n_intervals must be positive")
    if n_intervals % 2 != 0:
        raise ValueError("simps currently supports only even n_intervals observed in the Fortran code")
    if not np.isfinite(lower_bound) or not np.isfinite(upper_bound):
        raise ValueError("integration bounds must be finite")
    if lower_bound == upper_bound:
        return 0.0

    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("simps expects a one-dimensional values array")
    required_points = n_intervals + 1
    if y.size < required_points:
        raise ValueError(
            f"simps requires at least {required_points} values for n_intervals={n_intervals}; "
            f"got {y.size}"
        )

    y = y[:required_points]
    if not np.isfinite(y).all():
        raise ValueError("simps values must be finite")

    step = (upper_bound - lower_bound) / float(n_intervals)
    odd_sum = np.sum(y[1:n_intervals:2])
    even_sum = np.sum(y[2:n_intervals:2])
    return float(step / 3.0 * (y[0] + y[n_intervals] + 4.0 * odd_sum + 2.0 * even_sum))


def fint(
    n_dimensions: int,
    query: np.ndarray,
    n_axis_points: np.ndarray,
    packed_axes: np.ndarray,
    values: np.ndarray,
    *,
    allow_extrapolation: bool = False,
) -> float:
    """Evaluate observed regular-grid interpolation patterns.

    Args:
        n_dimensions: Number of interpolation dimensions. Only 2 and 3 are
            supported because those are the observed repository call patterns.
        query: Query coordinates, equivalent to Fortran ``x2e`` or ``xkl``.
        n_axis_points: Number of grid points on each axis, equivalent to
            Fortran ``na2e`` or ``nakl``.
        packed_axes: Axis values packed consecutively, matching Fortran
            ``a2e``/``akl``: axis 1, then axis 2, and so on.
        values: Grid values. A multidimensional array in logical Fortran axis
            order is accepted directly. A one-dimensional array is reshaped
            using Fortran order to preserve column-major layout.
        allow_extrapolation: Disabled by default for deterministic boundary
            handling.

    Returns:
        Multilinear interpolation result as ``float``.

    Raises:
        ValueError: If dimensionality, axes, value layout, or query bounds are
            outside the observed supported patterns.

    Notes:
        This helper is intentionally restricted to the repository's active 2D
        and 3D calls.
    """

    if n_dimensions not in {2, 3}:
        raise ValueError("fint currently supports only the observed 2D and 3D call patterns")

    npts = np.asarray(n_axis_points, dtype=np.int64)[:n_dimensions]
    xq = np.asarray(query, dtype=np.float64)[:n_dimensions]
    axes_flat = np.asarray(packed_axes, dtype=np.float64)
    if npts.shape != (n_dimensions,):
        raise ValueError(f"n_axis_points must provide {n_dimensions} entries")
    if xq.shape != (n_dimensions,):
        raise ValueError(f"query must provide {n_dimensions} entries")
    if np.any(npts < 2):
        raise ValueError("each fint axis must contain at least two points")
    if not np.isfinite(xq).all():
        raise ValueError("fint query values must be finite")

    axes = _unpack_fint_axes(n_dimensions, npts, axes_flat)
    grid = _prepare_fint_values(values, tuple(int(n) for n in npts))

    brackets = [
        _axis_bracket(axis, float(xq[axis_index]), allow_extrapolation=allow_extrapolation)
        for axis_index, axis in enumerate(axes)
    ]

    result = 0.0
    for corner in np.ndindex(*(2,) * n_dimensions):
        weight = 1.0
        index: list[int] = []
        for axis_index, side in enumerate(corner):
            low_index, fraction = brackets[axis_index]
            if side == 0:
                weight *= 1.0 - fraction
                index.append(low_index)
            else:
                weight *= fraction
                index.append(low_index + 1)
        result += weight * grid[tuple(index)]
    return float(result)


def rinv(
    matrix: np.ndarray,
    n: int | None = None,
    leading_dimension: int | None = None,
    *,
    overwrite: bool = False,
    raise_on_failure: bool = False,
) -> RInvResult:
    """Invert the observed covariance-like matrices used by Fortran ``rinv``.

    Args:
        matrix: Matrix containing at least the leading ``n`` by ``n`` block.
        n: Matrix dimension from the first Fortran argument. If omitted, the
            full square input matrix size is used.
        leading_dimension: Fortran leading dimension argument. Observed calls
            pass the same value as ``n``; larger values are accepted only when
            the input contains a large enough leading block.
        overwrite: If true, overwrite the leading ``n`` by ``n`` block of the
            provided array with the inverse, matching Fortran's in-place usage.
        raise_on_failure: If true, singular or invalid inversions raise
            ``numpy.linalg.LinAlgError``. Otherwise a result with ``ifail=1``
            and a NaN-filled inverse is returned.

    Returns:
        ``RInvResult`` with the inverse, an integer workspace placeholder, and
        ``ifail`` status. ``ifail=0`` means inversion succeeded.

    Notes:
        The root Fortran routines do not inspect ``ir`` or ``ifail`` after
        calling ``rinv``.
    """

    raw = np.asarray(matrix, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError("rinv expects a two-dimensional matrix")
    if n is None:
        if raw.shape[0] != raw.shape[1]:
            raise ValueError("rinv requires n for non-square arrays")
        n = raw.shape[0]
    if not isinstance(n, int):
        raise ValueError("rinv n must be an integer")
    if n <= 0:
        raise ValueError("rinv n must be positive")
    if leading_dimension is None:
        leading_dimension = n
    if not isinstance(leading_dimension, int):
        raise ValueError("rinv leading_dimension must be an integer")
    if leading_dimension < n:
        raise ValueError("rinv leading_dimension must be at least n")
    if raw.shape[0] < leading_dimension or raw.shape[1] < n:
        raise ValueError(
            "rinv matrix shape is too small for the requested leading dimension "
            f"and n: shape={raw.shape}, leading_dimension={leading_dimension}, n={n}"
        )

    block = raw[:n, :n]
    ir = np.zeros(n, dtype=np.int64)
    if not np.isfinite(block).all():
        if raise_on_failure:
            raise np.linalg.LinAlgError("rinv input contains non-finite values")
        return RInvResult(inverse=np.full((n, n), np.nan, dtype=np.float64), ir=ir, ifail=1)

    try:
        inverse = np.linalg.inv(block)
    except np.linalg.LinAlgError:
        if raise_on_failure:
            raise
        return RInvResult(inverse=np.full((n, n), np.nan, dtype=np.float64), ir=ir, ifail=1)

    if overwrite:
        if not isinstance(matrix, np.ndarray):
            raise ValueError("rinv overwrite=True requires a NumPy array input")
        if not np.issubdtype(matrix.dtype, np.floating):
            raise ValueError("rinv overwrite=True requires a floating-point NumPy array")
        matrix[:n, :n] = inverse

    return RInvResult(inverse=inverse, ir=ir, ifail=0)


def _monotonic_sorted_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = np.diff(x)
    if np.all(dx > 0):
        return x, y
    if np.all(dx < 0):
        return x[::-1], y[::-1]
    raise ValueError("x_values must be strictly monotonic")


def _nearest_window_indices(x_sorted: np.ndarray, x_query: float, node_count: int) -> np.ndarray:
    if node_count > x_sorted.size:
        raise ValueError("not enough grid points for requested interpolation order")

    insertion = int(np.searchsorted(x_sorted, x_query, side="left"))
    start = insertion - node_count // 2
    start = max(0, min(start, x_sorted.size - node_count))
    return np.arange(start, start + node_count)


def _newton_divided_difference_eval(x_nodes: np.ndarray, y_nodes: np.ndarray, x_query: float) -> float:
    coefficients = np.array(y_nodes, dtype=np.float64, copy=True)
    for level in range(1, x_nodes.size):
        denominator = x_nodes[level:] - x_nodes[:-level]
        coefficients[level:] = (coefficients[level:] - coefficients[level - 1 : -1]) / denominator

    value = coefficients[-1]
    for index in range(x_nodes.size - 2, -1, -1):
        value = coefficients[index] + (x_query - x_nodes[index]) * value
    return float(value)


def _unpack_fint_axes(n_dimensions: int, npts: np.ndarray, packed_axes: np.ndarray) -> list[np.ndarray]:
    total_points = int(np.sum(npts))
    if packed_axes.ndim != 1:
        raise ValueError("fint packed_axes must be one-dimensional")
    if packed_axes.size < total_points:
        raise ValueError(f"fint packed_axes requires at least {total_points} values; got {packed_axes.size}")

    axes: list[np.ndarray] = []
    start = 0
    for axis_index in range(n_dimensions):
        stop = start + int(npts[axis_index])
        axis = packed_axes[start:stop]
        if not np.isfinite(axis).all():
            raise ValueError("fint axes must contain only finite values")
        if not np.all(np.diff(axis) > 0):
            raise ValueError("fint currently supports only strictly increasing axes")
        axes.append(axis)
        start = stop
    return axes


def _prepare_fint_values(values: np.ndarray, expected_shape: tuple[int, ...]) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64)
    expected_size = int(np.prod(expected_shape))
    if raw.ndim == 1:
        if raw.size != expected_size:
            raise ValueError(f"flat fint values require {expected_size} entries; got {raw.size}")
        grid = raw.reshape(expected_shape, order="F")
    else:
        if raw.shape != expected_shape:
            raise ValueError(f"fint values shape {raw.shape} does not match expected {expected_shape}")
        grid = raw
    if not np.isfinite(grid).all():
        raise ValueError("fint values must contain only finite values")
    return grid


def _axis_bracket(axis: np.ndarray, x_query: float, *, allow_extrapolation: bool) -> tuple[int, float]:
    if not np.isfinite(x_query):
        raise ValueError("fint query values must be finite")

    if not allow_extrapolation and (x_query < axis[0] or x_query > axis[-1]):
        raise ValueError(
            f"fint query value {x_query} is outside [{axis[0]}, {axis[-1]}]; "
            "extrapolation is disabled"
        )

    insertion = int(np.searchsorted(axis, x_query, side="left"))
    if insertion == 0:
        low_index = 0
    elif insertion >= axis.size:
        low_index = axis.size - 2
    elif axis[insertion] == x_query:
        low_index = insertion - 1
    else:
        low_index = insertion - 1

    x0 = axis[low_index]
    x1 = axis[low_index + 1]
    fraction = (x_query - x0) / (x1 - x0)
    return low_index, float(fraction)
