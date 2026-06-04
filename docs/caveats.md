# Caveats

## Numerical Equivalence

The public package does not claim byte-for-byte equivalence to legacy executable outputs. Some numerical helpers reproduce the observed calling patterns used by the legacy workflow, but direct CERNLIB/MATHLIB equivalence is not claimed.

## SNO Fit

The SNO nuisance-parameter fit is performed with a Python/SciPy optimizer. It is the supported Python implementation for this package, but direct MINUIT/MIGRAD equivalence is not claimed.

## Runtime Optimizations

The implementation includes internal runtime optimizations for data loading,
interpolation, and probability-grid reuse. These optimizations are intended to
preserve numerical behavior while leaving public CLI/API behavior and CSV/JSON
output formats unchanged.
