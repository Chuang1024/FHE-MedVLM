"""Fit and validate per-layer/head nonlinearity intervals for Route A.

`python -m route_a.native --calibrate` writes private calibration summaries
(``calibration.json`` and ``calibration.npz``) into the oracle directory.  This
module fits the nonlinearity intervals on the images marked ``calibration`` and
checks the images marked ``holdout`` for:

* out-of-range values (observed holdout extremes outside the fitted interval);
* polynomial approximation error (Chebyshev degree search at a fixed tolerance);
* estimated multiplicative depth, accumulated per block/layer against a
  planning budget (``--max-levels``).

The fit is pure NumPy: no torch, CUDA, checkpoint or network access is needed.
The input summaries are private: keep the oracle directory outside Git.
All numbers here are plaintext planning estimates, never CKKS ciphertexts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

CALIB_SCHEMA = 'route_a.native.calibration.v1'
FIT_SCHEMA = 'route_a.calibration_fit.v1'

# 105-point quantile grid: 0.1%/0.5% and 99.5%/99.9% tails plus 1% steps.
QUANTILES = np.unique(np.concatenate((
    [0.0, 0.001, 0.005],
    np.linspace(0.01, 0.99, 99),
    [0.995, 0.999, 1.0],
))).astype(np.float64)
_QCOUNT = len(QUANTILES)

# Language SwiGLU quantiles use deterministic evenly spaced token rows.  All
# attention, RMSNorm and vision-MLP statistics are exact (no sampling).
LANG_MLP_SAMPLE_ROWS = 16

# Expected Lingshu-32B structure, checked by validate_structure().
VISION_PATCHES = 256
VISION_TOKENS = 64
FULLATT_BLOCKS = (7, 15, 23, 31)
SIDE = 224

DEFAULT_TAIL_QUANTILE = 0.001
DEFAULT_MARGIN = 0.25
DEFAULT_TOLERANCE = 1e-3
DEFAULT_MAX_DEGREE = 64
DEFAULT_MAX_LEVELS = 40
DEFAULT_EPS = 1e-6

# Approximation target functions and error metrics.  ``rel`` is relative error;
# ``abs`` is absolute error; ``scaled_abs`` divides by max(1, |f|), which is
# absolute error for small values and relative error for large values.
ERROR_METRICS = {
    'rsqrt': 'rel',
    'silu': 'scaled_abs',
    'gelu': 'scaled_abs',
    'exp': 'abs',
    'recip': 'rel',
    'identity': 'abs',
}
# Identity entries are range checks only (no polynomial).
OP_DEFINITIONS = (
    # name, calibration.npz source array, target function, note
    ('vision_norm_var', 'vision_norm_var', 'rsqrt', 'vision blocks: norm1/norm2 input variance'),
    ('vision_merger_norm_var', 'vision_merger_norm_var', 'rsqrt', 'merger ln_q input variance'),
    ('lang_norm_var', 'lang_norm_var', 'rsqrt', 'decoder layers: input/post-attention norm input variance'),
    ('lang_final_norm_var', 'lang_final_norm_var', 'rsqrt', 'final model.norm input variance'),
    ('vision_mlp_gate', 'vision_mlp_gate', 'silu', 'vision SwiGLU gate_proj output'),
    ('vision_mlp_up', 'vision_mlp_up', 'identity', 'vision SwiGLU up_proj output (range check)'),
    ('lang_mlp_gate', 'lang_mlp_gate', 'silu', 'decoder SwiGLU gate_proj output'),
    ('lang_mlp_up', 'lang_mlp_up', 'identity', 'decoder SwiGLU up_proj output (range check)'),
    ('vision_merger_gelu', 'vision_merger_gelu', 'gelu', 'merger GELU input'),
    ('vision_attn_score', 'vision_attn_score', 'exp', 'vision pre-softmax scores; exp on [-width, 0]'),
    ('vision_attn_denom', 'vision_attn_denom', 'recip', 'vision softmax row denominator'),
    ('vision_attn_row_sum', 'vision_attn_row_sum', 'identity', 'vision raw score row sums (range check)'),
    ('lang_attn_score', 'lang_attn_score', 'exp', 'decoder pre-softmax scores; exp on [-width, 0]'),
    ('lang_attn_denom', 'lang_attn_denom', 'recip', 'decoder softmax row denominator'),
    ('lang_attn_row_sum', 'lang_attn_row_sum', 'identity', 'decoder raw score row sums (range check)'),
)


def even_rows(total, limit):
    """Deterministic evenly spaced row indices, including first and last row."""
    if not isinstance(total, (int, np.integer)) or total <= 0:
        raise ValueError('total must be a positive integer')
    if not isinstance(limit, (int, np.integer)) or limit <= 0:
        raise ValueError('limit must be a positive integer')
    if total <= limit:
        return list(range(int(total)))
    return sorted({int(round(value)) for value in np.linspace(0, total - 1, int(limit))})


def quantile_index(q):
    """Index of a probability on the fixed quantile grid."""
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError('quantile must be in [0, 1]')
    index = int(np.argmin(np.abs(QUANTILES - q)))
    if abs(QUANTILES[index] - q) > 1e-9:
        raise ValueError(f'quantile {q} is not on the calibration grid')
    return index


def quantile_weights():
    """Trapezoid probability mass represented by each quantile-grid point."""
    weights = np.empty(_QCOUNT, dtype=np.float64)
    weights[0] = (QUANTILES[1] - QUANTILES[0]) / 2
    weights[-1] = (QUANTILES[-1] - QUANTILES[-2]) / 2
    weights[1:-1] = (QUANTILES[2:] - QUANTILES[:-2]) / 2
    return weights / weights.sum()


def _as_values(values, name='values'):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != _QCOUNT:
        raise ValueError(f'{name} must end with the {_QCOUNT}-point quantile grid')
    if not np.isfinite(arr).all():
        raise ValueError(f'{name} contains non-finite values')
    return arr


def fit_interval(calibration, tail=DEFAULT_TAIL_QUANTILE, margin=DEFAULT_MARGIN):
    """Fit an interval from calibration quantile summaries.

    ``calibration`` has shape (n_images, ..., Q).  The raw interval spans the
    requested tail quantiles across calibration images; the fitted interval
    widens both ends by ``margin`` times the raw span.

    Returns ``(raw_low, raw_high, low, high, observed_min, observed_max)``.
    """
    arr = _as_values(calibration, 'calibration')
    ilo, ihi = quantile_index(tail), quantile_index(1.0 - tail)
    if margin < 0 or not np.isfinite(margin):
        raise ValueError('margin must be finite and non-negative')
    raw_low = arr[..., ilo].min(axis=0)
    raw_high = arr[..., ihi].max(axis=0)
    span = raw_high - raw_low
    # Keep a strictly positive domain even for constant slices.
    pad = margin * span + np.maximum(np.abs(raw_high), 1.0) * 1e-9
    return (raw_low, raw_high, raw_low - pad, raw_high + pad,
            arr[..., 0].min(axis=0), arr[..., -1].max(axis=0))


def check_holdout(holdout, low, high):
    """Compare holdout quantile summaries with a fitted interval.

    ``holdout`` has shape (n_holdout, ..., Q); ``low``/``high`` broadcast over
    the leading dimensions.  Observed extremes are the holdout q0/q1 values,
    i.e. the exact min/max of the recorded holdout statistics.  The fraction is
    a trapezoid-weight estimate from the quantile grid, not an exact count.
    """
    arr = _as_values(holdout, 'holdout')
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    observed_min = arr[..., 0].min(axis=0)
    observed_max = arr[..., -1].max(axis=0)
    outside = (arr < low[..., None]) | (arr > high[..., None])
    fraction = (outside.astype(np.float64) * quantile_weights()).sum(axis=-1)
    return {
        'observed_min': observed_min,
        'observed_max': observed_max,
        'out_of_range': (observed_min < low) | (observed_max > high),
        'fraction_mean': fraction.mean(axis=0),
        'fraction_max': fraction.max(axis=0),
    }


def _sigmoid(x):
    # Numerically stable logistic function.
    out = np.empty_like(x, dtype=np.float64)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


_ERF = np.vectorize(math.erf, otypes=[np.float64])


def target_function(name, eps=DEFAULT_EPS):
    """Plaintext scalar target ``f(x)`` used for polynomial fitting."""
    if name == 'rsqrt':
        return lambda x: 1.0 / np.sqrt(np.maximum(x, 0.0) + eps)
    if name == 'silu':
        return lambda x: x * _sigmoid(x)
    if name == 'gelu':
        return lambda x: 0.5 * x * (1.0 + _ERF(x / math.sqrt(2.0)))
    if name == 'exp':
        return lambda x: np.exp(x)
    if name == 'recip':
        return lambda x: 1.0 / x
    raise ValueError(f'no scalar target for {name!r}')


def error_metric(name, approx, actual):
    """Error of ``approx`` against ``actual`` under the function's metric."""
    kind = ERROR_METRICS[name]
    diff = np.abs(np.asarray(approx, dtype=np.float64) - np.asarray(actual, dtype=np.float64))
    if kind == 'rel':
        return float(np.max(diff / np.maximum(np.abs(actual), 1e-12)))
    if kind == 'abs':
        return float(np.max(diff))
    if kind == 'scaled_abs':
        return float(np.max(diff / np.maximum(1.0, np.abs(actual))))
    raise ValueError(kind)


def depth_estimate(degree):
    """Estimated multiplicative depth for a degree-d polynomial, no bootstrap.

    Degree 0/1 (public linear polynomial) consumes no ciphertext level; for
    degree >= 2 this is ``ceil(log2(degree))``, the binary-exponentiation depth
    for the highest power.  Paterson-Stockmeyer depth is the same order.  This
    is a planning estimate; it does not model CKKS scaling or level management.
    """
    if degree is None or degree < 0:
        return None
    if degree <= 1:
        return 0
    return int(math.ceil(math.log2(degree)))


def _chebyshev_coefficients(func, lo, hi, degree):
    k = np.arange(degree + 1, dtype=np.float64)
    nodes = np.cos((2.0 * k + 1.0) * math.pi / (2.0 * (degree + 1)))
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * nodes
    return np.polynomial.chebyshev.chebfit(nodes, func(x), degree)


def _chebyshev_evaluate(coefficients, lo, hi, x):
    z = (2.0 * np.asarray(x, dtype=np.float64) - (lo + hi)) / (hi - lo)
    return np.polynomial.chebyshev.chebval(z, coefficients)


def fit_polynomial(name, lo, hi, tolerance, max_degree, grid_points=1025):
    """Find the lowest Chebyshev degree meeting ``tolerance`` on ``[lo, hi]``.

    Chebyshev interpolation error decreases with degree for these smooth
    targets, so a binary search over the degree avoids the expensive linear
    scan when wide intervals need high degrees.  Returns
    ``(degree or None, error, coefficients or None)``.  When no degree up to
    ``max_degree`` meets the tolerance, the best error among a small geometric
    probe set is returned with ``degree=None``.
    """
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        raise ValueError(f'invalid domain [{lo}, {hi}]')
    if tolerance <= 0 or max_degree < 1:
        raise ValueError('tolerance and max_degree must be positive')
    func = target_function(name)
    grid = np.linspace(lo, hi, int(grid_points))
    actual = func(grid)
    cache = {}

    def evaluate(degree):
        if degree not in cache:
            coefficients = _chebyshev_coefficients(func, lo, hi, degree)
            error = error_metric(name, _chebyshev_evaluate(coefficients, lo, hi, grid), actual)
            cache[degree] = (error, coefficients)
        return cache[degree]

    error, coefficients = evaluate(int(max_degree))
    if error <= tolerance:
        low, high = 1, int(max_degree)
        while low < high:
            middle = (low + high) // 2
            middle_error, _ = evaluate(middle)
            if middle_error <= tolerance:
                high = middle
            else:
                low = middle + 1
        chosen_error, chosen_coefficients = evaluate(low)
        if chosen_error <= tolerance:
            return low, chosen_error, chosen_coefficients
        return int(max_degree), error, coefficients
    best = (error, coefficients)
    probes = [1, 2, 4, 8, 16, 32]
    for degree in probes:
        if degree < int(max_degree):
            probe_error, probe_coefficients = evaluate(degree)
            if probe_error < best[0]:
                best = (probe_error, probe_coefficients)
    return None, best[0], best[1]


def _op_domains(name, low, high, raw_low):
    """Convert a fitted raw-input interval into the polynomial domain.

    Positive-domain functions (rsqrt, reciprocal) never evaluate near a
    singularity: their polynomial domain may be narrower than the coverage
    interval, but never narrower than half the calibration tail lower bound.
    """
    if name == 'exp':
        # Shifted attention scores lie in [-width, 0] where width is the score
        # interval span.  The raw interval still describes score coverage.
        width = np.maximum(high - low, 1e-9)
        return -width, np.zeros_like(width)
    if name == 'rsqrt':
        return np.maximum(np.maximum(low, 0.5 * raw_low), 0.0), np.maximum(high, 1e-12)
    if name == 'recip':
        return np.maximum(np.maximum(low, 0.5 * raw_low), 1e-9), np.maximum(high, 2e-9)
    return low, high


def fit_operation(name, calibration, holdout, tail, margin, tolerance, max_degree):
    """Fit one operation over all leading indices and validate on holdout."""
    calib = _as_values(calibration, name + '.calibration')
    held = _as_values(holdout, name + '.holdout')
    if calib.shape[1:] != held.shape[1:]:
        raise ValueError(f'{name}: calibration and holdout shapes differ')
    leading = calib.shape[1:-1]
    count = int(np.prod(leading)) if leading else 1
    flat_held = held.reshape(held.shape[0], count, _QCOUNT)

    raw_low, raw_high, low, high, observed_min, observed_max = fit_interval(
        calib, tail=tail, margin=margin)
    low = np.asarray(low, dtype=np.float64).reshape(count)
    high = np.asarray(high, dtype=np.float64).reshape(count)
    raw_low = np.asarray(raw_low, dtype=np.float64).reshape(count)
    raw_high = np.asarray(raw_high, dtype=np.float64).reshape(count)
    observed_min = np.asarray(observed_min, dtype=np.float64).reshape(count)
    observed_max = np.asarray(observed_max, dtype=np.float64).reshape(count)

    held_check = check_holdout(held, low.reshape(leading), high.reshape(leading))
    holdout_fraction = held_check['fraction_mean'].reshape(count)
    holdout_fraction_max = held_check['fraction_max'].reshape(count)
    holdout_min = held_check['observed_min'].reshape(count)
    holdout_max = held_check['observed_max'].reshape(count)
    out_of_range = held_check['out_of_range'].reshape(count)

    func = OP_FUNCTIONS[name]
    metric = ERROR_METRICS[func]
    domain_low, domain_high = _op_domains(func, low, high, raw_low)

    degrees = np.full(count, -1, dtype=np.int16)
    depths = np.full(count, -1, dtype=np.int16)
    errors = np.full(count, np.nan, dtype=np.float32)
    holdout_errors = np.full(count, np.nan, dtype=np.float32)
    fitted = np.zeros(count, dtype=bool)

    for index in range(count):
        if func == 'identity':
            degrees[index] = 0
            depths[index] = 0
            errors[index] = 0.0
            holdout_errors[index] = 0.0
            fitted[index] = True
            continue
        degree, error, coefficients = fit_polynomial(
            func, float(domain_low[index]), float(domain_high[index]),
            tolerance=tolerance, max_degree=max_degree)
        errors[index] = error
        if degree is None:
            continue
        degrees[index] = degree
        depths[index] = depth_estimate(degree)
        fitted[index] = True
        if func != 'exp' and coefficients is not None:
            # Evaluate on holdout quantiles that fall inside the polynomial
            # domain.  This is a distribution-based holdout error estimate
            # from the recorded quantile summaries (not raw activations).
            x = flat_held[:, index, :]
            mask = (x >= domain_low[index]) & (x <= domain_high[index])
            if mask.any():
                target = target_function(func)
                approx = _chebyshev_evaluate(coefficients, float(domain_low[index]),
                                             float(domain_high[index]), x[mask])
                actual = target(x[mask])
                holdout_errors[index] = error_metric(func, approx, actual)

    def reshape(values, dtype=None):
        arr = np.asarray(values).reshape(leading)
        if dtype is not None:
            arr = arr.astype(dtype)
        return arr

    result = {
        'name': name,
        'function': func,
        'error_metric': metric,
        'shape': list(leading),
        'count': count,
        'interval_low': reshape(low),
        'interval_high': reshape(high),
        'raw_low': reshape(raw_low),
        'raw_high': reshape(raw_high),
        'observed_min': reshape(observed_min),
        'observed_max': reshape(observed_max),
        'holdout_min': reshape(holdout_min),
        'holdout_max': reshape(holdout_max),
        'holdout_out_of_range': reshape(out_of_range, bool),
        'holdout_fraction_mean': reshape(holdout_fraction),
        'holdout_fraction_max': reshape(holdout_fraction_max),
        'degree': reshape(degrees, np.int16),
        'error': reshape(errors, np.float32),
        'holdout_error': reshape(holdout_errors, np.float32),
        'depth': reshape(depths, np.int16),
        'fitted': reshape(fitted, bool),
        'poly_low': reshape(domain_low),
        'poly_high': reshape(domain_high),
    }
    return result


# Operation name -> target function (declared after target_function).
OP_FUNCTIONS = {name: func for name, _, func, _ in OP_DEFINITIONS}
OP_SOURCES = {name: source for name, source, _, _ in OP_DEFINITIONS}
OP_NOTES = {name: note for name, _, _, note in OP_DEFINITIONS}


def validate_structure(meta, strict=True):
    """Validate the structural metadata recorded beside the calibration stats.

    ``strict=True`` additionally pins the Lingshu-32B dimensions.  Offline
    fixture tests pass ``strict=False`` to exercise the generic checks.
    """
    if meta.get('schema') != CALIB_SCHEMA:
        raise ValueError(f"unexpected calibration schema {meta.get('schema')!r}")
    structure = meta.get('structure')
    if not isinstance(structure, dict):
        raise ValueError('calibration metadata has no structure block')
    required = (
        'side', 'image_grid_thw', 'vision_patches', 'vision_tokens', 'vision_blocks',
        'vision_heads', 'vision_head_dim', 'vision_hidden', 'full_attention_blocks',
        'window_size', 'spatial_merge_size', 'patch_size', 'window_index',
        'cu_window_seqlens', 'cu_seqlens', 'language_layers', 'language_heads', 'kv_heads',
        'language_head_dim', 'language_hidden', 'vocab_size', 'mrope_section',
        'input_length', 'image_positions', 'mrope_position_ids',
    )
    missing = [key for key in required if key not in structure]
    if missing:
        raise ValueError(f'calibration structure is missing keys: {missing}')
    grid = structure['image_grid_thw']
    if (not isinstance(grid, list) or len(grid) != 1 or len(grid[0]) != 3
            or grid[0][0] != 1 or grid[0][1] * grid[0][2] != structure['vision_patches']):
        raise ValueError('image_grid_thw does not match vision_patches')
    merge = int(structure['spatial_merge_size'])
    if structure['vision_tokens'] * merge * merge != structure['vision_patches']:
        raise ValueError('vision_tokens is not patches / merge_size^2')
    if structure['vision_hidden'] != structure['vision_heads'] * structure['vision_head_dim']:
        raise ValueError('vision hidden/heads/head_dim disagree')
    if structure['language_hidden'] != structure['language_heads'] * structure['language_head_dim']:
        raise ValueError('language hidden/heads/head_dim disagree')
    patches = int(structure['vision_patches'])
    window_index = np.asarray(structure['window_index'], dtype=np.int64)
    # window_index permutes the vision_tokens merge groups, one entry per
    # 2x2 merged group; patches themselves are only reordered inside the groups.
    if window_index.shape != (int(structure['vision_tokens']),) or sorted(
            window_index.tolist()) != list(range(int(structure['vision_tokens']))):
        raise ValueError('window_index is not a permutation of the vision tokens')
    cu_window = [int(value) for value in structure['cu_window_seqlens']]
    if (len(cu_window) < 2 or cu_window[0] != 0 or cu_window[-1] != patches
            or any(b <= a for a, b in zip(cu_window, cu_window[1:]))):
        raise ValueError(f'unexpected window boundaries {cu_window}')
    window_side = int(structure['window_size']) // merge // int(structure['patch_size'])
    max_window = window_side * window_side * merge * merge
    if window_side < 1 or any(b - a > max_window for a, b in zip(cu_window, cu_window[1:])):
        raise ValueError(f'window boundaries {cu_window} exceed the {max_window}-patch window capacity')
    cu = [int(value) for value in structure['cu_seqlens']]
    if cu != [0, patches]:
        raise ValueError(f'unexpected full-attention boundaries {cu}')
    fullatt = [int(value) for value in structure['full_attention_blocks']]
    if len(set(fullatt)) != len(fullatt) or any(not 0 <= value < structure['vision_blocks']
                                                for value in fullatt):
        raise ValueError('invalid full-attention block indexes')
    position_ids = np.asarray(structure['mrope_position_ids'], dtype=np.int64)
    if position_ids.ndim != 2 or position_ids.shape[0] != 3:
        raise ValueError('mrope_position_ids must have shape (3, input_length)')
    if structure['input_length'] != position_ids.shape[1]:
        raise ValueError('input_length does not match mrope_position_ids')
    image_positions = [int(value) for value in structure['image_positions']]
    first = image_positions[0] if image_positions else -1
    if (len(image_positions) != structure['vision_tokens']
            or image_positions != list(range(first, first + structure['vision_tokens']))
            or first < 0 or first + structure['vision_tokens'] > structure['input_length']):
        raise ValueError('image positions must be a contiguous vision_tokens span')
    mrope_section = [int(value) for value in structure['mrope_section']]
    if sum(mrope_section) * 2 != structure['language_head_dim']:
        raise ValueError('mrope_section does not cover the language head dimension')
    images = meta.get('images', {})
    calibration = list(images.get('calibration', []))
    holdout = list(images.get('holdout', []))
    if not calibration or not holdout:
        raise ValueError('calibration and holdout image roles must both be non-empty')
    if set(calibration) & set(holdout):
        raise ValueError('calibration and holdout images overlap')

    if strict:
        expected = {
            'side': SIDE, 'image_grid_thw': [[1, 16, 16]], 'vision_patches': VISION_PATCHES,
            'vision_tokens': VISION_TOKENS, 'vision_blocks': 32, 'vision_heads': 16,
            'vision_head_dim': 80, 'vision_hidden': 1280,
            'language_layers': 64, 'language_heads': 40, 'kv_heads': 8,
            'language_head_dim': 128, 'language_hidden': 5120, 'vocab_size': 152064,
            'mrope_section': [16, 24, 24], 'full_attention_blocks': list(FULLATT_BLOCKS),
            'window_size': 112, 'spatial_merge_size': 2, 'patch_size': 14,
            'cu_window_seqlens': [0, 64, 128, 192, 256], 'cu_seqlens': [0, 256],
        }
        for key, value in expected.items():
            if structure.get(key) != value:
                raise ValueError(f'calibration structure mismatch for {key}: '
                                 f'{structure.get(key)!r} != {value!r}')
    return {
        'strict_lingshu': bool(strict),
        'window_index_permutation': True,
        'cu_window_seqlens': cu_window,
        'cu_seqlens': cu,
        'mrope_position_ids_shape': list(position_ids.shape),
        'image_positions': [first, image_positions[-1]],
        'calibration_images': calibration,
        'holdout_images': holdout,
    }


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'cannot serialize {type(value)!r}')


def _dump_json(payload, path):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_value) + '\n',
                    encoding='utf-8')


def _op_summary(name, result, tolerance):
    degree = result['degree']
    error = result['error']
    holdout_error = result['holdout_error']
    fitted = result['fitted']
    out = result['holdout_out_of_range']
    finite_holdout = holdout_error[np.isfinite(holdout_error)]
    flat_error = error.reshape(-1)
    flat_degree = degree.reshape(-1)
    flat_out = out.reshape(-1)
    worst = []
    if flat_error.size:
        order = np.argsort(np.where(np.isfinite(flat_error), flat_error, -1.0))[::-1][:5]
        for index in order:
            if not np.isfinite(flat_error[index]):
                continue
            multi = (np.unravel_index(int(index), result['shape'])
                     if result['shape'] else ())
            worst.append({
                'index': [int(value) for value in multi],
                'error': float(flat_error[index]),
                'degree': int(flat_degree[index]),
            })
    return {
        'shape': result['shape'],
        'count': result['count'],
        'function': result['function'],
        'error_metric': result['error_metric'],
        'note': OP_NOTES[name],
        'error_tolerance': float(tolerance),
        'fitted_count': int(fitted.sum()),
        'unfit_count': int((~fitted).sum()),
        'max_degree': int(flat_degree.max()) if flat_degree.size else 0,
        'max_depth': int(result['depth'].max()) if result['depth'].size else 0,
        'max_error': float(np.nanmax(flat_error)) if np.isfinite(flat_error).any() else None,
        'max_holdout_error': float(finite_holdout.max()) if finite_holdout.size else None,
        'out_of_range_count': int(flat_out.sum()),
        'holdout_fraction_mean': float(result['holdout_fraction_mean'].mean()) if result['count'] else 0.0,
        'holdout_fraction_max': float(result['holdout_fraction_max'].max()) if result['count'] else 0.0,
        'worst_errors': worst,
    }


def _level_budget(results, structure, max_levels):
    """Accumulate estimated depth per vision block and decoder layer."""

    def depth(op, index):
        value = results[op]['depth'][tuple(index)]
        if value < 0 or not results[op]['fitted'][tuple(index)]:
            return None
        return int(value)

    def softmax_depth(prefix, index):
        exp = depth(prefix + '_attn_score', index)
        recip = depth(prefix + '_attn_denom', index)
        return None if exp is None or recip is None else exp + recip

    def sum_or_none(values):
        if any(value is None for value in values):
            return None
        return int(sum(values))

    def softmax_layer(prefix, layer, heads):
        values = [softmax_depth(prefix, (layer, head)) for head in range(heads)]
        if not values or any(value is None for value in values):
            return None
        return max(values)

    vision_blocks = int(structure['vision_blocks'])
    vision_heads = int(structure['vision_heads'])
    vision = []
    for block in range(vision_blocks):
        vision.append(sum_or_none([
            depth('vision_norm_var', (block, 0)),
            depth('vision_norm_var', (block, 1)),
            depth('vision_mlp_gate', (block,)),
            softmax_layer('vision', block, vision_heads),
        ]))
    merger = sum_or_none([
        depth('vision_merger_norm_var', ()),
        depth('vision_merger_gelu', ()),
    ])

    layers = int(structure['language_layers'])
    heads = int(structure['language_heads'])
    decoder = []
    for layer in range(layers):
        decoder.append(sum_or_none([
            depth('lang_norm_var', (layer, 0)),
            depth('lang_norm_var', (layer, 1)),
            depth('lang_mlp_gate', (layer,)),
            softmax_layer('lang', layer, heads),
        ]))
    vision_total = sum_or_none(vision)
    decoder_total = sum_or_none(decoder)
    total = sum_or_none([vision_total, merger, decoder_total])
    within = None
    if max_levels is not None and max_levels > 0:
        within = bool(total is not None and total <= max_levels)
    return {
        'model': ('estimated multiplicative depth without bootstrapping: two rsqrt + one '
                  'silu + max_head(exp + reciprocal) per vision block/decoder layer, '
                  'merger rsqrt + gelu; degrees from the calibrated intervals'),
        'assumed_max_levels': None if max_levels is None else int(max_levels),
        'max_levels_note': ('planning placeholder; replace with the level budget of the chosen '
                            'CKKS parameter set; 0 disables the check'),
        'vision_blocks': vision,
        'vision_merger': merger,
        'vision_total': vision_total,
        'decoder_layers': decoder,
        'decoder_total': decoder_total,
        'total': total,
        'within_budget': within,
    }


def run_fit(oracle, out_dir=None, tail=DEFAULT_TAIL_QUANTILE, margin=DEFAULT_MARGIN,
            tolerance=DEFAULT_TOLERANCE, max_degree=DEFAULT_MAX_DEGREE,
            max_levels=DEFAULT_MAX_LEVELS, strict_structure=True):
    """Fit all operations from ``oracle/calibration.*`` and write fit artifacts.

    By default the fit artifacts go to the sibling ``<oracle>-fit`` directory so
    the oracle directory and its immutable manifest stay untouched.
    """
    started = time.perf_counter()
    oracle = Path(oracle)
    out_dir = (oracle.parent / (oracle.name + '-fit')) if out_dir is None else Path(out_dir)
    if (oracle / 'manifest.json').is_file() and out_dir.resolve().is_relative_to(oracle.resolve()):
        raise ValueError('refusing to write fit artifacts into the immutable oracle directory; '
                         'use the default sibling output or --out outside the oracle')
    calibration_json = oracle / 'calibration.json'
    calibration_npz = oracle / 'calibration.npz'
    if not calibration_json.is_file() or not calibration_npz.is_file():
        raise FileNotFoundError('run `python -m route_a.native --calibrate` first')
    meta = json.loads(calibration_json.read_text(encoding='utf-8'))
    structure_check = validate_structure(meta, strict=strict_structure)
    with np.load(calibration_npz, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if 'quantiles' not in arrays or not np.allclose(arrays['quantiles'], QUANTILES, atol=1e-7):
        raise ValueError('calibration quantile grid does not match calibrate.py')
    roles = meta.get('images', {})
    calibration_names = list(roles.get('calibration', []))
    holdout_names = list(roles.get('holdout', []))
    order = list(roles.get('order', calibration_names + holdout_names))
    if not calibration_names or not holdout_names:
        raise ValueError('calibration and holdout roles are both required')
    calib_index = [order.index(name) for name in calibration_names]
    holdout_index = [order.index(name) for name in holdout_names]

    results = {}
    for name, source, func, _ in OP_DEFINITIONS:
        if source not in arrays:
            raise KeyError(f'calibration array {source!r} is missing')
        values = arrays[source]
        if values.shape[0] != len(order):
            raise ValueError(f'{source}: image axis does not match the image order')
        results[name] = fit_operation(
            name, values[calib_index], values[holdout_index],
            tail=tail, margin=margin, tolerance=tolerance, max_degree=max_degree)

    structure_meta = meta['structure']
    level_budget = _level_budget(results, structure_meta, max_levels)

    out_of_range_entries = []
    out_of_range_total = 0
    for name, result in results.items():
        flat = result['holdout_out_of_range'].reshape(-1)
        indices = np.nonzero(flat)[0]
        out_of_range_total += int(indices.size)
        for index in indices:
            if len(out_of_range_entries) >= 50:
                break
            multi = np.unravel_index(int(index), result['shape']) if result['shape'] else ()
            out_of_range_entries.append({
                'op': name,
                'index': [int(value) for value in multi],
                'interval': [float(result['interval_low'].reshape(-1)[index]),
                             float(result['interval_high'].reshape(-1)[index])],
                'holdout': [float(result['holdout_min'].reshape(-1)[index]),
                            float(result['holdout_max'].reshape(-1)[index])],
            })

    error_ok = True
    holdout_error_ok = True
    for name, result in results.items():
        if not bool(result['fitted'].all()):
            error_ok = False
        finite = result['holdout_error'][np.isfinite(result['holdout_error'])]
        if finite.size and float(finite.max()) > tolerance:
            holdout_error_ok = False
    out_of_range_ok = out_of_range_total == 0
    budget_ok = level_budget['within_budget']
    checks = {
        'out_of_range_ok': bool(out_of_range_ok),
        'error_ok': bool(error_ok),
        'holdout_error_ok': bool(holdout_error_ok),
        'level_budget_ok': budget_ok,
        'all_ok': bool(out_of_range_ok and error_ok and holdout_error_ok
                       and (budget_ok is not False)),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    fit_npz = out_dir / 'calibration_fit.npz'
    payload = {
        'quantiles': QUANTILES.astype(np.float32),
        'operations': np.array([name for name, _, _, _ in OP_DEFINITIONS]),
        'sources': np.array([source for _, source, _, _ in OP_DEFINITIONS]),
    }
    for name, result in results.items():
        for key in ('interval_low', 'interval_high', 'raw_low', 'raw_high',
                    'observed_min', 'observed_max', 'holdout_min', 'holdout_max',
                    'holdout_out_of_range', 'holdout_fraction_mean', 'holdout_fraction_max',
                    'degree', 'error', 'holdout_error', 'depth', 'fitted', 'poly_low', 'poly_high'):
            payload[f'{name}__{key}'] = np.asarray(result[key])
    np.savez_compressed(fit_npz, **payload)

    fit_json = out_dir / 'calibration_fit.json'
    op_summaries = {name: _op_summary(name, result, tolerance) for name, result in results.items()}
    payload = {
        'schema': FIT_SCHEMA,
        'private': True,
        'elapsed_s': round(time.perf_counter() - started, 3),
        'source': {
            'calibration_json_sha256': _sha256_file(calibration_json),
            'calibration_npz_sha256': _sha256_file(calibration_npz),
            'images': {'calibration': calibration_names, 'holdout': holdout_names},
        },
        'parameters': {
            'tail_quantile': tail,
            'margin': margin,
            'error_tolerance': tolerance,
            'max_degree': max_degree,
            'max_levels': max_levels,
            'eps': DEFAULT_EPS,
            'quantile_grid': QUANTILES.tolist(),
            'sampling': meta.get('sampling', {}),
        },
        'structure_check': structure_check,
        'operations': op_summaries,
        'holdout': {
            'out_of_range_count': int(out_of_range_total),
            'out_of_range_entries_capped_at_50': out_of_range_entries,
        },
        'level_budget': level_budget,
        'checks': checks,
        'fit_npz': {
            'file': fit_npz.name,
            'sha256': _sha256_file(fit_npz),
            'bytes': fit_npz.stat().st_size,
        },
        'note': ('Plaintext calibration planning output. Intervals and degrees come from '
                 'synthetic calibration images; holdout checks use recorded quantile '
                 'summaries, not raw activations. No CKKS measurement is claimed here.'),
    }
    _dump_json(payload, fit_json)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--oracle', type=Path, required=True,
                        help='oracle directory created by route_a.native --calibrate')
    parser.add_argument('--out', type=Path,
                        help='output directory (default: sibling <oracle>-fit; keeps the oracle manifest immutable)')
    parser.add_argument('--tail-quantile', type=float, default=DEFAULT_TAIL_QUANTILE,
                        help=f'tail quantile for the raw interval (default {DEFAULT_TAIL_QUANTILE})')
    parser.add_argument('--margin', type=float, default=DEFAULT_MARGIN,
                        help=f'fractional margin added to each side (default {DEFAULT_MARGIN})')
    parser.add_argument('--tolerance', type=float, default=DEFAULT_TOLERANCE,
                        help=f'polynomial error tolerance (default {DEFAULT_TOLERANCE})')
    parser.add_argument('--max-degree', type=int, default=DEFAULT_MAX_DEGREE,
                        help=f'maximum Chebyshev degree (default {DEFAULT_MAX_DEGREE})')
    parser.add_argument('--max-levels', type=int, default=DEFAULT_MAX_LEVELS,
                        help=f'assumed multiplicative depth budget; 0 disables (default {DEFAULT_MAX_LEVELS})')
    parser.add_argument('--strict', action='store_true',
                        help='exit with status 2 if any holdout/error/budget check fails')
    args = parser.parse_args(argv)
    out_dir = args.out
    if out_dir is None:
        out_dir = args.oracle.parent / (args.oracle.name + '-fit')
    if out_dir.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error('use an output directory outside the checkout')
    if args.max_levels < 0:
        parser.error('--max-levels must be non-negative')
    payload = run_fit(args.oracle, out_dir=out_dir, tail=args.tail_quantile,
                      margin=args.margin, tolerance=args.tolerance,
                      max_degree=args.max_degree, max_levels=args.max_levels)
    budget = payload['level_budget']
    summary = {
        'stage': 'calibration_fit_plaintext_only',
        'checks': payload['checks'],
        'level_budget': {
            'assumed_max_levels': budget['assumed_max_levels'],
            'vision_total': budget['vision_total'],
            'vision_merger': budget['vision_merger'],
            'decoder_total': budget['decoder_total'],
            'total': budget['total'],
            'within_budget': budget['within_budget'],
        },
        'holdout_out_of_range_count': payload['holdout']['out_of_range_count'],
        'elapsed_s': payload['elapsed_s'],
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.strict and not payload['checks']['all_ok']:
        raise SystemExit(2)
    return payload


if __name__ == '__main__':
    main()
