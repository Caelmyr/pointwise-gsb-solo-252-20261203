"""Motion over original shutter windows.

Reconstruct the ordered entry/exit times of one travelling foreground paddle
through a telecentric read aperture from the *fill fraction* of original
shutter gates.  A gate that hides both edges of the transit only records the
fraction of its own duration in which the foreground interval overlaps it;
two independent originals (wide calibrated long gates, and short gates moved
onto the actual edges) are reconciled to a single continuous foreground
interval per aperture using their original phases, true shutter endpoints and
the native enclosure witnesses.

All timing is returned in milliseconds relative to each recorded physical
trigger, matching the work card.  The small-signal optical zero of the bench
receivers is calibrated to zero, so the work pack runs with
``phase_correction=off`` and never borrows another visit's phase reference.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .detector import calibrate, observe
from .geometry import Box
from .instrument import ray_components
from .layers import Reason, mark
from .native import InputError, float_value
from .ranging import extract

MS = 1000.0


def _box(option, shape, label):
    if not isinstance(option, list) or len(option) != 4:
        raise InputError(f"{label} needs native [left, top, right exclusive, bottom exclusive] coordinates.")
    return Box.parse(option, shape)


def _window_mean(capture, detector, gate_index, box):
    """Mean calibrated level and its standard error over one native window."""
    signal = observe(capture, detector, gate_index)
    region = box.slices()
    values = signal.value[region]
    valid = signal.valid[region]
    observed = values[valid]
    if observed.size == 0:
        return None
    variance = signal.variance[region][valid]
    mean = float(observed.mean())
    # Mean-of-pixels variance: detector variance propagation, bounded below by
    # the observed spatial scatter so a response gradient across the
    # telecentric window cannot make the witness look unrealistically precise.
    propagated = float(variance.sum() / observed.size**2)
    spatial = float(observed.var(ddof=1) / observed.size) if observed.size > 1 else 0.0
    return mean, float(np.sqrt(max(propagated, spatial))), int(observed.size), int(valid.size)


@dataclass(frozen=True)
class GateFill:
    source: str
    counter: int
    frequency_hz: int
    phase_degrees: float
    start_ms: float
    stop_ms: float
    duration_ms: float
    near_adu: float
    far_adu: float
    contrast_adu: float
    measured_adu: float
    fraction: float
    fraction_sd: float
    overlap_ms: float
    supported_pixels: int
    window_pixels: int
    status: str
    reason: str | None

    def public(self):
        return {
            'source_visit': self.source, 'native_gate_counter': self.counter,
            'frequency_hz': self.frequency_hz, 'native_phase_degrees': self.phase_degrees,
            'gate_start_ms': self.start_ms, 'gate_stop_ms': self.stop_ms,
            'gate_duration_ms': self.duration_ms,
            'same_shutter_paddle_reference_adu': self.near_adu,
            'same_shutter_background_reference_adu': self.far_adu,
            'reference_contrast_adu': self.contrast_adu,
            'calibrated_gate_level_adu': self.measured_adu,
            'measured_gate_fill_fraction': self.fraction,
            'gate_fill_fraction_sd': self.fraction_sd,
            'measured_foreground_overlap_ms': self.overlap_ms,
            'supported_window_pixels': self.supported_pixels, 'window_pixels': self.window_pixels,
            'status': self.status, 'unresolved_reason': self.reason,
        }


def gate_fill(capture, detector, gate_index, aperture, near_window, far_window, minimum_contrast_adu):
    """Read one original gate's paddle fill fraction from same-phase references."""
    gate = capture.gates['camera'][gate_index]
    target = _window_mean(capture, detector, gate_index, aperture)
    near = _window_mean(capture, detector, gate_index, near_window)
    far = _window_mean(capture, detector, gate_index, far_window)
    base = {
        'source': capture.title, 'counter': gate.counter, 'frequency_hz': gate.frequency_hz,
        'phase_degrees': gate.phase_degrees, 'start_ms': gate.start_s * MS,
        'stop_ms': gate.stop_s * MS, 'duration_ms': gate.duration_s * MS,
    }
    if target is None or near is None or far is None:
        return GateFill(**base, near_adu=float('nan'), far_adu=float('nan'),
                        contrast_adu=float('nan'), measured_adu=float('nan'),
                        fraction=float('nan'), fraction_sd=float('nan'), overlap_ms=float('nan'),
                        supported_pixels=0 if target is None else target[2],
                        window_pixels=0 if target is None else target[3],
                        status='unresolved',
                        reason='no supported detector path in gate or pure reference window')
    measured, measured_se, n_supported, n_window = target
    near_level, near_se, _, _ = near
    far_level, far_se, _, _ = far
    contrast = near_level - far_level
    if abs(contrast) < float_value(minimum_contrast_adu, 'Minimum pure reference contrast', 0.0, 1e6):
        return GateFill(**base, near_adu=near_level, far_adu=far_level, contrast_adu=contrast,
                        measured_adu=measured, fraction=float('nan'), fraction_sd=float('nan'),
                        overlap_ms=float('nan'), supported_pixels=n_supported, window_pixels=n_window,
                        status='unresolved',
                        reason='same-shutter pure references lose distinguishable phase contrast')
    fraction = (measured - far_level) / contrast
    denominator = contrast**2
    fraction_sd = float(np.sqrt(
        measured_se**2 / denominator
        + ((measured - near_level) / denominator)**2 * far_se**2
        + ((far_level - measured) / denominator)**2 * near_se**2))
    return GateFill(**base, near_adu=near_level, far_adu=far_level, contrast_adu=contrast,
                    measured_adu=measured, fraction=float(fraction), fraction_sd=fraction_sd,
                    overlap_ms=float(fraction * gate.duration_s * MS),
                    supported_pixels=n_supported, window_pixels=n_window,
                    status='measured', reason=None)


def _overlap_ms(entry_ms, exit_ms, start_ms, stop_ms):
    return max(0.0, min(stop_ms, exit_ms) - max(start_ms, entry_ms))


def _short_gate_limit(capture):
    physical = sorted({gate.duration_s for gate in capture.gates['camera']})
    return physical[0] * 1.5


def _mixed_gate_indices(capture):
    limit = _short_gate_limit(capture)
    return [index for index, gate in enumerate(capture.gates['camera']) if gate.duration_s > limit]


def _residuals(parameters, starts, stops, durations, fractions):
    entry, exit_ms = parameters
    return np.array([
        _overlap_ms(entry, exit_ms, starts[index], stops[index]) / durations[index] - fractions[index]
        for index in range(len(fractions))])


def _jacobian(parameters, residual_function):
    step = 1e-3
    residual_size = len(residual_function(parameters))
    jacobian = np.zeros((residual_size, 2))
    for column in range(2):
        delta = np.array([0.0, 0.0])
        delta[column] = step
        jacobian[:, column] = (residual_function(parameters + delta)
                               - residual_function(parameters - delta)) / (2 * step)
    return jacobian


@dataclass(frozen=True)
class IntervalSolution:
    entry_ms: float
    exit_ms: float
    entry_sd_empirical_ms: float
    exit_sd_empirical_ms: float
    entry_sd_budget_ms: float
    exit_sd_budget_ms: float
    dwell_ms: float
    max_abs_fraction_residual: float
    within_reasonable_error: bool
    compatible: bool
    gate_residuals: tuple

    def public(self):
        return {
            'ordered_entry_ms': self.entry_ms, 'ordered_exit_ms': self.exit_ms,
            'foreground_dwell_ms': self.dwell_ms,
            'edge_sd_empirical_ms': [self.entry_sd_empirical_ms, self.exit_sd_empirical_ms],
            'edge_sd_workcard_fraction_budget_ms': [self.entry_sd_budget_ms, self.exit_sd_budget_ms],
            'largest_gate_fraction_residual': self.max_abs_fraction_residual,
            'all_gates_within_reasonable_fraction_error': self.within_reasonable_error,
            'single_continuous_interval_compatible': self.compatible,
            'per_gate_fraction_residual': list(self.gate_residuals),
        }


def solve_interval(rows, fraction_error_budget, timing_allowance_ms):
    """Reconcile every measured gate from both originals to one ordered interval."""
    usable = [row for row in rows if row.status == 'measured']
    if len(usable) < 2:
        raise InputError('At least two supported mixed shutter windows are needed to locate an edge.')
    starts = np.array([row.start_ms for row in usable])
    stops = np.array([row.stop_ms for row in usable])
    durations = stops - starts
    fractions = np.array([row.fraction for row in usable])

    def residual_function(parameters):
        return _residuals(parameters, starts, stops, durations, fractions)

    earliest = float(starts.min())
    latest = float(stops.max())
    best = None
    for entry in np.arange(earliest, latest + 0.25, 0.25):
        for exit_ms in np.arange(entry + 0.25, latest + 0.25, 0.25):
            cost = float(residual_function((entry, exit_ms))
                         @ residual_function((entry, exit_ms)))
            if best is None or cost < best[0]:
                best = (cost, entry, exit_ms)
    fitted = least_squares(residual_function, [best[1], best[2]],
                           bounds=([earliest - 50.0, best[1] + 0.01], [latest, latest + 50.0]),
                           max_nfev=200)
    entry, exit_ms = (float(value) for value in fitted.x)
    residual_values = residual_function(fitted.x)
    jacobian = _jacobian(fitted.x, residual_function)

    def edge_sd(gate_sd):
        information = jacobian.T @ np.diag(1.0 / np.maximum(gate_sd, 1e-9)**2) @ jacobian
        if np.linalg.eigvalsh(information).min() <= 1e-12:
            return float('nan'), float('nan')
        covariance = np.linalg.inv(information)
        return float(np.sqrt(covariance[0, 0])), float(np.sqrt(covariance[1, 1]))

    empirical_sd = edge_sd(np.maximum(np.array([row.fraction_sd for row in usable]), 1e-6))
    budget_sd = edge_sd(np.full(len(usable), fraction_error_budget))
    max_residual = float(np.max(np.abs(residual_values)))
    # Edge-bearing gates (0 < fraction < 1) are the windows that actually locate
    # each edge; the timing allowance is the tolerance for those placements.
    edge_gates = [row for row in usable if 0.0 < row.fraction < 1.0]
    edge_consistent = all(
        any(row.start_ms - timing_allowance_ms <= edge <= row.stop_ms + timing_allowance_ms
            for row in edge_gates) for edge in (entry, exit_ms))
    compatible = max_residual <= fraction_error_budget and edge_consistent
    return IntervalSolution(
        entry, exit_ms, empirical_sd[0], empirical_sd[1], budget_sd[0], budget_sd[1],
        exit_ms - entry, max_residual, max_residual <= fraction_error_budget, compatible,
        tuple(float(value) for value in residual_values))


def aperture_transit(wide_capture, short_capture, workcard, aperture_name):
    """Full per-aperture reconstruction from the two independent front originals."""
    if wide_capture.sensor != short_capture.sensor or wide_capture.shape != short_capture.shape:
        raise InputError('The long- and short-gate originals must share the native receiver and enclosure.')
    windows = workcard['camera_windows']
    shape = wide_capture.shape
    aperture = _box(windows[aperture_name], shape, aperture_name)
    near_window = _box(windows['pure_paddle_reference'], shape, 'pure paddle reference')
    far_window = _box(windows['pure_background_reference'], shape, 'pure background reference')
    minimum_contrast = workcard['model']['minimum_pure_reference_contrast_ADU']
    rows = []
    for capture in (wide_capture, short_capture):
        if not _mixed_gate_indices(capture):
            raise InputError(f'{capture.title} declares no shutter windows longer than the physical 1 ms gates.')
        detector = calibrate(capture, {'phase_correction': 'off'})
        for index in _mixed_gate_indices(capture):
            rows.append(gate_fill(capture, detector, index, aperture, near_window,
                                  far_window, minimum_contrast))
    solution = solve_interval(
        rows,
        float_value(workcard['model']['reasonable_gate_fraction_error'],
                    'Reasonable gate fraction error', 1e-4, 1.0),
        float_value(workcard['model']['timing_allowance_ms'],
                    'Timing allowance in milliseconds', 0.0, 100.0))
    return rows, solution


def foreground_maps(wide_capture, short_capture, workcard, aperture_name):
    """Per-pixel fill fraction rasters for every mixed long/short gate."""
    windows = workcard['camera_windows']
    shape = wide_capture.shape
    near_window = _box(windows['pure_paddle_reference'], shape, 'pure paddle reference')
    far_window = _box(windows['pure_background_reference'], shape, 'pure background reference')
    maps = []
    for capture in (wide_capture, short_capture):
        detector = calibrate(capture, {'phase_correction': 'off'})
        for index in _mixed_gate_indices(capture):
            gate = capture.gates['camera'][index]
            target = observe(capture, detector, index)
            near_level = float(np.median(target.value[near_window.slices()][target.valid[near_window.slices()]]))
            far_level = float(np.median(target.value[far_window.slices()][target.valid[far_window.slices()]]))
            contrast = near_level - far_level
            fraction = np.divide(target.value - far_level, contrast,
                                 out=np.full(shape, np.nan), where=np.abs(contrast) > 0.0)
            flags = np.zeros(shape, dtype=np.uint16)
            mark(flags, ~target.valid, Reason.CONTACT_UNWITNESSED)
            maps.append({'source': capture.title, 'counter': gate.counter,
                         'fraction': fraction, 'flags': flags})
    return maps


# ---------------------------------------------------------------------------
# Real one-trigger train: delay adoption and front-view optical path
# ---------------------------------------------------------------------------

def _ranging_options(workcard):
    near_band = workcard['one_real_train']['adopted_foreground_range_m']
    return {'phase_correction': 'off', 'minimum_frequencies': 2,
            'near_m': float_value(near_band[0] * 0.5, 'Ranging near bound', 0.0, 200.0),
            'far_m': float_value(near_band[1] * 3.0, 'Ranging far bound', 0.1, 400.0)}


def train_window_record(pulse_capture, workcard):
    """Gate coverage, phase diversity and measured slant range for one real train."""
    train = workcard['one_real_train']
    gates = pulse_capture.gates['camera']
    physical_ms = sorted({round(gate.duration_s * MS, 6) for gate in gates})
    span_ms = (max(gate.stop_s for gate in gates) - min(gate.start_s for gate in gates)) * MS
    bands = sorted({gate.frequency_hz for gate in gates})
    phases_per_band = {frequency: len({gate.phase_degrees for gate in gates
                                       if gate.frequency_hz == frequency}) for frequency in bands}
    detector = calibrate(pulse_capture, {'phase_correction': 'off'})
    ranging = extract(pulse_capture, detector, _ranging_options(workcard))
    windows = workcard['camera_windows']
    near_low, near_high = train['adopted_foreground_range_m']
    apertures = {}
    for aperture_name in ('first_aperture', 'second_aperture'):
        box = _box(windows[aperture_name], pulse_capture.shape, aperture_name)
        region = box.slices()
        distance = ranging.distance[region]
        flags = ranging.flags[region]
        valid = flags == 0
        in_band = valid & (distance >= near_low) & (distance <= near_high)
        apertures[aperture_name] = {
            'window_ltrb': box.as_list(), 'valid_pixels': int(valid.sum()), 'window_pixels': int(valid.size),
            'median_slant_range_m': float(np.median(distance[valid])) if valid.any() else None,
            'range_span_m': [float(distance[valid].min()), float(distance[valid].max())] if valid.any() else None,
            'pixels_inside_adopted_foreground_band': int(in_band.sum()),
            'all_valid_pixels_in_foreground_band': bool(valid.any()) and bool(in_band.sum() == valid.sum()),
        }
    return {
        'pulse_visit': pulse_capture.title,
        'native_gate_count': len(gates), 'physical_gate_ms': physical_ms,
        'trigger_window_span_ms': span_ms,
        'distinct_supported_bands': len(bands), 'band_frequencies_hz': bands,
        'supported_phases_per_band': phases_per_band,
        'minimum_distinct_supported_bands_required': train['min_distinct_supported_bands'],
        'minimum_supported_phases_per_band_required': train['minimum_supported_phases_per_band'],
        'diversity_satisfied': (len(bands) >= train['min_distinct_supported_bands']
                                and all(count >= train['minimum_supported_phases_per_band']
                                        for count in phases_per_band.values())),
        'apertures': apertures,
    }


def _fully_inside_dwell(pulse_capture, solution, timing_allowance_ms):
    gates = pulse_capture.gates['camera']
    first_start = min(gate.start_s for gate in gates) * MS
    last_stop = max(gate.stop_s for gate in gates) * MS
    inside = (first_start >= solution.entry_ms - timing_allowance_ms
              and last_stop <= solution.exit_ms + timing_allowance_ms)
    return inside, first_start, last_stop


def delay_candidates(workcard, solutions, pulse_captures):
    """Which mountable trigger delays keep an aperture's whole train in its near dwell."""
    train = workcard['one_real_train']
    allowance = float_value(workcard['model']['timing_allowance_ms'], 'Timing allowance', 0.0, 100.0)
    record = {}
    delays = {}
    for pulse_name, pulse_capture in pulse_captures.items():
        gates = pulse_capture.gates['camera']
        delay_ms = min(gate.start_s for gate in gates) * MS
        delays[pulse_name] = delay_ms
        per_aperture = {}
        for aperture_name, solution in solutions.items():
            inside, first_start, last_stop = _fully_inside_dwell(pulse_capture, solution, allowance)
            per_aperture[aperture_name] = {
                'trigger_delay_ms': delay_ms,
                'train_first_gate_start_ms': first_start, 'train_last_gate_stop_ms': last_stop,
                'proven_dwell_interval_ms': [solution.entry_ms, solution.exit_ms],
                'whole_train_inside_near_dwell': bool(inside),
            }
        record[pulse_name] = per_aperture
    within_card = {name: delay for name, delay in delays.items()
                   if train['minimum_trigger_delay_ms'] <= delay <= train['maximum_trigger_delay_ms']}
    common = [name for name in pulse_captures
              if all(record[name][aperture]['whole_train_inside_near_dwell']
                     for aperture in solutions)]
    return record, within_card, common


# ---------------------------------------------------------------------------
# Independent orthogonal guide: signed axial clearance on the top axis
# ---------------------------------------------------------------------------

def guide_clearance(guide_capture, workcard):
    """Project both guide windows onto the top camera axis and take their separation."""
    guide = workcard['independent_guide']
    shape = guide_capture.shape
    fixed_box = _box(guide['fixed_stop_window'], shape, 'fixed stop window')
    moving_box = _box(guide['moving_face_window'], shape, 'moving face window')
    detector = calibrate(guide_capture, {'phase_correction': 'off'})
    ranging = extract(guide_capture, detector,
                      {'phase_correction': 'off', 'minimum_frequencies': 2, 'near_m': 0.2, 'far_m': 12.0})
    _, _, ray_factor = ray_components(guide_capture)
    axial = ranging.distance / ray_factor
    low, high = guide['admissible_guide_clearance_m']

    def window_summary(box):
        region = box.slices()
        flags = ranging.flags[region]
        valid = flags == 0
        if not valid.any():
            return {'window_ltrb': box.as_list(), 'window_pixels': int(valid.size),
                    'valid_pixels': 0, 'median_axial_distance_m': None, 'status': 'pending-evidence',
                    'reason': 'moving face or fixed stop original window has no supported detector path'}
        values = axial[region][valid]
        return {'window_ltrb': box.as_list(), 'window_pixels': int(valid.size),
                'valid_pixels': int(valid.sum()),
                'median_axial_distance_m': float(np.median(values)),
                'axial_distance_span_m': [float(values.min()), float(values.max())],
                'median_ranging_sd_m': float(np.median(ranging.sd[region][valid])),
                'status': 'measured', 'reason': None}

    fixed = window_summary(fixed_box)
    moving = window_summary(moving_box)
    result = {'guide_visit': guide_capture.title, 'fixed_stop': fixed, 'moving_face': moving}
    if fixed['status'] != 'measured' or moving['status'] != 'measured':
        result.update({'clearance_m': None, 'admissible_clearance_m': [low, high],
                       'verdict': 'pending-evidence'})
        return result
    # Signed axial separation: moving guide face minus fixed stop, on per-row
    # medians so the two windows share the same native row coordinate.
    row_fixed = np.median(axial[fixed_box.slices()], axis=1)
    row_moving = np.median(axial[moving_box.slices()], axis=1)
    row_count = min(row_fixed.size, row_moving.size)
    row_clearance = row_moving[:row_count] - row_fixed[:row_count]
    clearance = float(np.median(row_clearance))
    verdict = 'admissible' if low <= clearance <= high else 'out-of-limit'
    result.update({
        'clearance_m': clearance,
        'per_row_clearance_spread_m': float(row_clearance.std(ddof=1)),
        'admissible_clearance_m': [low, high], 'verdict': verdict,
        'out_of_limit_window_ltrb': moving_box.as_list() if verdict == 'out-of-limit' else None,
    })
    return result
