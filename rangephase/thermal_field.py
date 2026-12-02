"""Verify the spatial transfer of phase zero on original temperature-board exposures."""

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.ndimage import gaussian_filter

from .detector import calibrate
from .geometry import Box
from .instrument import ray_components, robust_phase
from .layers import Reason, mark
from .native import SPEED_OF_LIGHT, InputError, float_value, int_value, points
from .quadrature import circular, cycle_of, fit_bank, frequency_of


@dataclass(frozen=True)
class ThermalExposure:
    temperature: float
    board: float
    output_phase: np.ndarray
    variance: np.ndarray
    valid: np.ndarray
    record: dict


def recorded_board_exposures(capture,frequency,options):
    detector = calibrate(capture,options)
    path = ray_components(capture)[2]
    rows = []
    for cycle in capture.cycles('calibration'):
        originals = capture.selected_gates('calibration',cycle=cycle,frequency=frequency)
        if len(originals)<3:
            continue
        temperatures = {g.temperature_c for _,g in originals}
        distances = {g.board_range_m for _,g in originals}
        if len(temperatures)!=1 or len(distances)!=1:
            continue
        temperature = next(iter(temperatures))
        board = next(iter(distances))
        estimated = fit_bank(capture,detector,'calibration',frequency,cycle,options)
        phase = circular(estimated.phase-(4*pi*frequency*board/SPEED_OF_LIGHT)*path)
        rows.append(ThermalExposure(temperature,board,phase,estimated.phase_sd**2,estimated.valid,estimated.provenance()))
    if len({row.temperature for row in rows})<3:
        raise InputError('At least three independently measured thermal boards are required for spatial verification.')
    return tuple(sorted(rows,key=lambda row:row.temperature))


def _resolve_branch(stacked, masks):
    seed = np.argmax(masks,axis=0)[None,...]
    first = np.take_along_axis(stacked,seed,axis=0)[0]
    return first+circular(stacked-first)


@dataclass(frozen=True)
class FieldFit:
    offset: np.ndarray
    slope: np.ndarray
    residual: np.ndarray
    slope_variance: np.ndarray
    count: np.ndarray
    minimum_temperature: np.ndarray
    maximum_temperature: np.ndarray
    fitting_valid: np.ndarray
    reference: float

    def predict(self,temperature):
        value = circular(self.offset+(temperature-self.reference)*self.slope)
        supported = ((temperature+1e-8>=self.minimum_temperature)&(temperature-1e-8<=self.maximum_temperature)
                     &self.fitting_valid)
        return value,supported


def fit_field(training, reference, options):
    recorded = np.array([row.temperature for row in training],dtype=float)[:,None,None]
    valid = np.stack([row.valid for row in training])
    phase = _resolve_branch(np.stack([row.output_phase for row in training]),valid)
    sigma_squared = np.stack([row.variance for row in training])
    weights = np.where(valid,1./np.maximum(sigma_squared,.00055),0.)
    samples = valid.sum(axis=0)
    temperature = recorded-reference
    minimum = np.min(np.where(valid,recorded,np.inf),axis=0)
    maximum = np.max(np.where(valid,recorded,-np.inf),axis=0)
    span = float_value(options.get('minimum_thermal_span_c',5.),'Minimum real temperature span in Celsius',.5,90.)
    support = (samples>=2)&(maximum-minimum>=span)
    s0 = np.sum(weights,axis=0)
    s1 = np.sum(weights*temperature,axis=0)
    s2 = np.sum(weights*temperature*temperature,axis=0)
    r0 = np.sum(weights*phase,axis=0)
    r1 = np.sum(weights*phase*temperature,axis=0)
    determinant = s0*s2-s1*s1
    support &= determinant>1e-10
    offset = np.divide(r0*s2-r1*s1,determinant,out=np.zeros_like(s0),where=support)
    slope = np.divide(r1*s0-r0*s1,determinant,out=np.zeros_like(s0),where=support)
    slope_uncertainty = np.divide(s0,determinant,out=np.zeros_like(s0),where=support)
    residual = circular(phase-offset-temperature*slope)
    rms = np.sqrt(np.sum(np.where(valid,residual**2,0.),axis=0)/np.maximum(samples,1))
    return FieldFit(circular(offset),slope,rms,slope_uncertainty,samples,minimum,maximum,support,reference)


def _choose_return(training,options):
    known = sorted({one.temperature for one in training})
    default = known[len(known)//2]
    requested = float_value(options.get('withhold_temperature_c',default),'Held reference temperature',-90,150)
    held = tuple(one for one in training if one.temperature==requested)
    train = tuple(one for one in training if one.temperature!=requested)
    if not held or len({one.temperature for one in train})<2:
        raise InputError('Choose a recorded held temperature with at least two distinct training temperatures left.')
    return train,held,requested


def pool_neighbours(values, support, spread, options):
    width = float_value(options.get('thermal_binning_sigma_px',2.),'Physical thermal coherence width in pixels',.35,12.)
    coverage = float_value(options.get('minimum_thermal_tile_coverage',.8),'Minimum thermal neighborhood coverage',.2,1.)
    benefit = np.where(support,1./np.maximum(spread,.00005),0.)
    denom = gaussian_filter(benefit,width,mode='nearest')
    modified = gaussian_filter(values*benefit,width,mode='nearest')
    observed = gaussian_filter(support.astype(float),width,mode='nearest')
    # Outside a locally weighted region this diagnostic leaves the color empty.
    comparison = np.divide(modified,denom,out=np.zeros_like(values),where=denom>0)
    return comparison,(denom>0)&(observed>=coverage),observed


def _calibration_receipt(items):
    listed = []
    for row in items:
        phase,spread = robust_phase(row.output_phase[row.valid])
        listed.append({'temperature_c':row.temperature,'gauged_axial_board_m':row.board,'valid_native_pixels':int(row.valid.sum()),
                       'global_robust_phase_offset_rad':phase,'global_spread_rad':spread,'phases':row.record})
    return listed


def _return_errors(to_check, model, comparison, comparison_valid, tested_temperature):
    predicted,admitted = model.predict(tested_temperature)
    other = circular(predicted+(comparison-model.slope)*(tested_temperature-model.reference))
    main_distance = np.zeros(predicted.shape)
    alternate_distance = np.zeros(predicted.shape)
    counting = np.zeros(predicted.shape,dtype=int)
    alternate_n = np.zeros_like(counting)
    for row in to_check:
        actual = row.output_phase
        common = row.valid&admitted
        count = common&comparison_valid
        main_distance += np.where(common,circular(actual-predicted)**2,0.)
        alternate_distance += np.where(count,circular(actual-other)**2,0.)
        counting += common
        alternate_n += count
    left = np.sqrt(main_distance/np.maximum(counting,1))
    right = np.sqrt(alternate_distance/np.maximum(alternate_n,1))
    return left,right,counting,alternate_n


@dataclass(frozen=True)
class SpatialCalibration:
    choice: FieldFit
    support: np.ndarray
    independent_error: np.ndarray
    pooled_error: np.ndarray
    spatial_slope: np.ndarray
    neighborhood_support: np.ndarray
    residual_flags: np.ndarray
    spatial_flags: np.ndarray
    field_flags: np.ndarray
    summary: dict


def spatial_reference(capture,options,reference=None):
    selected = reference or capture
    if selected.shape!=capture.shape or selected.sensor!=capture.sensor:
        raise InputError('The independent thermal board must use the same native receiver grid.')
    current_cycle = cycle_of(capture,options)
    frequency = frequency_of(capture,options,current_cycle)
    originals = recorded_board_exposures(selected,frequency,options)
    training,independent,chosen = _choose_return(originals,options)
    model = fit_field(training, selected.sensor['nominal_temperature_c'],options)
    binned,spatial,spatial_coverage = pool_neighbours(model.slope,model.fitting_valid,model.slope_variance,options)
    error,other_error,count,other_count = _return_errors(independent,model,binned,spatial,chosen)
    chosen_roi = Box.parse(options.get('roi'),capture.shape).mask(capture.shape)
    fit_flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(fit_flags,~chosen_roi,Reason.OUTSIDE_REGION)
    mark(fit_flags,~model.fitting_valid,Reason.CALIBRATION_LIMIT)
    residual_flags = fit_flags.copy()
    mark(residual_flags,count==0,Reason.PARTNER_MISSING)
    alternate_flags = fit_flags.copy()
    mark(alternate_flags,other_count==0,Reason.PARTNER_MISSING)
    limit = float_value(options.get('spatial_thermal_return_limit_rad',.09),'Independent thermal result deviation',.005,1.)
    station = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    x,y = station
    return SpatialCalibration(model,model.fitting_valid,error,other_error,binned,spatial_coverage,residual_flags,
                       alternate_flags,fit_flags,{
        'held_original_temperature_c':chosen,'fit_excludes_the_held_originals':True,
        'calibration_frequency_hz':frequency,'training_temperature_originals':_calibration_receipt(training),
        'independent_temperature_witnesses':_calibration_receipt(independent),'independent_difference_limit_rad':limit,
        'independent_direct_field_acceptance_pixels':int(np.count_nonzero((residual_flags==0)&(error<=limit))),
        'independent_neighborhood_acceptance_pixels':int(np.count_nonzero((alternate_flags==0)&(other_error<=limit))),
        'picked_original_pixel':{'coordinates':[x,y],'thermal_fit_valid':bool(model.fitting_valid[y,x]),
                                 'direct_thermal_slope':float(model.slope[y,x]) if model.fitting_valid[y,x] else None,
                                 'direct_held_error_rad':float(error[y,x]) if count[y,x]>0 else None,
                                 'local_average_held_error_rad':float(other_error[y,x]) if other_count[y,x]>0 else None},
    })


def compare_receivers(capture,returned,options):
    if capture.sensor!=returned.sensor or capture.shape!=returned.shape:
        raise InputError('The independent receiver reflection uses a different optical ray grid.')
    cycle = cycle_of(capture,options)
    band = frequency_of(capture,options,cycle)
    first = recorded_board_exposures(capture,band,options)
    repeat = recorded_board_exposures(returned,band,options)
    common = sorted({row.temperature for row in first}&{row.temperature for row in repeat})
    if len(common)<3:
        raise InputError('Both original visits need three common independently observed temperatures.')
    state = float_value(options.get('comparison_temperature_c',common[len(common)//2]),'Physical comparison temperature',common[0],common[-1])
    source = fit_field(first,capture.sensor['nominal_temperature_c'],options)
    independent = fit_field(repeat,returned.sensor['nominal_temperature_c'],options)
    phase0,valid0 = source.predict(state)
    phase1,valid1 = independent.predict(state)
    delta = circular(phase1-phase0)
    flags = np.zeros(capture.shape,dtype=np.uint16)
    mark(flags,~valid0|~valid1,Reason.PARTNER_MISSING)
    limit = float_value(options.get('thermal_repeat_phase_limit_rad',.12),'Allowed phase-zero transfer change',.005,2.)
    return source,independent,delta,flags,{
        'selected_temperature_c':state,'common_physical_temperatures_c':common,'frequency_hz':band,
        'phase_change_limit_rad':limit,'independent_thermal_transfer_match':int(np.count_nonzero((flags==0)&(np.abs(delta)<=limit))),
        'original_receiver_sweeps':_calibration_receipt(first),'independent_receiver_sweeps':_calibration_receipt(repeat),
    }
