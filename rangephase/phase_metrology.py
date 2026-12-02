"""Recover optical gate angle offsets on a gauged range board, then check held locations."""

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.optimize import minimize_scalar

from .detector import calibrate, observe
from .geometry import Box
from .instrument import fit_thermal, ray_components
from .layers import Reason, mark
from .native import InputError, float_value, int_value, key_value, points
from .quadrature import circular, fit_bank
from .ranging import phase_gradient


@dataclass(frozen=True)
class ReferenceCycle:
    frequency: int
    cycle: str
    temperature: float
    board: float
    gates: tuple

    @classmethod
    def read(cls, capture, options):
        if capture.array('calibration') is None:
            raise InputError('A gate-angle audit needs actual separate gauge-board originals.')
        recorded = capture.cycles('calibration')
        requested = key_value(options.get('board_cycle',recorded[0]),'Physical calibration cycle')
        if requested not in recorded:
            raise InputError('The requested gauge-board cycle was not captured.')
        frequencies = capture.frequencies('calibration',requested)
        freq = int_value(options.get('frequency_hz',frequencies[0]),'Recorded reference frequency in hertz',100000,600000000)
        if freq not in frequencies:
            raise InputError('The selected modulation frequency lacks an original gauge-board exposure.')
        gates = capture.selected_gates('calibration',cycle=requested,frequency=freq)
        if len(gates)<5:
            raise InputError('Estimating a gate angle needs at least four other original angles and one withheld gate.')
        temperatures = {row.temperature_c for _,row in gates}
        boards = {row.board_range_m for _,row in gates}
        if len(temperatures)!=1 or len(boards)!=1:
            raise InputError('The calibration cycle must observe one gauged surface at one stable receiver temperature.')
        return cls(freq,requested,next(iter(temperatures)),next(iter(boards)),gates)

    def select_gates(self,options):
        raw = options.get('original_angle_counters')
        if raw is None:
            middle = len(self.gates)//2
            return tuple(self.gates[middle:middle+1])
        if not isinstance(raw,list) or not 1<=len(raw)<=12:
            raise InputError('Choose one to twelve actually observed original gates to audit.')
        ids = {int_value(one,'Actual original gate counter',0,2**45) for one in raw}
        if len(ids)!=len(raw) or ids - {gate.counter for _,gate in self.gates}:
            raise InputError('Every angle-audit counter must be present and distinct within the selected cycle.')
        return tuple((ix,gate) for ix,gate in self.gates if gate.counter in ids)


@dataclass(frozen=True)
class SpatialSplit:
    area: np.ndarray
    training: np.ndarray
    holdout: np.ndarray
    on_region: Box
    returned_region: Box

    @classmethod
    def read(cls, capture, options):
        height,width = capture.shape
        all_roi = Box.parse(options.get('roi'),capture.shape)
        training = Box.parse(options.get('angle_fit_roi',[0,0,width//2,height]),capture.shape)
        verify = Box.parse(options.get('angle_held_roi',[width//2,0,width,height]),capture.shape)
        allowed = all_roi.mask(capture.shape)
        train = allowed&training.mask(capture.shape)
        rated = allowed&verify.mask(capture.shape)
        if (train&rated).any() or not train.any() or not rated.any():
            raise InputError('Training and independent gauge-board regions need distinct native detector pixels.')
        return cls(allowed,train,rated,training,verify)


def _model_weights(known,estimated, observed):
    active = known & estimated.fit_valid & observed.valid
    # Profile and gate read-noise are independent measurements at the same native site.
    weight = np.divide(1.,observed.variance,out=np.zeros(active.shape),where=active)
    amplitude = np.where(active,estimated.amplitude,0.)
    background = np.where(active,estimated.dc,0.)
    return active,weight,amplitude,background


def _fitting_signal(normal_phase, nominal_gate, delta, amplitude, background):
    return background+amplitude*np.cos(normal_phase-nominal_gate-delta)


def _fit_loss(source,calculated,weight,active):
    return float(np.sum(weight[active]*np.square(source[active]-calculated[active])))


def _gate_phase_estimate(body,weights,amplitude,dc,baseline,nominal,region,config):
    def loss(delta):
        estimate = _fitting_signal(baseline,nominal,delta,amplitude,dc)
        result = body[region]-estimate[region]
        normalized = np.sqrt(weights[region])*result
        clipped = np.minimum(np.abs(normalized),config[1])
        return float(np.sum(2*clipped*np.abs(normalized)-clipped**2))
    radius = config[0]
    sample = np.linspace(-radius,radius,33)
    score = [loss(value) for value in sample]
    chosen = int(np.argmin(score))
    first = max(0,chosen-1)
    last = min(len(sample)-1,chosen+1)
    fit = minimize_scalar(loss,bounds=(float(sample[first]),float(sample[last])),method='bounded')
    candidates = [fit.x,float(sample[chosen])]
    delta = min(candidates,key=loss)
    reference_stats = {'offset_rad':float(delta),'offset_deg':float(np.degrees(delta)),
                       'nominal_angle_rad':float(circular(nominal)), 'training_count':int(region.sum()),
                       'phase_fit_loss':loss(delta),'unchanged_angle_loss':loss(0.),
                       'fit_stops_at_known_angle_search_edge':bool(abs(delta)>.996*radius)}
    return delta,reference_stats


def _compare_holdout(before,after,picked,sigs,threshold):
    train_before = np.sqrt(np.mean(np.square(before[picked]*sigs[picked]))) if picked.any() else None
    train_after = np.sqrt(np.mean(np.square(after[picked]*sigs[picked]))) if picked.any() else None
    possible = np.abs(after*sigs) <= threshold
    return {'observed_independent_pixels':int(picked.sum()),
            'held_normalized_rms_before':float(train_before) if train_before is not None else None,
            'held_normalized_rms_after':float(train_after) if train_after is not None else None,
            'held_after_inside_threshold':int(np.count_nonzero(picked&possible))}


def _phase_coverage(field, shifts, mask):
    tangents = field[mask]
    vector = np.mean(np.exp(1j*tangents))
    complement = np.maximum(1.-abs(vector),0.)
    expected_sensitivity = float(np.sqrt(np.mean(np.sin(tangents-shifts)**2)))
    return {'known_phase_ring_spread':float(complement),'gate_parameter_sensitivity':expected_sensitivity}


@dataclass(frozen=True)
class AngleReading:
    prior: np.ndarray
    after: np.ndarray
    source: np.ndarray
    normalized: np.ndarray
    flags: np.ndarray
    witness: np.ndarray
    fit_region: np.ndarray
    selected_gate: int
    receipt: dict


def _audit_one(capture, settings, cycle, split, receiver, path, test_index, gate, station):
    enabled = tuple(ix for ix,_ in cycle.gates if ix!=test_index)
    nuisance = fit_bank(capture,receiver,'calibration',cycle.frequency,cycle.cycle,settings,enabled)
    observed = observe(capture,receiver,test_index,'calibration')
    qualified,weight,amplitude,dc = _model_weights(split.area,nuisance,observed)
    training = qualified&split.training
    held = qualified&split.holdout
    minimum = int_value(settings.get('angle_fit_minimum_pixels',30),'Minimum independently measured training board pixels',12,800)
    if int(training.sum())<minimum:
        raise InputError('The training board area does not contain enough independently supported native gate codes.')
    radius = float_value(settings.get('gate_angle_search_radius_deg',14.),'Allowed absolute gate-angle search in degrees',.25,48.)
    threshold = float_value(settings.get('gate_angle_residual_limit_sigma',4.),'Independent board response error tolerated',.6,14.)
    clip = float_value(settings.get('gate_robust_clip_sigma',3.8),'Robust native calibration residual clipping',1.5,15.)
    rad = np.deg2rad(radius)
    adjusted,confidence = _gate_phase_estimate(observed.value,weight,amplitude,dc,path,gate.phase_rad,training,(rad,clip))
    baseline = _fitting_signal(path,gate.phase_rad,0.,amplitude,dc)
    prediction = _fitting_signal(path,gate.phase_rad,adjusted,amplitude,dc)
    initial = observed.value-baseline
    residual = observed.value-prediction
    normalized = residual*np.sqrt(weight)
    flags = observed.flags.copy()
    mark(flags,~nuisance.fit_valid,Reason.UNRESOLVED_GEOMETRY)
    mark(flags,~split.area,Reason.OUTSIDE_REGION)
    decided = (flags==0)&held&(np.abs(normalized)<=threshold)
    accepted = np.select((decided, held&~decided, training),(1,2,3),default=0)
    x,y = station
    receipt = confidence|_phase_coverage(path,gate.phase_rad,training)|_compare_holdout(initial,residual,held,np.sqrt(weight),threshold)
    receipt |= {'current_original_gate':gate.public(),'training_only_weighted_loss_before':_fit_loss(observed.value,baseline,weight,training),
                'training_only_weighted_loss_after':_fit_loss(observed.value,prediction,weight,training),
                'picked_original_station':{'column':x,'row':y,'original_raw_adc':int(observed.raw[y,x]),
                        'is_independent_held_station':bool(held[y,x]),'is_optically_qualified':bool(qualified[y,x]),
                        'gate_model_before_adu':float(baseline[y,x]) if qualified[y,x] else None,
                        'gate_model_after_adu':float(prediction[y,x]) if qualified[y,x] else None,
                        'held_residual_after_sigma':float(normalized[y,x]) if held[y,x] else None},
                'independence':'The tested gate is absent from nuisance fits and these held spatial locations are absent from offset fitting.',
                'reference_signal_originals':[record.counter for _,record in cycle.gates if record.counter!=gate.counter]}
    return AngleReading(initial,residual,observed.raw,normalized,flags,accepted,training,gate.counter,receipt)


def analyze(capture,options):
    selected = ReferenceCycle.read(capture,options)
    split = SpatialSplit.read(capture,options)
    source_choices = selected.select_gates(options)
    detector = calibrate(capture,options)
    fixed = float_value(options.get('board_angle_reference_bonus_rad',0.),'Calibrated angle-reference adjustment',-pi,pi)
    expected_range = selected.board*ray_components(capture)[2]
    # The phase-zero calibration comes from genuinely different physical temperature cycles.
    ref = fit_thermal(capture,detector,selected.frequency,options,held_temperature=selected.temperature)
    offset,_ = ref.predict(selected.temperature)
    propagation = phase_gradient(selected.frequency)*expected_range + offset+fixed
    point = points(options.get('point',[capture.shape[1]*3//4,capture.shape[0]//2]),capture.shape)
    evaluations = tuple(_audit_one(capture,options,selected,split,detector,propagation,index,gate,point)
                        for index,gate in source_choices)
    picked = evaluations[0]
    return picked,{'training_area_ltrb':split.on_region.as_list(),'held_original_area_ltrb':split.returned_region.as_list(),
                  'frequency_hz':selected.frequency,'gauged_axial_board_m':selected.board,'original_board_cycle':selected.cycle,
                  'temperature_reference_excludes_the_original_audit_cycle':True,'physical_phase_zero_reference':ref.public(),
                  'effective_temperature_c':selected.temperature,'original_gate_reports':[one.receipt for one in evaluations],
                  'shown_original_gate_counter':picked.selected_gate,
                  'shown_independent_gate_pixels':picked.receipt['observed_independent_pixels']}


def reconstructed_phase_basis(report,options):
    rows = report['original_gate_reports']
    returned = np.array([item['offset_deg']+item['current_original_gate']['phase_degrees'] for item in rows])
    nominal = np.array([item['current_original_gate']['phase_degrees'] for item in rows])
    observed = np.array([item['observed_independent_pixels'] for item in rows])
    measured = observed>=int_value(options.get('minimum_independent_phase_basis_pixels',30),
                                  'Minimum separately read board pixels per audited gate',12,800)
    limit = float_value(options.get('maximum_phase_basis_holdout_sigma',3.5),'Maximum physical held angle error in sigma',.5,16.)
    independently_usable = measured & np.array([
        item['held_normalized_rms_after'] is not None and item['held_normalized_rms_after']<=limit
        and not item['fit_stops_at_known_angle_search_edge'] for item in rows
    ])
    if independently_usable.sum()<3:
        return None,None,independently_usable
    original = _metric_phase_basis(nominal[independently_usable],observed[independently_usable])
    fitted = _metric_phase_basis(returned[independently_usable],observed[independently_usable])
    return original,fitted,independently_usable


def _metric_phase_basis(angle_degrees,pixels):
    angles = np.radians(angle_degrees)
    points = np.column_stack((np.ones(len(angles)),np.cos(angles),np.sin(angles)))
    normalized = pixels/pixels.sum()
    eigen = np.linalg.eigvalsh((points.T*normalized)@points)
    condition = float(eigen[-1]/eigen[0]) if eigen[0]>1e-9 else None
    cycle = np.sort(np.mod(angle_degrees,360))
    after = np.append(cycle,cycle[0]+360)
    return {'condition_number':condition,'rank':int(np.count_nonzero(eigen>1e-9)),
            'most_unseen_arc_deg':float(np.max(np.diff(after))),
            'eigenvalues_of_measured_phase_geometry':eigen.tolist(),
            'distinct_independently_constrained_gate_samples':len(angles)}


def complete_phase_set(capture,options):
    cycle = ReferenceCycle.read(capture,options)
    if len(cycle.gates)>12:
        raise InputError('The complete independent phase basis audit covers at most twelve physically distinct gates.')
    selected = options|{'original_angle_counters':[g.counter for _,g in cycle.gates]}
    first,report = analyze(capture,selected)
    nominal,fitted,usable = reconstructed_phase_basis(report,options)
    rows = report['original_gate_reports']
    original_angles = []
    withheld_ratios = []
    for outcome,row in zip(usable,rows):
        original = row['current_original_gate']
        phase = float((original['phase_degrees']+row['offset_deg'])%360.)
        rms_before = row['held_normalized_rms_before']
        rms_after = row['held_normalized_rms_after']
        ratio = rms_after/rms_before if rms_after is not None and rms_before not in (None,0.) else None
        withheld_ratios.append(ratio)
        original_angles.append({'original_counter':original['counter'],'native_gate_angle_deg':original['phase_degrees'],
                    'independently_recovered_phase_deg':phase if outcome else None,
                    'angular_shift_rad':row['offset_rad'] if outcome else None,'selected_phase_supported':bool(outcome),
                    'held_native_fit_ratio':ratio,'independent_held_board_pixels':row['observed_independent_pixels']})
    kept = int(usable.sum())
    ratios = [x for x in withheld_ratios if x is not None]
    return first,report|{'modeled_nominal_basis_on_the_same_independent_gates':nominal,
                         'modeled_physical_basis_on_the_same_independent_gates':fitted,
                         'board_metrology_does_not_replace_original_phase_values':True,
                         'recovered_original_angle_records':original_angles,'actual_supported_gate_count':kept,
                         'worst_independent_held_rms_after_to_before':max(ratios,default=None)}
