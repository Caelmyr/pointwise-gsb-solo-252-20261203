"""Review calibrated three-dimensional gauges and independently nominated landmarks."""

from dataclasses import dataclass

import numpy as np

from .detector import calibrate
from .layers import Reason, mark
from .native import InputError, float_value, object_value, points, string_value
from .ranging import extract
from .surface import chart


@dataclass(frozen=True)
class Gauge:
    identity: str
    first: tuple
    second: tuple
    length: float
    tolerance: float

    @classmethod
    def read(cls, raw, shape):
        row = object_value(raw,'Measured two-site distance reference')
        first = points(row.get('from'),shape,'Native first gauge mark')
        second = points(row.get('to'),shape,'Native second gauge mark')
        if first==second:
            raise InputError('Each independent distance gauge needs two different native sites.')
        return cls(string_value(row.get('name'),'Physical gauge name',70),first,second,
                   float_value(row.get('distance_m'),'Independently measured distance',.001,150),
                   float_value(row.get('tolerance_m',.04),'Physical gauge tolerance',.001,3.))


def _read_gauges(raw, shape):
    if not isinstance(raw,list) or not 1<=len(raw)<=24:
        raise InputError('Supply one to twenty-four openly measured native gauge pairs.')
    selected = tuple(Gauge.read(item,shape) for item in raw)
    names = {item.identity for item in selected}
    if len(names)!=len(selected):
        raise InputError('Each independently measured gauge needs a distinct identifier.')
    return selected


def _trace_at(metric, uncertainty, point):
    x,y = point
    valid = bool(metric.valid[y,x])
    return {'native_column_row':[x,y], 'ranged_xyz_m':metric.coordinates[y,x].tolist() if valid else None,
            'slant_m':float(metric.slant[y,x]) if valid else None,'range_sd_m':float(uncertainty[y,x]) if valid else None,
            'support':valid,'missing_reason_code':int(metric.flags[y,x])}


def check_gauges(capture, options, other=None):
    proposed = options.get('gauges')
    if proposed is None:
        raise InputError('Enter the current photograph’s actual pixel pairs, physical gauge lengths and tolerances.')
    gauges = _read_gauges(proposed,capture.shape)
    using = extract(capture,calibrate(capture,options),options,other)
    measured = chart(capture,using,options)
    codes = np.zeros(capture.shape,dtype=np.uint8)
    records = []
    for gauge in gauges:
        a = _trace_at(measured,using.sd,gauge.first)
        b = _trace_at(measured,using.sd,gauge.second)
        paired = a['support'] and b['support']
        distance = float(np.linalg.norm(np.array(a['ranged_xyz_m'])-b['ranged_xyz_m'])) if paired else None
        deviation = distance-gauge.length if paired else None
        accepted = bool(paired and abs(deviation)<=gauge.tolerance)
        receipt = gauge.__dict__|{'first_site':a,'second_site':b,'metric_distance_m':distance,'signed_distance_error_m':deviation,
                                  'decision':'inside tolerance' if accepted else 'measured outside tolerance' if paired else 'incomplete original'}
        for col,row in (gauge.first,gauge.second):
            codes[row,col] = max(codes[row,col],1 if accepted else 2 if paired else 3)
        records.append(receipt)
    count = sum(row['decision']=='inside tolerance' for row in records)
    return measured,codes,{'metric_reference_does_not_fit_the_range':True,'actual_native_distance_gauges':records,
                            'physically_confirmed_gauges':count,'readable_tests':sum(row['metric_distance_m'] is not None for row in records)}


@dataclass(frozen=True)
class Match:
    identity: str
    first: tuple
    second: tuple
    withheld: bool

    @classmethod
    def read(cls, value, first_shape, second_shape):
        row = object_value(value,'Native manually paired landmark')
        withheld = row.get('held_out',False)
        if type(withheld) is not bool:
            raise InputError('Landmark held-out state must be true or false.')
        return cls(string_value(row.get('name'),'Matched physical mark',64),
                   points(row.get('first'),first_shape,'First image native matched mark'),
                   points(row.get('repeat'),second_shape,'Return native matched mark'),withheld)


def _read_pairs(values, first_shape, second_shape):
    if not isinstance(values,list) or not 4<=len(values)<=32:
        raise InputError('Supply 4–32 physically matched native landmarks, with at least one withheld.')
    matches = tuple(Match.read(row,first_shape,second_shape) for row in values)
    if any(len({getattr(match,key) for match in matches})!=len(matches) for key in ('identity','first','second')):
        raise InputError('Each landmark pair needs its own identity and native pixel in both visits.')
    return matches


def _weighted_pose(first,second,weights):
    center_a = np.average(first,axis=0,weights=weights)
    center_b = np.average(second,axis=0,weights=weights)
    a = first-center_a
    b = second-center_b
    cross = (a.T*weights)@b/np.sum(weights)
    left,eigen,right = np.linalg.svd(cross)
    if eigen[1]<1e-7:
        raise InputError('Native landmarks are collinear or cannot independently constrain a physical orientation.')
    fix = np.eye(3)
    fix[2,2] = np.sign(np.linalg.det(right.T@left.T))
    rotation = right.T@fix@left.T
    shift = center_b-rotation@center_a
    return rotation,shift,eigen


def _supported_pairs(a, b, pairs, sigma_a, sigma_b):
    points_a = []
    points_b = []
    noise = []
    usable = []
    diagnostics = []
    for entry in pairs:
        left = _trace_at(a,sigma_a,entry.first)
        right = _trace_at(b,sigma_b,entry.second)
        diagnostics.append({'landmark':entry.identity,'held_out':entry.withheld,'original':left,'return':right})
        if left['support'] and right['support']:
            points_a.append(left['ranged_xyz_m'])
            points_b.append(right['ranged_xyz_m'])
            noise.append(np.hypot(left['range_sd_m'],right['range_sd_m']))
            usable.append(entry)
    return np.array(points_a).reshape(-1,3),np.array(points_b).reshape(-1,3),np.array(noise),tuple(usable),diagnostics


def _orientation_details(first, second, fitted, transform, offset):
    new = (transform@first.T).T+offset
    residual = new-second
    distance = np.linalg.norm(residual,axis=-1)
    ledger = {}
    for row,v,d in zip(fitted,residual,distance):
        ledger[row.identity] = {'camera_frame_residual_xyz_m':v.tolist(),'distance_residual_m':float(d)}
    return ledger,distance


def pose_receipt(first,second,options):
    if first.info['field_id']!=second.info['field_id']:
        raise InputError('Choose a separate visit tracking the same declared physical room board.')
    pairs = _read_pairs(options.get('landmarks'),first.shape,second.shape)
    a,b = extract(first,calibrate(first,options),options),extract(second,calibrate(second,options),options)
    left,right = chart(first,a,options),chart(second,b,options)
    before,after,noise,usable,original_records = _supported_pairs(left,right,pairs,a.sd,b.sd)
    residual_limit = float_value(options.get('pose_holdout_limit_m',.065),'Holdout landmark return tolerance',.003,.8)
    training = np.array([not item.withheld for item in usable],dtype=bool)
    reserved = ~training
    if int(training.sum())<3:
        raise InputError('At least three training pairs need actual qualified three-dimensional returns.')
    if not any(one.withheld for one in pairs):
        raise InputError('A pose receipt needs at least one separately nominated held-out landmark.')
    train_a = before[training]
    train_b = after[training]
    base_weights = 1./np.maximum(noise[training],.005)**2
    weights = base_weights.copy()
    for _ in range(4):
        rotation,shift,ranges = _weighted_pose(train_a,train_b,weights)
        residual = np.linalg.norm((rotation@train_a.T).T+shift-train_b,axis=1)
        weights = base_weights/np.maximum(residual/residual_limit,1.)
    ledger,all_dist = _orientation_details(before,after,usable,rotation,shift)
    return_rms = float(np.sqrt(np.mean(all_dist[reserved]**2))) if reserved.any() else None
    rms = float(np.sqrt(np.mean(all_dist[training]**2)))
    validation = None if return_rms is None else bool(np.all(all_dist[reserved]<=residual_limit))
    flags = right.flags.copy()
    mark(flags,~right.valid,Reason.PARTNER_MISSING)
    codes = np.zeros(second.shape)
    for row in original_records:
        x,y = row['return']['native_column_row']
        if row['landmark'] in ledger:
            row.update(ledger[row['landmark']])
            codes[y,x] = 2 if row['held_out'] else 1
        else:
            codes[y,x] = 3
    return left,right,codes,flags,{'proper_camera_pose_rotation':rotation.tolist(),'camera_pose_translation_m':shift.tolist(),
        'geometric_alignment_requires_same_physical_landmarks':True,'rotation_determinant':float(np.linalg.det(rotation)),
        'training_pose_error_rms_m':rms,'held_out_pose_error_rms_m':return_rms,'held_out_original_confirms_pose':validation,
        'physical_holdout_error_limit_m':residual_limit,'independent_landmark_records':original_records,
        'noncollinear_spread_m2':ranges.tolist(),'native_training_pairs':int(training.sum()),'native_held_pairs':int(reserved.sum())}
