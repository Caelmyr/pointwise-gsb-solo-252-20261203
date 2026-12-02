"""Metric room-board checks on qualified independent camera rays."""

from dataclasses import dataclass
from math import degrees

import numpy as np
from scipy.ndimage import binary_erosion, label

from .detector import calibrate
from .geometry import Box, PixelLine
from .instrument import ray_components
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points
from .ranging import extract


@dataclass(frozen=True)
class Cartesian:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    slant: np.ndarray
    outside: np.ndarray
    flags: np.ndarray

    @property
    def valid(self):
        return self.flags==0

    @property
    def coordinates(self):
        return np.stack((self.x,self.y,self.z),axis=-1)


def axes(capture):
    x,y,factor = ray_components(capture)
    return np.stack((x/factor,y/factor,np.ones(capture.shape)/factor),axis=-1)


def chart(capture,observed,options):
    selected = Box.parse(options.get('roi'),capture.shape)
    unit = axes(capture)
    field = unit*observed.distance[...,None]
    flags = observed.flags.copy()
    excluded = ~selected.mask(capture.shape)
    mark(flags,excluded,Reason.OUTSIDE_REGION)
    x,y,z = np.moveaxis(field,-1,0)
    return Cartesian(x,y,z,observed.distance,excluded,flags)


def _effective_dimension(values, weights):
    coordinate = np.average(values,axis=0,weights=weights)
    centered = values-coordinate
    covariance = (centered.T*weights)@centered/np.sum(weights)
    mode,axes = np.linalg.eigh(covariance)
    return coordinate,mode,axes


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray
    offset: float
    fit_points: int
    retained_points: int
    fit_rms: float
    apparent_rank: tuple

    def signed_distance(self,coords):
        return coords@self.normal-self.offset

    def public(self):
        return {'normal_towards_positive_camera_axis':self.normal.tolist(),'plane_offset_m':self.offset,
                'camera_axis_intercept_m':self.offset/float(self.normal[2]) if abs(self.normal[2])>.02 else None,
                'angle_from_camera_axis_degrees':degrees(np.arccos(np.clip(self.normal[2],-1,1))),
                'used_original_pixels':self.fit_points,'retained_original_pixels':self.retained_points,
                'inlier_fit_error_rms_m':self.fit_rms,'scatter_eigenvalues_m2':list(self.apparent_rank)}


def weighted_plane(data, depth_sd, settings):
    minimum = int_value(settings.get('minimum_board_pixels',24),'Minimum independent board pixels',9,400)
    if len(data)<minimum:
        raise InputError('There are too few qualified original camera rays for a board plane.')
    high_weight = 1/np.maximum(depth_sd,.005)**2
    tolerance = float_value(settings.get('board_training_scale_m',.022),'Fitting reference residual scale',.002,1.)
    weight = high_weight.copy()
    for _ in range(5):
        center,mode,eigen = _effective_dimension(data,weight)
        normal = eigen[:,0]
        residual = np.abs((data-center)@normal)
        if mode[1]<1e-7 or not np.isfinite(mode).all():
            raise InputError('The board training rays do not cover a two-dimensional surface.')
        weight = high_weight / np.maximum(residual/tolerance,1.)
    normal = normal if normal[2]>=0 else -normal
    offset = float(center@normal)
    inliers = np.abs(data@normal-offset) <= 3*tolerance
    if np.count_nonzero(inliers)<minimum:
        raise InputError('The photographed board has too few fitting inliers at the selected physical scale.')
    residual_rms = float(np.sqrt(np.mean((data[inliers]@normal-offset)**2)))
    return Plane(normal,offset,len(data),int(inliers.sum()),residual_rms,tuple(float(v) for v in mode))


def signed_plane_chart(capture, metric, trained, options):
    data = metric.coordinates
    residual = trained.signed_distance(data)
    area = Box.parse(options.get('holdout_roi'),capture.shape) if options.get('holdout_roi') else None
    station_rows = []
    if area is not None:
        selected = area.mask(capture.shape) & metric.valid
        out = residual[selected]
        station_rows.append({'native_region_ltrb':area.as_list(),'held_out_available_pixels':int(selected.sum()),
                             'held_out_residual_rms_m':float(np.sqrt(np.mean(out*out))) if len(out) else None,
                             'held_out_bias_m':float(np.median(out)) if len(out) else None})
    return residual,station_rows


def board(capture, options, reference=None):
    physical = extract(capture,calibrate(capture,options),options,reference)
    metric = chart(capture,physical,options)
    train = Box.parse(options.get('training_roi',options.get('roi')),capture.shape)
    available = metric.valid & train.mask(capture.shape)
    if options.get('holdout_roi'):
        reserved = Box.parse(options['holdout_roi'],capture.shape)
        available &= ~reserved.mask(capture.shape)
    kept = metric.coordinates[available]
    model = weighted_plane(kept,physical.sd[available],options)
    residual,return_receipt = signed_plane_chart(capture,metric,model,options)
    limit = float_value(options.get('board_tolerance_m',.035),'Board flatness limit in metres',.002,10.)
    matches = metric.valid & (np.abs(residual)<=limit)
    return metric,model,residual,matches,{'checked_on_trained_rays':train.as_list(),'withheld_board_measurements':return_receipt,
                  'normal_misalignment_radians':float(np.arccos(np.clip(model.normal[2],-1.,1.))),
                  'absolute_ray_calibration':physical.provenance(),'board_fit':model.public(),
                  'maximum_measured_surface_flatness_error_m':limit,
                  'accepted_cells_in_qualified_detector':int(matches.sum()),
                  'board_outlying_measured_pixels':int(np.count_nonzero((~matches)&metric.valid))}


def slope_maps(metric, options):
    adjacent = int_value(options.get('normal_baseline_px',1),'Normal pixel baseline',1,8)
    shape = metric.x.shape
    if min(shape)<=adjacent*2:
        raise InputError('The chosen derivative baseline exceeds the received detector extent.')
    values = metric.coordinates
    interior = np.s_[adjacent:-adjacent,adjacent:-adjacent]
    dx = values[adjacent:-adjacent,2*adjacent:]-values[adjacent:-adjacent,:-2*adjacent]
    dy = values[2*adjacent:,adjacent:-adjacent]-values[:-2*adjacent,adjacent:-adjacent]
    valid = metric.valid
    keep = (valid[interior] & valid[adjacent:-adjacent,2*adjacent:] & valid[adjacent:-adjacent,:-2*adjacent]
            & valid[2*adjacent:,adjacent:-adjacent] & valid[:-2*adjacent,adjacent:-adjacent])
    max_jump = float_value(options.get('maximum_surface_jump_m',.25),'Maximum range jump for a physical local normal',.01,15.)
    cross = np.cross(dx,dy)
    norm = np.linalg.norm(cross,axis=-1)
    supported = keep & (norm>1e-7) & (np.abs(dx[...,2])<max_jump) & (np.abs(dy[...,2])<max_jump)
    normalized = np.divide(cross,norm[...,None],out=np.zeros_like(cross),where=norm[...,None]>1e-12)
    normalized *= np.where(normalized[...,2]>=0,1.,-1.)[...,None]
    flags = np.full(shape,int(Reason.CONTACT_UNWITNESSED),dtype=np.uint16)
    flags[interior] = np.where(supported,0,int(Reason.UNRESOLVED_GEOMETRY))
    normal = np.zeros((*shape,3))
    normal[interior] = normalized
    angle = np.degrees(np.arccos(np.clip(normal[...,2],-1,1)))
    return normal,angle,flags,{'derivative_baseline_in_native_px':adjacent,'maximum_allowed_adjacent_depth_jump_m':max_jump,
                              'qualified_local_normal_pixels':int(np.count_nonzero(flags==0))}


def connected_surface(metric,options):
    maximum = float_value(options.get('merged_depth_jump_m',.1),'Neighbour depth link maximum',.01,7.)
    minimum = int_value(options.get('minimum_component_pixels',12),'Minimum measured connected patch',2,6000)
    z = metric.z
    keep = metric.valid
    flat = np.flatnonzero(keep.ravel())
    root = np.arange(keep.size,dtype=int)
    labels = np.full(keep.size,0,dtype=np.int32)
    h,w = keep.shape
    def find(index):
        while root[index]!=index:
            root[index] = root[root[index]]
            index = root[index]
        return index
    for x,y,accept in ((1,0,keep[:,:-1]&keep[:,1:]&(np.abs(z[:,:-1]-z[:,1:])<=maximum)),
                       (0,1,keep[:-1,:]&keep[1:,:]&(np.abs(z[:-1,:]-z[1:,:])<=maximum))):
        rows,cols = np.where(accept)
        for col,row in zip(cols,rows):
            a,b = find(row*w+col),find((row+y)*w+col+x)
            root[max(a,b)] = min(a,b)
    parents = np.array([find(index) for index in flat],dtype=int)
    _,membership,counts = np.unique(parents,return_inverse=True,return_counts=True)
    retained = np.flatnonzero(counts>=minimum)
    lookup = np.zeros(len(counts),dtype=np.int32)
    lookup[retained] = np.arange(1,len(retained)+1)
    labels[flat] = lookup[membership]
    output = labels.reshape((h,w))
    records = []
    for identity in range(1,min(len(retained),80)+1):
        row,col = np.where(output==identity)
        records.append({'component':identity,'pixels':len(row),'axial_depth_median_m':float(np.median(z[row,col])),
                        'original_bounds_ltrb':[int(col.min()),int(row.min()),int(col.max()+1),int(row.max()+1)]})
    return output,{'native_neighbour_limit_m':maximum,'components_meeting_minimum':len(retained),'measured_components':records,
                   'unassigned_valid_pixels':int(np.count_nonzero(keep&(output==0)))}


def gauge_line(metric, options):
    ruler = PixelLine.from_options(options.get('line_start'),options.get('line_end'),metric.x.shape)
    coords = metric.coordinates
    evidence = []
    total = 0.
    previous = None
    pairs = 0
    for col,row in ruler.cells():
        supported = bool(metric.valid[row,col])
        current = coords[row,col] if supported else None
        step = float(np.linalg.norm(current-previous)) if current is not None and previous is not None else None
        pairs += step is not None
        total += step if step is not None else 0.
        evidence.append({'native_column':col,'native_row':row,'observed':supported,'measured_xyz_m':current.tolist() if supported else None,
                         'adjacent_distance_m':step,'whole_line_measured_m':total})
        previous = current
    end0,end1 = evidence[0],evidence[-1]
    chord = float(np.linalg.norm(np.array(end0['measured_xyz_m'])-end1['measured_xyz_m'])) if end0['observed'] and end1['observed'] else None
    return {'original_profile':evidence,'measured_piecewise_distance_m':total if pairs else None,'independent_end_chord_m':chord,
            'supported_neighbour_links':pairs,'complete_native_line':pairs==len(evidence)-1}


def compare_independent(initial,returned,options):
    if initial.input_hash==returned.input_hash or initial.info['field_id']!=returned.info['field_id']:
        raise InputError('Select a distinct optical visit identified as the same physical teaching field.')
    if initial.shape!=returned.shape or initial.sensor!=returned.sensor:
        raise InputError('The two visits do not share the same declared receiver ray grid.')
    first = extract(initial,calibrate(initial,options),options)
    second_cycle = options.get('repeat_cycle')
    repeated_options = options if second_cycle is None else options|{'cycle':second_cycle}
    if 'cycle' in repeated_options and repeated_options['cycle'] not in returned.cycles():
        raise InputError('The nominated original cycle is absent from the independent return.')
    second = extract(returned,calibrate(returned,repeated_options),repeated_options)
    a,b = chart(initial,first,options),chart(returned,second,repeated_options)
    common = a.valid & b.valid
    delta = b.slant-a.slant
    tolerance = float_value(options.get('repeat_tolerance_m',.075),'Two-visit range difference limit',.005,4.)
    scale = float_value(options.get('repeat_uncertainty_factor',2.),'Two-visit uncertainty multiple',0.,6.)
    noise = np.hypot(first.sd,second.sd)
    matched = common & (np.abs(delta)<=np.maximum(tolerance,scale*noise))
    mismatch = common & ~matched
    codes = np.select((matched,mismatch,a.valid&~b.valid,~a.valid&b.valid),(1,2,3,4),default=0)
    x,y = points(options.get('point',[initial.shape[1]//2,initial.shape[0]//2]),initial.shape)
    edge = common & ~binary_erosion(common)
    _,n_groups = label(mismatch)
    receipt = {'matching_measured_pixels':int(matched.sum()),'mismatch_measured_pixels':int(mismatch.sum()),
               'mismatch_components':int(n_groups),'joint_original_pixels':int(common.sum()),'joint_support_edge_pixels':int(edge.sum()),
               'original_camera_ray_grid_matches':True,'estimated_measurement_repeat_limit_m':tolerance,
               'reference_and_return_independent':[first.provenance(),second.provenance()],
               'repeat_codes':{'0':'Both unavailable','1':'Agrees','2':'Range changed','3':'Only first','4':'Only second'},
               'station':{'native_column_row':[x,y],'first_range_m':float(a.slant[y,x]) if a.valid[y,x] else None,
                          'returned_range_m':float(b.slant[y,x]) if b.valid[y,x] else None,
                          'physically_common_support':bool(common[y,x]),'difference_m':float(delta[y,x]) if common[y,x] else None}}
    return a,b,delta,codes,receipt
