"""Review optical range boundaries without smoothing across unsupported detector cells."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label, maximum_filter, minimum_filter

from .detector import calibrate
from .geometry import Box, PixelLine
from .layers import Reason, mark
from .native import InputError, float_value, int_value, points
from .ranging import extract
from .surface import chart


@dataclass(frozen=True)
class Boundaries:
    jump: np.ndarray
    signed_x: np.ndarray
    signed_y: np.ndarray
    flagged: np.ndarray
    step_codes: np.ndarray
    result: object
    metrics: dict


def _axial_links(measured,lag):
    height,width = measured.z.shape
    valid = measured.valid
    z = measured.z
    x = np.zeros((height,width))
    y = np.zeros_like(x)
    x_supported = np.zeros(x.shape,dtype=bool)
    y_supported = np.zeros_like(x_supported)
    x[:,lag:] = z[:,lag:]-z[:,:-lag]
    y[lag:,:] = z[lag:,:]-z[:-lag,:]
    x_supported[:,lag:] = valid[:,lag:]&valid[:,:-lag]
    y_supported[lag:,:] = valid[lag:,:]&valid[:-lag,:]
    if lag>1:
        for slot in range(1,lag):
            x_supported[:,lag:] &= valid[:,slot:width-lag+slot]
            y_supported[lag:,:] &= valid[slot:height-lag+slot,:]
    return x,y,x_supported,y_supported


def trace_range_edges(capture,options,reference=None):
    physical = extract(capture,calibrate(capture,options),options,reference)
    measured = chart(capture,physical,options)
    lag = int_value(options.get('edge_link_px',1),'Native edge baseline in pixels',1,10)
    if lag>=min(capture.shape):
        raise InputError('The chosen edge baseline exceeds the original detector.')
    x,y,vx,vy = _axial_links(measured,lag)
    threshold = float_value(options.get('edge_minimum_jump_m',.25),'Minimum physical range step',.008,50.)
    dy = np.where(vy,np.abs(y),0.)
    dx = np.where(vx,np.abs(x),0.)
    largest = np.maximum(dx,dy)
    mask = vx|vy
    supported = mask&(largest>threshold)
    both = (dy>threshold)&(dx>threshold)
    codes = np.select((both, dx>threshold,dy>threshold),(3,1,2),default=0)
    edge_labels,n = label(supported)
    flags = measured.flags.copy()
    mark(flags,~mask,Reason.PARTNER_MISSING)
    region_rows = []
    for k in range(1,min(n,64)+1):
        selected = edge_labels==k
        rr,cc = np.where(selected)
        region_rows.append({'edge_group':k,'supported_pixels':int(selected.sum()),
                            'measured_native_bbox':[int(cc.min()),int(rr.min()),int(cc.max()+1),int(rr.max()+1)],
                            'maximum_axial_jump_m':float(largest[selected].max()),
                            'median_axial_jump_m':float(np.median(largest[selected]))})
    x_flag = flags.copy()
    y_flag = flags.copy()
    mark(x_flag,~vx,Reason.PARTNER_MISSING)
    mark(y_flag,~vy,Reason.PARTNER_MISSING)
    return Boundaries(largest,x,y,flags,codes,physical,{
        'measured_edge_groups':n,'groups_from_actually_supported_neighbours':region_rows,
        'measured_edge_pixels':int(supported.sum()),'minimum_physical_discontinuity_m':threshold,'original_link_px':lag,
        'axis_support_missing_counts':[int(np.count_nonzero(x_flag)),int(np.count_nonzero(y_flag))],
        'edge_direction_codes':{'0':'No measured jump','1':'Across detector columns','2':'Across detector rows','3':'Both directions'},
    }),x_flag,y_flag


def _neighbour_depth(measured, window):
    observed_min = minimum_filter(np.where(measured.valid,measured.z,np.inf),size=window,mode='constant',cval=np.inf)
    observed_max = maximum_filter(np.where(measured.valid,measured.z,-np.inf),size=window,mode='constant',cval=-np.inf)
    return observed_min,observed_max


def edge_intermediate(capture, options, reference=None):
    physical = extract(capture,calibrate(capture,options),options,reference)
    measured = chart(capture,physical,options)
    window = int_value(options.get('boundary_neighbourhood_px',7),'Measured edge neighborhood size',3,19)
    if not window%2:
        raise InputError('Use an odd-size neighborhood centered on the measured detector pixel.')
    lo,hi = _neighbour_depth(measured,window)
    width = np.zeros(capture.shape)
    np.subtract(hi,lo,out=width,where=np.isfinite(lo)&np.isfinite(hi))
    near = np.where(np.isfinite(lo),lo,0.)
    fraction = np.divide(measured.z-near,width,out=np.zeros(capture.shape),where=width>1e-8)
    gap = float_value(options.get('edge_neighbourhood_gap_m',.3),'Minimum nearby physical separation',.02,20.)
    tail = float_value(options.get('edge_intermediate_fraction',.15),'Minimum relative separation from each nearby surface',.05,.45)
    flags = measured.flags.copy()
    qualified = measured.valid&(width>=gap)
    mark(flags,~qualified,Reason.UNRESOLVED_GEOMETRY)
    intermediate = qualified&(fraction>tail)&(fraction<1.-tail)
    codes = np.select((intermediate,qualified&(fraction<=tail),qualified&(fraction>=1-tail)),(2,1,3),default=0)
    band_residual = physical.residual
    limit = float_value(options.get('edge_range_residual_warning',2.),'Measured phase residual warning',.5,18.)
    disagree = intermediate&(band_residual>limit)
    x,y = points(options.get('point',[capture.shape[1]//2,capture.shape[0]//2]),capture.shape)
    return width,fraction,codes,flags,{
        'native_neighborhood_size_px':window,'minimum_measured_surfaces_gap_m':gap,
        'physical_boundary_pixels':int(np.count_nonzero(qualified)),
        'range_intermediate_pixels':int(intermediate.sum()),'intermediate_high_phase_disagreement_pixels':int(disagree.sum()),
        'candidate_label_is_not_path_identification':True,'range_fit_assessment':physical.provenance(),
        'native_station':{'coordinate':[x,y],'nearby_range_m':[float(lo[y,x]),float(hi[y,x])] if qualified[y,x] else None,
                          'intermediate_relative_range':float(fraction[y,x]) if qualified[y,x] else None,'depth_code':int(codes[y,x])},
    }


def edge_profile(capture,options,reference=None):
    detected,fx,fy = trace_range_edges(capture,options,reference)
    measured = chart(capture,detected.result,options)
    line = PixelLine.from_options(options.get('line_start'),options.get('line_end'),capture.shape)
    rows = []
    prior = None
    change_span = []
    for x,y in line.cells():
        okay = bool(measured.valid[y,x])
        axial = float(measured.z[y,x]) if okay else None
        shift = axial-prior if prior is not None and axial is not None else None
        if shift is not None:
            change_span.append(abs(shift))
        rows.append({'column':x,'row':y,'true_3d_depth_m':axial,'previous_measured_segment_jump_m':shift,
                     'native_baseline_edge_class':int(detected.step_codes[y,x]),'adjacent_link_available':shift is not None})
        prior = axial
    return detected,fx,fy,{'native_original_edge_profile':rows,'maximum_observed_trace_jump_m':max(change_span,default=None),
                           'missing_profile_links':len(rows)-1-len(change_span),'source_line':[list(line.start),list(line.end)]}
