"""Public image-layer adapters for the normal calibration and quality tools."""

from types import MappingProxyType

import numpy as np

from . import clocking, crossband, edges, finite_gate, metric_check, phase_metrology, phase_quality, receiver_audit, thermal_field, uncertainty
from .layers import Reason, mark


def attach(raster, brief, bounds_flags):
    def record(layers, report, key, title, unit='px'):
        return tuple(layers),report|{'primary_metric':brief(title,report[key],unit)}

    def gate_schedule(capture,options,other):
        output = clocking.measure(capture,options)
        flags = output.flags
        layers = (
            raster('actual-shutters','Union of actual optical gate time','s',output.total_shutter,flags),
            raster('gate-overlap','Measured simultaneous optical exposure','s',output.colliding_shutter,flags),
            raster('unseen-clock','Longest unsupported original interval','s',output.longest_gap,flags),
            raster('design-rank','Independently measured phase dimensions','rank',output.rank,flags,'zones',(0,3)),
            raster('phase-hole','Maximum gap between supported gate angles','°',output.maximum_angular_gap,flags),
            raster('design-condition','Fitting condition from measured phase angles','ratio',output.condition,flags),
            raster('schedule-support','Optical schedule qualification','supported',output.support,flags,'zones',(0,1)),
        )
        return record(layers,output.summary,'qualified_detector_pixels','Timing-qualified detector pixels')

    def compare_schedules(capture,options,other):
        first,second,codes,summary = clocking.compare_origins(capture,other,options)
        _,area = bounds_flags(capture,options)
        return record((
            raster('schedule-repeat','Common physically recorded gate support','class',codes,area,'zones',(0,3)),
            raster('initial-clock','First measured original gate union','s',first.total_shutter,first.flags),
            raster('returned-clock','New original gate union','s',second.total_shutter,second.flags),
            raster('clock-change','New minus old measured maximum gap','s',second.longest_gap-first.longest_gap,
                    first.flags|second.flags,'diverging'),
        ),summary,'joint_timing_qualified_pixels','Jointly timing-qualified pixels')

    def clock_efficiency(capture,options,other):
        result,rate,summary = clocking.timing_efficiency(capture,options)
        return record((
            raster('clock-efficiency','Actual fraction of original time available','fraction',rate,result.flags,'magnitude',(0,1)),
            raster('remaining-clock','Native measured time','s',result.total_shutter,result.flags),
            raster('permitted-clock','Optical schedule admission','class',result.support,result.flags,'zones',(0,1)),
        ),summary,'efficiency_qualified_pixels','Pixels with enough original exposure')

    def gate_check(capture,options,other):
        output = phase_quality.gate_holdout(capture,options)
        _,area = bounds_flags(capture,options)
        views = (
            raster('predicted-gate','Predicted independent optical gate','ADU',output.predicted,output.flags),
            raster('gate-residual','Original minus predicted withheld gate','ADU',output.difference,output.flags,'diverging'),
            raster('gate-residual-sigma','Independent gate error in measured noise','sigma',output.normalized,output.flags,'diverging'),
            raster('gate-verdict','Held gate witness states','class',output.decisions,area,'zones',(0,2)),
        )
        return record(views,output.records,'qualified_withheld_pixels','Original pixels that can be checked')

    def jackknife(capture,options,other):
        spread,rms,counter,supported,flags,result = phase_quality.gate_jackknife(capture,options)
        return record((
            raster('phase-removal-span','Largest phase shift from withholding one real gate','rad',spread,flags),
            raster('phase-shift-rms','RMS of original gate-removal effects','rad',rms,flags),
            raster('influential-gate','Original counter of strongest influence','counter',counter,flags,'magnitude'),
            raster('remaining-gate-fits','Supported independent leave-out fits','fits',supported,None,'magnitude'),
        ),result,'qualifying_pixels_under_gate_removal','Pixels stable across gate removal')

    def waveform_distortion(capture,options,other):
        result = phase_quality.harmonic_distortion(capture,options)
        return record((
            raster('secondary-harmonic','Second harmonic relative to original modulation','fraction',result.secondary,result.flags),
            raster('phase-change','Change to phase under measured waveform model','rad',result.phase,result.flags,'diverging'),
            raster('higher-harmonic-residual','Original higher-model residual','weighted square',result.residual,result.flags),
            raster('waveform-fit-benefit','Original fit error reduction','weighted square',result.model_gain,result.flags),
        ),result.records,'suspect_waveform_pixels','Original pixels showing waveform distortion')

    def withheld_band(capture,options,other):
        output = crossband.separate_band(capture,options,other)
        _,area = bounds_flags(capture,options)
        fit_flags = output.fitted.flags|area
        views = (
            raster('band-return-state','Independent frequency response qualification','class',output.status,area,'zones',(0,4)),
            raster('absolute-range','Distance from other original bands','m',output.fitted.distance,fit_flags),
            raster('band-return-error','Independent band phase disagreement','rad',output.residual,output.hold_flags,'diverging'),
            raster('band-normalized-error','Independent phase error in measured noise','sigma',output.score,output.hold_flags,'diverging'),
            raster('band-expected-phase','Predicted unused band phase','rad',output.expected_phase,fit_flags,'phase',(-np.pi,np.pi)),
        )
        return record(views,output.summary,'valid_original_band_return_pixels','Pixels checked by an unused frequency')

    def alias_pairs(capture,options,other):
        viable,selected,range_error,period,flags,result = crossband.local_alias_catalog(capture,options,other)
        _,area = bounds_flags(capture,options)
        return record((
            raster('possible-pair-count','Independent frequency pairs with original data','pairs',viable,area,'magnitude'),
            raster('pair-resolution-count','Pairs with resolved absolute range','pairs',selected,area,'magnitude'),
            raster('branch-gap','Disagreement between ranges from separate band pairs','m',range_error,flags),
            raster('longest-cycle','Longest usable single-band optical cycle','m',period,area),
        ),result,'measured_disagreeing_pair_choices','Pixels with disagreeing original band-pair fits')

    def repeat_frequency(capture,options,other):
        left,right,common,error,flags,result = crossband.frequency_support_transfer(capture,other,options)
        _,area = bounds_flags(capture,options)
        return record((
            raster('repeat-band-support','Common frequency-camera support','bands',common,area,'magnitude'),
            raster('original-band-support','Qualified bands in first visit','bands',left,area,'magnitude'),
            raster('return-band-support','Qualified bands in second visit','bands',right,area,'magnitude'),
            raster('original-phase-change','RMS cross-visit phase change in common bands','rad',error,flags|area),
        ),result,'some_common_phasor_pixels','Pixels with the same recorded frequency')

    def thermal_map(capture,options,other):
        output = thermal_field.spatial_reference(capture,options,other)
        view = output.choice
        layers = (
            raster('native-thermal-rate','Per-pixel independent temperature phase slope','rad / °C',view.slope,output.field_flags,'diverging'),
            raster('local-thermal-rate','Neighborhood-supported temperature slope','rad / °C',output.spatial_slope,output.spatial_flags,'diverging'),
            raster('raw-thermal-return','Direct original reference prediction residual','rad',output.independent_error,output.residual_flags),
            raster('pool-thermal-return','Neighborhood reference prediction residual','rad',output.pooled_error,output.spatial_flags),
            raster('thermal-originals','Native training temperature count','exposures',view.count,None,'magnitude'),
            raster('thermal-neighborhood','Thermal neighborhoods with actual original support','fraction',output.neighborhood_support,
                   output.field_flags,'magnitude',(0,1)),
        )
        return record(layers,output.summary,'independent_direct_field_acceptance_pixels','Pixels confirmed by a separate temperature')

    def thermal_repeat(capture,options,other):
        first,second,change,flags,summary = thermal_field.compare_receivers(capture,other,options)
        _,area = bounds_flags(capture,options)
        return record((
            raster('temperature-repeat-change','Independent change in native thermal zero','rad',change,flags|area,'diverging'),
            raster('first-temperature-rate','First observed thermal coefficient','rad / °C',first.slope,flags|area,'diverging'),
            raster('second-temperature-rate','Independent observed thermal coefficient','rad / °C',second.slope,flags|area,'diverging'),
        ),summary,'independent_thermal_transfer_match','Thermal transfer agreement pixels')

    def finite_window(capture,options,other):
        report = finite_gate.compare_at_station(capture,options)
        x,y = report['native_station_column_row']
        frame,mask = capture.frame(0)
        _,area = bounds_flags(capture,options)
        flags = area.copy()
        mark(flags,~mask,Reason.MISSING_FRAME)
        marker = np.zeros(capture.shape)
        marker[y,x] = report['linear_radial_motion']['radial_speed_m_s']
        single = np.full(capture.shape,int(Reason.OUTSIDE_REGION),dtype=np.uint16)
        single[y,x] = flags[y,x]
        return (raster('model-station','Recorded original at the selected station','ADU',frame,flags,'gray'),
                raster('estimated-station-rate','Motion model radial speed at the original pixel','m/s',marker,single,'diverging')),report|{
            'primary_metric':brief('Fitted physical radial speed',report['linear_radial_motion']['radial_speed_m_s'],'m/s')}

    def range_interval(capture,options,other):
        result = uncertainty.measure_interval(capture,options,other)
        flags = result.flags
        return record((
            raster('lower-confidence-range','Lower fitted optical range confidence','m',result.low,flags),
            raster('upper-confidence-range','Upper fitted optical range confidence','m',result.high,flags),
            raster('uncertainty-width','Conditional optical range uncertainty','m',result.high-result.low,flags),
            raster('thermal-range-noise','Temperature phase-reference contribution','m',result.thermal_sd,flags),
            raster('alternative-range-span','Compatible alternative optical branches','m',result.nonlocal_candidates,flags),
        ),result.summary,'interval_supported_pixels','Range intervals supported by original gates')

    def room_limits(capture,options,other):
        interval,review,report = uncertainty.physical_limits(capture,options,other)
        _,area = bounds_flags(capture,options)
        return record((
            raster('range-inspection','Physical room-depth interval status','class',review,area,'zones',(0,3)),
            raster('interval-width','Conditional original range confidence width','m',interval.high-interval.low,interval.flags),
            raster('range','Qualified optical range estimate','m',interval.estimate.distance,interval.flags),
        ),report,'entire_interval_inside','Measured ranges inside the allowed interval')

    def sensitivity(capture,options,other):
        changes,flags,summary = uncertainty.local_sensitivity(capture,options,other)
        return record((raster('range-sensitivity','Physically compatible local range perturbation span','m',changes,flags),),
                       summary,'local_admissible_range_pixels','Locally bounded native distance pixels')

    def independent_gauges(capture,options,other):
        metric,marks,summary = metric_check.check_gauges(capture,options,other)
        _,area = bounds_flags(capture,options)
        return record((
            raster('gauge-stations','Independent physical gauge locations','class',marks,area,'zones',(0,3)),
            raster('gauge-depth','Observed axial room depth','m',metric.z,metric.flags),
            raster('slant','Original fitted distance along each camera ray','m',metric.slant,metric.flags),
        ),summary,'physically_confirmed_gauges','Independent distance gauges confirmed','gauges')

    def board_pose(capture,options,other):
        first,second,codes,flags,summary = metric_check.pose_receipt(capture,other,options)
        _,area = bounds_flags(other,options)
        return record((
            raster('board-pose-landmarks','Training, held and unavailable physical landmarks','class',codes,area,'zones',(0,3)),
            raster('returned-board-depth','Independently observed returned board axial depth','m',second.z,flags),
            raster('first-board-depth','First observed board axial depth','m',first.z,first.flags),
        ),summary,'held_out_pose_error_rms_m','Held native landmark residual','m')

    def reference_holdout(capture,options,other):
        output = receiver_audit.held_reference(capture,options)
        _,area = bounds_flags(capture,options)
        return record((
            raster('reference-original','Actually received independent reference code','ADU',output.raw,output.flags,'gray'),
            raster('reference-prediction','Code predicted from separate original references','ADU',output.model,output.flags),
            raster('reference-error','Independent camera reference bias','ADU',output.error,output.flags,'diverging'),
            raster('reference-fit-state','Independent reference measurement acceptance','code',output.status,area,'zones',(0,2)),
        ),output.report,'accepted_holdout_pixels','Independent reference agreement')

    def receiver_structure(capture,options,other):
        gains,dark,codes,flags,report = receiver_audit.fixed_spatial_structure(capture,options)
        return record((
            raster('flat-deviation','Receiver flat gain deviation from measured neighbors','ratio',gains,flags,'diverging'),
            raster('dark-deviation','Receiver dark deviation from measured neighbors','ADU',dark,flags,'diverging'),
            raster('receiver-fixed-state','Independent gain and dark outlier classes','code',codes,flags,'zones',(0,3)),
        ),report,'dark_and_gain_outliers','Pixels with both gain and dark anomalies')

    def saturation(capture,options,other):
        total,ceil,floor,fraction,flags,summary = receiver_audit.saturation_inventory(capture,options)
        return record((
            raster('saturation-count','Original supported codes at the ceiling','gates',ceil,flags,'magnitude'),
            raster('underflow-count','Original supported codes at the floor','gates',floor,flags,'magnitude'),
            raster('observed-gates','Independently observed original gates','gates',total,flags,'magnitude'),
            raster('censored-fraction','Fraction of original gates outside usable code range','fraction',fraction,flags,'magnitude',(0,1)),
        ),summary,'saturated_original_codes','Clipped original detector codes','codes')

    def depth_edges(capture,options,other):
        result,flags_x,flags_y = edges.trace_range_edges(capture,options,other)
        _,area = bounds_flags(capture,options)
        return record((
            raster('depth-jump','Measured rise across originally supported neighboring rays','m',result.jump,result.flagged),
            raster('depth-horizontal','Signed depth change across original columns','m',result.signed_x,flags_x,'diverging'),
            raster('depth-vertical','Signed depth change across original rows','m',result.signed_y,flags_y,'diverging'),
            raster('edge-class','Original range edge direction','code',result.step_codes,area,'zones',(0,3)),
        ),result.metrics,'measured_edge_pixels','Physically supported range edge pixels')

    def intermediate_depth(capture,options,other):
        spread,fraction,code,flags,summary = edges.edge_intermediate(capture,options,other)
        return record((
            raster('axial-depth-span','Native neighborhood depth span','m',spread,flags),
            raster('between-surface-range','Intermediate fraction between measured nearby surfaces','fraction',fraction,flags,'magnitude'),
            raster('between-surface-code','Possible depth edge mixing','code',code,flags,'zones',(0,3)),
        ),summary,'range_intermediate_pixels','Original possible intermediate range pixels')

    def edge_line(capture,options,other):
        boundary,fx,fy,options_report = edges.edge_profile(capture,options,other)
        return record((raster('edge-jump','Native neighbors measured depth step','m',boundary.jump,boundary.flagged),),
                       boundary.metrics|options_report,'maximum_observed_trace_jump_m','Maximum original profile step','m')

    def angle_audit(capture,options,other):
        observed,report = phase_metrology.analyze(capture,options)
        _,area = bounds_flags(capture,options)
        layers = (
            raster('angle-native','Native original gate intensity','ADU',observed.source,observed.flags,'gray'),
            raster('angle-after','Actual board residual after the fitted gate angle','ADU',observed.after,observed.flags,'diverging'),
            raster('angle-before','Actual board residual before the fitted gate angle','ADU',observed.prior,observed.flags,'diverging'),
            raster('angle-normalized','Independent native gate error in measured noise','sigma',observed.normalized,observed.flags,'diverging'),
            raster('angle-holdout','Original angle training and verification support','class',observed.witness,area,'zones',(0,3)),
        )
        return record(layers,report,'shown_independent_gate_pixels','Native pixels independently verifying the angle')

    def phase_basis(capture,options,other):
        observed,report = phase_metrology.complete_phase_set(capture,options)
        _,area = bounds_flags(capture,options)
        views = (
            raster('angle-qualified','Original phase result support and measured board scope','class',observed.witness,area,'zones',(0,3)),
            raster('independent-board-angle-error','Withheld board after recovering original gate angle','sigma',observed.normalized,
                   observed.flags,'diverging'),
            raster('actual-board-raw','Original encoded gauge-board exposure','ADU',observed.source,observed.flags,'gray'),
        )
        return record(views,report,'actual_supported_gate_count','Independently supported optical gate angles','gates')

    return MappingProxyType({
        'gate-schedule':('Native gate time and angle coverage','Capture','Use actual shutter bounds and gate phases to qualify per-pixel independent support.',gate_schedule,'none'),
        'schedule-return':('Independent gate-schedule return','Review','Compare the physical shutter coverage of two separately acquired gate stacks.',compare_schedules,'required'),
        'clock-efficiency':('Native gate exposure efficiency','Capture','Read lost supported time and actual shutter duty a pixel at a time.',clock_efficiency,'none'),
        'held-gate':('Independent phase gate prediction','Measurement','Fit the other original gates and predict one actual held gate.',gate_check,'none'),
        'gate-influence':('Native gate influence','Measurement','Measure how absolute phase changes when original gates are withheld.',jackknife,'none'),
        'waveform-distortion':('Optical waveform distortion','Measurement','Compare two measured harmonic models on actual native gates.',waveform_distortion,'none'),
        'held-band':('Independent modulation band witness','Review','Predict phase in a distinctly recorded modulation frequency left out of the fit.',withheld_band,'optional'),
        'alias-pairs':('Actual optical cycle ambiguity','Measurement','List actual paired-phase distances and where otherwise compatible choices disagree.',alias_pairs,'optional'),
        'band-return':('Common modulation support of two visits','Review','Compare original frequency support before comparing range results.',repeat_frequency,'required'),
        'thermal-field':('Spatial thermal phase calibration check','Calibration','Compare per-pixel and supported neighborhood phase drift on unused temperature originals.',thermal_map,'optional'),
        'thermal-return':('Independent thermal reference return','Calibration','Measure whether a separately captured temperature-reference sweep retains phase zero.',thermal_repeat,'required'),
        'finite-window':('Motion over original shutter windows','Motion','Compare models integrating each measured optical shutter at a native detector point.',finite_window,'none'),
        'range-interval':('Original range confidence intervals','Review','Propagate phase reference, independent read noise and alternate branches into qualified range bounds.',range_interval,'optional'),
        'room-limits':('Physical range limit receipt','Review','Compare the complete conditional range interval with specified room limits.',room_limits,'optional'),
        'sensitivity':('Range fit sensitivity','Review','Probe physically nearby absolute ranges against the measured phase residual.',sensitivity,'optional'),
        'physical-gauges':('Independent two-point room gauges','Review','Check actual calibrated ray distances using independent physical ruler entries.',independent_gauges,'optional'),
        'room-board-pose':('Room-board pose from native landmarks','Review','Fit a proper rigid pose using actual ranged landmarks and check independently withheld ones.',board_pose,'required'),
        'held-receiver':('Independent receiver reference test','Calibration','Check dark or flat prediction against one physically unused original.',reference_holdout,'none'),
        'receiver-structure':('Receiver fixed-pattern structure','Capture','Separate dark and relative response spatial outliers using observed neighborhoods.',receiver_structure,'none'),
        'saturated-buckets':('Original detector saturation inventory','Capture','Count real clipped codes separately from missing gate originals.',saturation,'none'),
        'depth-edges':('Supported depth discontinuities','Review','Read actual native depth jumps without crossing unavailable detector data.',depth_edges,'optional'),
        'edge-intermediate':('Native range at optical boundaries','Review','Report possible intermediate range where two actual physical depths are nearby.',intermediate_depth,'optional'),
        'gate-angle-audit':('Independent gate angle metrology','Calibration','Estimate a physical gate angle from the gauged board and verify on independent pixels.',angle_audit,'none'),
        'phase-basis-audit':('Measured optical phase-step basis','Calibration','Rebuild the original angle design from separately supported gauge-board observations.',phase_basis,'none'),
        'edge-profile':('Original depth boundary profile','Review','Read physical step heights along a trace using only recorded native neighbors.',edge_line,'optional'),
    })
