"""Export qualified optical return points with their actual measurement identities."""

from dataclasses import dataclass
from io import StringIO
import csv

import numpy as np

from .display import paint
from .geometry import Box
from .instrument import ray_components
from .layers import Layer
from .native import InputError, compact_json, digest, int_value, zip_bytes


RANGE_LAYERS = frozenset(('absolute-range','first-range','repeat-range','slant','wrapped-range'))


@dataclass(frozen=True)
class Samples:
    columns: np.ndarray
    rows: np.ndarray
    slant: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    colors: np.ndarray
    box: Box
    stride: int
    original_layer: str
    source_digest: str

    @property
    def count(self):
        return len(self.columns)


def _resolve_layer(analysis, identity, capture):
    if identity not in RANGE_LAYERS or identity=='wrapped-range':
        raise InputError('Export only a resolved absolute slant-range result layer with calibrated rays.')
    layer = analysis.layer(identity)
    if layer.unit!='m' or layer.values.shape!=capture.shape:
        raise InputError('The saved optical range is not on this original physical camera grid.')
    if capture.input_hash not in analysis.input_hashes:
        raise InputError('The ray grid does not belong to an original acquisition used by this measurement.')
    if identity=='repeat-range' and len(analysis.input_hashes)==2 and capture.input_hash!=analysis.input_hashes[1]:
        raise InputError('The selected range image requires the actual independent returned camera rays.')
    if identity!='repeat-range' and capture.input_hash!=analysis.input_hashes[0]:
        raise InputError('The selected range image requires its original first camera rays.')
    return layer


def collect(analysis, capture, name, region=None, step=1):
    layer = _resolve_layer(analysis,name,capture)
    bounds = Box.parse(region,capture.shape)
    stride = int_value(step,'Retained native row and column stride',1,32)
    if bounds.pixel_count/stride**2>110_000:
        raise InputError('Narrow the measured region or export a larger native point stride.')
    ys = np.arange(bounds.top,bounds.bottom,stride)
    xs = np.arange(bounds.left,bounds.right,stride)
    grid = np.ix_(ys,xs)
    good = layer.valid[grid]
    local_y,local_x = np.where(good)
    rows,columns = ys[local_y],xs[local_x]
    slant = layer.values[rows,columns]
    if len(rows)<1:
        raise InputError('There are no independently qualified native distances in this export region.')
    ray_x,ray_y,ray_norm = ray_components(capture)
    z = slant/ray_norm[rows,columns]
    x = z*ray_x[rows,columns]
    y = z*ray_y[rows,columns]
    applied = paint(layer)[rows,columns]
    return Samples(columns,rows,slant,x,y,z,applied,bounds,stride,name,capture.input_hash)


def ply_bytes(samples):
    target = StringIO()
    target.write('\n'.join(('ply','format ascii 1.0','comment coordinates in metres',
                            f'comment physical_source_sha256 {samples.source_digest}',f'element vertex {samples.count}',
                            'property double x','property double y','property double z','property int detector_column',
                            'property int detector_row','property uchar red','property uchar green','property uchar blue',
                            'end_header'))+'\n')
    for x,y,z,col,row,color in zip(samples.x,samples.y,samples.z,samples.columns,samples.rows,samples.colors):
        r,g,b = color
        target.write(f'{x:.9f} {y:.9f} {z:.9f} {col} {row} {r} {g} {b}\n')
    return target.getvalue().encode('ascii')


def csv_bytes(samples):
    out = StringIO(newline='')
    sheet = csv.writer(out)
    sheet.writerow(('native_column','native_row','distance_along_camera_ray_m','native_cartesian_x_m',
                     'native_cartesian_y_m','native_cartesian_z_m','source_sha256'))
    for c,r,s,x,y,z in zip(samples.columns,samples.rows,samples.slant,samples.x,samples.y,samples.z):
        sheet.writerow((int(c),int(r),f'{s:.9f}',f'{x:.9f}',f'{y:.9f}',f'{z:.9f}',samples.source_digest))
    return out.getvalue().encode('utf-8')


def export_profile(analysis,capture, name, region, step, format):
    selected = collect(analysis,capture,name,region,step)
    if format=='csv':
        return csv_bytes(selected)
    if format=='ply':
        return ply_bytes(selected)
    if format!='zip':
        raise InputError('Choose CSV, PLY or a metric evidence ZIP.')
    file_set = {'metric-points.ply':ply_bytes(selected),'native-datum-points.csv':csv_bytes(selected)}
    cover = {'format':'rangephase-metric-evidence/1','optical_coordinates_unit':'metres',
             'source_sha256':capture.input_hash,'source_in_native_result':list(analysis.input_hashes),
             'input_receiver_sensor':capture.sensor,'derived_range_layer':name,'excluded_mask_pixels_not_exported':True,
             'pixel_coordinates_keep_native_orientation':True,'source_detector_region_ltrb':selected.box.as_list(),
             'native_point_stride_px':selected.stride,'optical_points_written':selected.count,
             'measurement_engine':analysis.version,'native_recipe':analysis.operation,'original_settings':analysis.options,
             'files':{path:{'bytes':len(raw),'sha256':digest(raw)} for path,raw in file_set.items()}}
    return zip_bytes(file_set|{'certificate.json':compact_json(cover)})


def measured_ray(analysis,capture,name,column,row):
    layer = _resolve_layer(analysis,name,capture)
    point = layer.point(column,row)
    calibrated_x,calibrated_y,normalizer = ray_components(capture)
    normal = float(normalizer[row,column])
    direction = [float(calibrated_x[row,column]/normal),float(calibrated_y[row,column]/normal),1./normal]
    result = {'native_column_row':[column,row],'source_capture_sha256':capture.input_hash,
              'metric_layer':name,'camera_ray_direction':direction,'relative_to':'Native calibrated camera center',
              'original_camera_intrinsics':capture.sensor,'range_reading':point}
    if point['value'] is None:
        return result|{'cartesian_xyz_m':None,'two_way_optical_path_m':None,'cartesian_axis_error_m':None}
    distance = point['value']
    lengths = [component*distance for component in direction]
    noise_layer = next((item for item in analysis.layers if item.identity=='range-uncertainty'),None)
    sigmas = None
    if noise_layer is not None and noise_layer.valid[row,column]:
        sigma = float(noise_layer.values[row,column])
        sigmas = [abs(component*sigma) for component in direction]
    return result|{'cartesian_xyz_m':lengths,'two_way_optical_path_m':2*distance,'cartesian_axis_error_m':sigmas}


def measured_distance(analysis,capture,name,first,second):
    left = measured_ray(analysis,capture,name,*first)
    right = measured_ray(analysis,capture,name,*second)
    x = left['cartesian_xyz_m']
    y = right['cartesian_xyz_m']
    difference = None
    separation = None
    if x is not None and y is not None:
        displacement = np.asarray(y)-x
        difference = displacement.tolist()
        separation = float(np.linalg.norm(displacement))
    return {'first_point':left,'second_point':right,'distance_m':separation,'cartesian_displacement_m':difference,
            'endpoint_native_support_required':True,'source_sha256':capture.input_hash}
