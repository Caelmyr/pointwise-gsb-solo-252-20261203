"""Immutable, bounded native observation packages for coherent active range measurements."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as npformat

VERSION = "rangephase-observation/1"
MAX_ZIP = 32 * 1024**2
MAX_EXPANDED = 64 * 1024**2
MAX_CELLS = 9_000_000
KEY = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class InputError(ValueError):
    """The caller can correct the input and try again."""


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    return value


def string_value(value, label, length=100):
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} is required.")
    cleaned = value.strip()
    if len(cleaned) > length or any(ord(ch) < 32 for ch in cleaned):
        raise InputError(f"{label} contains unsupported characters or is too long.")
    return cleaned


def key_value(value, label):
    text = string_value(value, label, 40)
    if not KEY.fullmatch(text):
        raise InputError(f"{label} must use lowercase letters, numbers, hyphens or underscores.")
    return text


def float_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InputError(f"{label} needs a numeric value.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return float(value)


def int_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{label} needs a whole number.")
    if not minimum <= value <= maximum:
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return value


def points(value, shape, label="Point"):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError(f"{label} needs column and row coordinates.")
    height, width = shape
    return (int_value(value[0], f"{label} column", 0, width - 1),
            int_value(value[1], f"{label} row", 0, height - 1))


def digest(data):
    return sha256(data).hexdigest()


def _json_scalar(element):
    if isinstance(element,np.generic):
        return element.item()
    raise TypeError(f"Unsupported JSON summary value {type(element).__name__}.")


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False,default=_json_scalar).encode("utf-8")


def _reject_constant(name):
    raise InputError(f"A metadata number may not use {name}.")


def _unique_keys(items):
    record = {}
    for name, value in items:
        if name in record:
            raise InputError(f"Metadata repeats the key {name}.")
        record[name] = value
    return record


def read_json(data):
    try:
        return json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Metadata must contain valid UTF-8 JSON.") from exc


def zip_bytes(files):
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, payload in sorted(files.items()):
            member = ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compresslevel=6)
    return output.getvalue()


MAX_FRAMES = 360
MAX_DIMENSION = 320
def npy_bytes(array):
    target=BytesIO()
    np.save(target,np.ascontiguousarray(array),allow_pickle=False)
    return target.getvalue()


def read_numerical(payload,label,cell_cap=MAX_CELLS):
    stream=BytesIO(payload)
    try:
        if npformat.read_magic(stream)!=(1,0):
            raise InputError(f"{label} needs NPY version 1.")
        shape,fortran,data_type=npformat.read_array_header_1_0(stream,max_header_size=4096)
    except InputError:
        raise
    except (ValueError,EOFError) as exc:
        raise InputError(f"{label} is not a valid numerical array.") from exc
    if not 1<=len(shape)<=3 or any(size<1 for size in shape):
        raise InputError(f"{label} uses an invalid numerical shape.")
    size=math.prod(shape)
    if data_type.kind not in "biuf" or data_type.itemsize not in (1,2,4,8) or fortran or size>cell_cap:
        raise InputError(f"{label} exceeds the supported numerical representation.")
    if size*data_type.itemsize!=len(payload)-stream.tell():
        raise InputError(f"The byte count of {label} differs from its declared extent.")
    return np.frombuffer(payload,dtype=data_type,offset=stream.tell()).reshape(shape)


def _stack(value,label,shape=None):
    if value.ndim!=3 or not 1<=len(value)<=MAX_FRAMES or any(not 16<=v<=MAX_DIMENSION for v in value.shape[1:]):
        raise InputError(f"{label} must contain 1 to {MAX_FRAMES} equally sized 16–{MAX_DIMENSION} pixel frames.")
    if shape is not None and value.shape[1:]!=shape:
        raise InputError(f"{label} is on a different physical detector grid.")
    if value.dtype.kind!="u" or value.dtype.itemsize!=2:
        raise InputError(f"{label} must contain native unsigned 16-bit counts.")


SPEED_OF_LIGHT = 299_792_458.0
KINDS = frozenset(('Synthetic indoor teaching observation', 'Instrument observation'))
NATIVE_FAMILIES = ('camera', 'dark', 'flat', 'calibration')
FIELDS = frozenset(k for family in NATIVE_FAMILIES for k in (family, family + '_support'))


@dataclass(frozen=True)
class Gate:
    counter: int
    frequency_hz: int
    phase_degrees: float
    start_s: float
    stop_s: float
    temperature_c: float
    cycle: str
    board_range_m: float | None

    @classmethod
    def read(cls, raw, family):
        item = object_value(raw, 'Original gate record')
        start = float_value(item.get('start_s'), 'Gate start in seconds', 0, 10**8)
        stop = float_value(item.get('stop_s'), 'Gate stop in seconds', 0, 10**8)
        if stop <= start:
            raise InputError('A gate stop must be later than its original start.')
        board_range = item.get('board_range_m')
        if board_range is not None:
            if family != 'calibration':
                raise InputError('Only an independent calibration original can declare board range.')
            board_range = float_value(board_range, 'Gauged board distance in metres', .005, 200.)
        return cls(
            int_value(item.get('counter'), 'Original gate counter', 0, 2**45),
            int_value(item.get('frequency_hz'), 'Active modulation frequency in hertz', 100_000, 600_000_000),
            float_value(item.get('phase_degrees'), 'Measured gate phase in degrees', -720, 720),
            start, stop,
            float_value(item.get('temperature_c'), 'Receiver temperature in Celsius', -90, 150),
            key_value(item.get('cycle'), 'Physical gate cycle'), board_range,
        )

    @property
    def mid_s(self):
        return (self.start_s + self.stop_s) / 2

    @property
    def duration_s(self):
        return self.stop_s - self.start_s

    @property
    def phase_rad(self):
        return math.radians(self.phase_degrees)

    def public(self):
        return {
            'counter': self.counter, 'frequency_hz': self.frequency_hz,
            'phase_degrees': self.phase_degrees, 'start_s': self.start_s,
            'stop_s': self.stop_s, 'temperature_c': self.temperature_c,
            'cycle': self.cycle, 'board_range_m': self.board_range_m,
        }


@dataclass(frozen=True)
class Capture:
    info: dict
    fields: dict
    gates: dict
    input_hash: str

    @property
    def title(self):
        return self.info['title']

    @property
    def sensor(self):
        return self.info['sensor']

    @property
    def shape(self):
        return self.fields['camera'].shape[1:]

    @property
    def pitch(self):
        return None

    def array(self, key):
        return self.fields.get(key)

    def support(self, family):
        pixels = self.fields.get(family)
        if pixels is None:
            raise InputError('This original family was not acquired.')
        mask = self.fields.get(family + '_support')
        if mask is None:
            return np.ones(pixels.shape, dtype=bool)
        return np.broadcast_to(mask, pixels.shape).astype(bool, copy=False)

    def frame(self, index, family='camera'):
        stack = self.fields.get(family)
        if stack is None or not 0 <= index < len(stack):
            raise InputError(f'No original gate {index} in {family}.')
        return stack[index], self.support(family)[index]

    def clock(self, family, index):
        if family not in self.gates or not 0 <= index < len(self.gates[family]):
            raise InputError(f'No recorded gate clock for {family} {index}.')
        gate = self.gates[family][index]
        return gate.public() | {'family':family, 'index': index,
                              'frame_id': gate.counter, 'exposure_mid_s': gate.mid_s}

    def cycles(self, family='camera'):
        return tuple(dict.fromkeys(row.cycle for row in self.gates.get(family, ())))

    def frequencies(self, family='camera', cycle=None):
        return tuple(sorted({row.frequency_hz for row in self.gates.get(family, ())
                             if cycle is None or row.cycle == cycle}))

    def selected_gates(self, family, *, cycle=None, frequency=None):
        return tuple((i, gate) for i,gate in enumerate(self.gates.get(family, ()))
                     if (frequency is None or gate.frequency_hz == frequency)
                     and (cycle is None or gate.cycle == cycle))

    def public(self):
        return {'title':self.title, 'kind':self.info['kind'], 'visit':self.info['visit'],
                'field_id':self.info['field_id'], 'shape':list(self.shape), 'sha256':self.input_hash,
                'sensor':self.sensor, 'families':{k:len(v) for k,v in self.gates.items()},
                'cycles':list(self.cycles()), 'frequencies_hz':list(self.frequencies()),
                'origins':self.info.get('origins',''), 'gates':{k:[g.public() for g in v] for k,v in self.gates.items()}}


def _sensor(raw, shape):
    sensor = object_value(raw, 'Optical receiver declaration')
    height, width = shape
    return {
        'ceiling_adu': float_value(sensor.get('ceiling_adu',65535), 'ADC clip level', 1024, 65535),
        'read_noise_adu': float_value(sensor.get('read_noise_adu',2.), 'Read noise in ADU', .01, 500),
        'nominal_temperature_c': float_value(sensor.get('nominal_temperature_c',22.), 'Nominal temperature', -90, 150),
        'focal_x_px': float_value(sensor.get('focal_x_px',max(shape)), 'X focal length in pixels', 1, 4000),
        'focal_y_px': float_value(sensor.get('focal_y_px',max(shape)), 'Y focal length in pixels', 1, 4000),
        'center_x_px': float_value(sensor.get('center_x_px',(width-1)/2), 'Native X principal point', -width, 2*width),
        'center_y_px': float_value(sensor.get('center_y_px',(height-1)/2), 'Native Y principal point', -height, 2*height),
    }


def _family_fields(planes):
    if 'camera' not in planes:
        raise InputError('A range observation needs an original camera stack.')
    if set(planes) - FIELDS:
        raise InputError('An observation contains a data family this workbench does not use.')
    _stack(planes['camera'], 'Camera')
    shape = planes['camera'].shape[1:]
    for family in NATIVE_FAMILIES:
        values = planes.get(family)
        support = planes.get(family+'_support')
        if values is None:
            if support is not None:
                raise InputError('A mask without its original exposures cannot be imported.')
            continue
        _stack(values,family,shape)
        if support is not None:
            if support.shape not in (shape, values.shape) or support.dtype.kind not in 'bui':
                raise InputError('An independent support mask must match its own detector grid.')
            if np.any((support != 0) & (support != 1)):
                raise InputError('Only true/false support codes are allowed.')
    return shape


def _gate_tables(header, fields):
    tables = object_value(header.get('gates'), 'Original gate clock inventory')
    families = {key for key in fields if key in NATIVE_FAMILIES}
    if families != set(tables):
        raise InputError('Every acquired family needs its own original gate clock.')
    clocks = {}
    for family in sorted(families):
        rows = tables[family]
        if not isinstance(rows, list) or len(rows) != len(fields[family]):
            raise InputError(f'The {family} gate log must match the number of original planes.')
        gates = tuple(Gate.read(row,family) for row in rows)
        if any(a.counter>=b.counter or a.start_s>b.start_s for a,b in zip(gates,gates[1:])):
            raise InputError('Gate counters must strictly increase and starts must follow the recorded order.')
        if family=='calibration' and any(gate.board_range_m is None for gate in gates):
            raise InputError('Every optical reference gate needs the actual gauge-board distance.')
        clocks[family] = gates
    return clocks


def validate_capture(header, fields, source):
    source_info = object_value(header,'Observation header')
    if source_info.get('format') != VERSION:
        raise InputError('Choose a RangePhase native observation.')
    shape = _family_fields(fields)
    clocks = _gate_tables(source_info, fields)
    kind = source_info.get('kind')
    if kind not in KINDS:
        raise InputError('State whether the observation is synthetic or from an instrument.')
    info = {'title':string_value(source_info.get('title'),'Observation title'), 'kind':kind,
            'visit':key_value(source_info.get('visit'),'Visit identifier'),
            'field_id':key_value(source_info.get('field_id'),'Physical field identifier'),
            'sensor':_sensor(source_info.get('sensor',{}),shape)}
    if source_info.get('origins'):
        info['origins']=string_value(source_info['origins'],'Origin note',900)
    return Capture(info, fields, clocks, digest(source))


def build_capture(header, fields, original_file_packet=None):
    files = {f'observations/{key}.npy':npy_bytes(value) for key,value in fields.items()}
    if original_file_packet is not None:
        files['original/camera-files.zip'] = original_file_packet
    inventory = {key:{'bytes':len(value), 'sha256':digest(value)} for key,value in files.items()}
    return zip_bytes(files | {'observation.json':compact_json(header | {'format':VERSION,'members':inventory})})


def _read_fields(archive, header):
    inventory = object_value(header.get('members'), 'Observations inventory')
    actual = archive.namelist()
    if len(actual)!=len(set(actual)) or set(actual) != set(inventory) | {'observation.json'}:
        raise InputError('The observation archive has an inconsistent or duplicate file listing.')
    loaded = {}
    retained = None
    for path, metadata in inventory.items():
        if path=='original/camera-files.zip':
            info = object_value(metadata,'Retained original encoding')
            retained = archive.read(path)
            if len(retained)!=info.get('bytes') or digest(retained)!=info.get('sha256'):
                raise InputError('The retained original camera package digest disagrees with its bytes.')
            continue
        match = re.fullmatch(r'observations/([a-z_]+)\.npy',path)
        if not match or match[1] not in FIELDS:
            raise InputError('Only documented original camera and reference planes are accepted.')
        info = object_value(metadata,'Observation member entry')
        data = archive.read(path)
        if info.get('bytes') != len(data) or info.get('sha256') != digest(data):
            raise InputError('An original observation does not match its recorded bytes.')
        loaded[match[1]] = read_numerical(data,match[1])
    return loaded,retained


def _match_photographs(capture,retained):
    from .intake import read_originals

    header,decoded,_ = read_originals(retained)
    expected = validate_capture(header|{'format':VERSION},decoded,retained)
    if expected.info!=capture.info or expected.gates!=capture.gates or expected.fields.keys()!=capture.fields.keys():
        raise InputError('The retained original photograph packet has different physical gate declarations.')
    if any(not np.array_equal(values,capture.fields[name]) for name,values in expected.fields.items()):
        raise InputError('The preserved original photograph decoder codes disagree with the native gate arrays.')


def parse_capture(payload):
    if not 1 <= len(payload) <= MAX_ZIP:
        raise InputError('The native observation exceeds its stored-byte limit.')
    try:
        with ZipFile(BytesIO(payload)) as archive:
            info = archive.infolist()
            if len(info) > 2 + len(FIELDS) or sum(one.file_size for one in info) > MAX_EXPANDED:
                raise InputError('The expanded observation exceeds its file count or byte limit.')
            if archive.getinfo('observation.json').file_size > 420_000:
                raise InputError('The original gate log exceeds its metadata limit.')
            header = object_value(read_json(archive.read('observation.json')),'Observation header')
            fields,retained = _read_fields(archive,header)
        parsed = validate_capture(header,fields,payload)
        if retained is not None:
            _match_photographs(parsed,retained)
        return parsed
    except InputError:
        raise
    except (OSError, KeyError, TypeError, ValueError, BadZipFile, RuntimeError) as exc:
        raise InputError('Choose a valid native RangePhase archive.') from exc




def original_file_packet(native_bytes):
    with ZipFile(BytesIO(native_bytes)) as archive:
        if 'original/camera-files.zip' in archive.namelist():
            return archive.read('original/camera-files.zip')
    return None
