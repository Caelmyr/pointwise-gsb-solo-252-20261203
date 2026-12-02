"""Assemble phase-gate photographs without losing their original encoded files."""

from dataclasses import dataclass
from io import BytesIO
from math import prod
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError

from .native import (MAX_DIMENSION, MAX_EXPANDED, MAX_FRAMES, MAX_ZIP, NATIVE_FAMILIES, Gate,
                     InputError, build_capture, compact_json, digest, key_value, object_value, parse_capture,
                     read_json, string_value, zip_bytes)


FORMAT = 'rangephase-camera-files/1'
MAX_IMAGE_BYTES = 2*1024**2
MAX_FILES = 810


def safe_path(raw, file_formats):
    value = string_value(raw,'Original photograph path',120)
    path = PurePosixPath(value)
    if (path.is_absolute() or str(path)!=value or '..' in path.parts or len(path.parts)!=2
            or path.parts[0] not in ('counts','masks') or path.suffix.lower() not in file_formats):
        raise InputError('Original photo paths must identify a file inside counts/ or masks/.')
    return value


def _image_info(image, label):
    if image.format not in ('PNG','TIFF') or getattr(image,'n_frames',1)!=1:
        raise InputError(f'{label} must be one lossless PNG or TIFF plane.')
    width,height = image.size
    if min(width,height)<16 or max(width,height)>MAX_DIMENSION:
        raise InputError(f'{label} exceeds the documented native detector extent.')
    tags = image.getexif()
    if tags.get(274,1)!=1:
        raise InputError(f'{label} needs the actual detector orientation with no display rotation tag.')


def _original_array(raw, label):
    try:
        with Image.open(BytesIO(raw)) as image:
            _image_info(image,label)
            if image.mode not in ('I;16','I;16B','I;16L','I'):
                raise InputError(f'{label} must preserve 16-bit detector codes.')
            if image.mode=='I' and image.format=='TIFF' and image.tag_v2.get(258) not in [16,(16,)]:
                raise InputError(f'{label} must use the unsigned 16-bit detector representation.')
            pixels = np.asarray(image)
            if pixels.ndim!=2 or np.any(pixels<0) or np.any(pixels>65535):
                raise InputError(f'{label} contains a detector code outside uint16.')
            return np.array(pixels,dtype=np.uint16)
    except InputError:
        raise
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError) as exc:
        raise InputError(f'{label} is not a readable original detector image.') from exc


def _support_array(raw, label, shape):
    try:
        with Image.open(BytesIO(raw)) as image:
            _image_info(image,label)
            if image.mode not in ('1','L','I;16','I;16B','I;16L','I'):
                raise InputError(f'{label} is not an independent scalar support image.')
            values = np.asarray(image)
            if values.shape!=shape:
                raise InputError(f'{label} does not match its own detector exposure.')
            encodings = set(int(code) for code in np.unique(values))
            if not encodings.issubset({0,1,255,65535}) or len(encodings)>2:
                raise InputError(f'{label} must use zero and one uniform supported-pixel code.')
            return np.uint8(values>0)
    except InputError:
        raise
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError) as exc:
        raise InputError(f'{label} is not a readable original support image.') from exc


@dataclass(frozen=True)
class Entry:
    family: str
    photo_path: str
    support_path: str | None
    gate: Gate

    @classmethod
    def read(cls, raw):
        row = object_value(raw,'Original photograph row')
        family = key_value(row.get('family'),'Native recorder family')
        if family not in NATIVE_FAMILIES:
            raise InputError('A photograph has an unsupported recorder family.')
        extensions = {'.png','.tif','.tiff'}
        photo = safe_path(row.get('original'),extensions)
        if not photo.startswith('counts/'):
            raise InputError('Original detector counts must be inside counts/.')
        support = row.get('support')
        if support is not None:
            support = safe_path(support,extensions)
            if not support.startswith('masks/'):
                raise InputError('The independent mask must be inside masks/.')
        gate = Gate.read(row.get('gate'),family)
        return cls(family,photo,support,gate)


def _read_entry(archive, entry):
    photo = archive.read(entry.photo_path)
    original = _original_array(photo,entry.photo_path)
    support = archive.read(entry.support_path) if entry.support_path is not None else None
    mask = _support_array(support,entry.support_path,original.shape) if support is not None else np.ones(original.shape,dtype=np.uint8)
    receipt = {'family':entry.family,'original':entry.photo_path,'original_sha256':digest(photo),'original_bytes':len(photo),
               'support':entry.support_path,'support_sha256':digest(support) if support is not None else None,
               'supported_pixels':int(mask.sum()),'qualified_grid':list(original.shape),'gate':entry.gate.public()}
    return original,mask,receipt


def _safe_archive(archive):
    found = archive.infolist()
    if len(found)>MAX_FILES or sum(file.file_size for file in found)>MAX_EXPANDED:
        raise InputError('The expanded acquisition package exceeds the native camera-file limit.')
    if len({file.filename for file in found})!=len(found):
        raise InputError('The phase-gate package repeats an original file path.')
    if any(file.file_size>MAX_IMAGE_BYTES for file in found):
        raise InputError('A gate photograph or manifest exceeds the per-group source limit.')
    require = archive.getinfo('gates.json')
    if require.file_size>420_000:
        raise InputError('The original gate register exceeds the documented limit.')
    return set(archive.namelist())


def _read_header(archive):
    value = object_value(read_json(archive.read('gates.json')),'Native photo packet metadata')
    if value.get('format') != FORMAT:
        raise InputError('The photographed gate bundle has a different layout version.')
    observation = object_value(value.get('observation'), 'Original observation declarations')
    rows = value.get('entries')
    if not isinstance(rows,list) or not 1<=len(rows)<=MAX_FILES//2:
        raise InputError('Declare the native gate clock and bytes for each original camera file.')
    entries = tuple(Entry.read(row) for row in rows)
    names = [row.photo_path for row in entries]
    if len(set(names)) != len(entries):
        raise InputError('The same detector exposure cannot stand in for two independent original gates.')
    masks = {one.support_path for one in entries if one.support_path is not None}
    return observation,entries,{'gates.json',*names,*masks}


@dataclass(frozen=True)
class Assembled:
    native_bytes: bytes
    original_bytes: int
    source_hash: str
    capture: object
    source_rows: tuple

    def public(self):
        return {'format':FORMAT,'received_original_archive_sha256':self.source_hash,
                'received_original_archive_bytes':self.original_bytes,'native_archive_sha256':self.capture.input_hash,
                'native_observation_title':self.capture.title,'decoded_originals':list(self.source_rows),
                'native_detector_shape':list(self.capture.shape)}


def _read_originals(archive):
    actual_paths = _safe_archive(archive)
    observation,entries,expected_paths = _read_header(archive)
    if actual_paths!=expected_paths:
        raise InputError('The uploaded packet is missing a declared native original or contains an unbound file.')
    groups = {}
    for row in entries:
        groups.setdefault(row.family,[]).append(row)
    if 'camera' not in groups:
        raise InputError('The input packet has no native optical camera gates.')
    if any(len(rows)>MAX_FRAMES for rows in groups.values()):
        raise InputError('The packet exceeds the original frame limit for one recorder family.')
    grid = None
    total = 0
    all_fields = {}
    records = []
    clock = {}
    for family,rows in groups.items():
        counts = []
        masks = []
        clock[family] = []
        for entry in rows:
            values,valid,description = _read_entry(archive,entry)
            grid = values.shape if grid is None else grid
            if values.shape!=grid:
                raise InputError('All original gates must have physically consistent detector coordinates.')
            total += prod(grid)
            if total*3 > MAX_EXPANDED:
                raise InputError('Decoded gate and mask arrays exceed the bounded expansion limit.')
            counts.append(values)
            masks.append(valid)
            clock[family].append(entry.gate.public())
            records.append(description)
        all_fields[family] = np.stack(counts)
        all_fields[family+'_support'] = np.stack(masks)
    header = {k:observation[k] for k in ('title','kind','visit','field_id','sensor','origins') if k in observation}
    return header | {'gates':clock},all_fields,tuple(records)


def read_originals(source):
    if not 1<=len(source)<=MAX_ZIP:
        raise InputError('The input camera-file packet exceeds the stored byte limit.')
    try:
        with ZipFile(BytesIO(source)) as archive:
            return _read_originals(archive)
    except InputError:
        raise
    except (BadZipFile,KeyError,ValueError,RuntimeError,OSError) as exc:
        raise InputError('Supply a lossless phase-gate photo bundle with its original manifest and masks.') from exc


def assemble(source):
    header, fields, originals = read_originals(source)
    native = build_capture(header,fields,original_file_packet=source)
    capture = parse_capture(native)
    return Assembled(native,len(source),digest(source),capture,originals)


def _count_png(array):
    target = BytesIO()
    Image.fromarray(array).save(target,format='PNG',compress_level=5)
    return target.getvalue()


def generated_camera_packet(capture):
    inventory = []
    files = {}
    for family,gates in capture.gates.items():
        for index,gate in enumerate(gates):
            raw,support = capture.frame(index,family)
            base = f'{family}-{gate.counter}-{index}'
            count_file = f'counts/{base}.png'
            support_file = f'masks/{base}.png'
            files[count_file] = _count_png(raw)
            files[support_file] = _count_png(np.uint8(support)*255)
            inventory.append({'family':family,'original':count_file,'support':support_file,'gate':gate.public()})
    manifest = {'format':FORMAT,'observation':capture.info,'entries':inventory,
                'encoding_note':'Each lossless 16-bit PNG here is a derived container for the original decoder codes.'}
    return zip_bytes(files | {'gates.json':compact_json(manifest)})
