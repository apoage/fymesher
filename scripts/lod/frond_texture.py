"""Embedded RGB(A) PNG and coverage-preserving mask levels, without Pillow."""
import struct
import zlib

import numpy as np

SIGNATURE = b'\x89PNG\r\n\x1a\n'


def decode_png(data):
    if not data.startswith(SIGNATURE):
        raise ValueError('expected embedded PNG')
    w, h, depth, kind, compression, filtering, interlace = struct.unpack_from('>2I5B', data, 16)
    if (depth != 8 or kind not in (2, 6) or compression or filtering or interlace
            or not 0 < w*h <= 4096**2):
        raise ValueError('need non-interlaced RGB(A)8 PNG up to 16 megapixels')
    channels = 3 if kind == 2 else 4
    stream = bytearray()
    offset = 8
    while offset < len(data):
        size, tag = struct.unpack_from('>I4s', data, offset)
        end = offset + 8 + size
        if zlib.crc32(data[offset+4:end]) != struct.unpack_from('>I', data, end)[0]:
            raise ValueError('PNG checksum mismatch')
        if tag == b'IDAT':
            stream.extend(data[offset+8:end])
        offset = end + 4
    stride = w*channels + 1
    dec = zlib.decompressobj()
    raw = dec.decompress(stream, h*stride + 1)
    if not dec.eof or len(raw) != h*stride:
        raise ValueError('bad PNG stream')
    rows = np.frombuffer(raw, np.uint8).reshape(h, stride)
    pixels = rows[:, 1:].copy()
    prev = np.zeros(stride-1, np.uint8)
    for flag, row in zip(rows[:, 0], pixels):
        if flag == 1:
            np.cumsum(row.reshape(w, channels), axis=0, out=row.reshape(w, channels))
        elif flag == 2:
            row += prev
        elif flag in (3, 4):
            for i, value in enumerate(row):
                a = int(row[i-channels]) if i >= channels else 0
                b = int(prev[i])
                c = int(prev[i-channels]) if i >= channels else 0
                if flag == 3:
                    prediction = (a+b)//2
                else:
                    da, db, dc = abs(b-c), abs(a-c), abs(a+b-2*c)
                    prediction = a if da <= min(db, dc) else b if db <= dc else c
                row[i] = (int(value) + prediction) % 256
        elif flag:
            raise ValueError('unknown PNG filter')
        prev = row
    return pixels.reshape(h, w, channels)


def png(image):
    def chunk(tag, body):
        return struct.pack('>I', len(body)) + tag + body + struct.pack('>I', zlib.crc32(tag+body))

    h, w, _ = image.shape
    header = struct.pack('>2I5B', w, h, 8, 6, 0, 0, 0)
    rows = b''.join(b'\0' + row.tobytes() for row in image)
    return SIGNATURE + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')


def levels(atlas):
    """Box-filter uncorrected pixels. Split cutoff ties deterministically to nearest texel."""
    coverage = np.mean(atlas[..., 3] >= 128)
    while max(atlas.shape[:2]) > 1:
        h, w = atlas.shape[:2]
        for axis, n in enumerate((h, w)):
            if n > 1:
                # Area bins also include the last row/column for odd extents.
                starts = np.arange(n//2)*n//(n//2)
                sums = np.add.reduceat(atlas, starts, axis=axis, dtype=np.float32)
                widths = np.diff(np.r_[starts, n]).astype(np.float32)
                atlas = sums / widths.reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        result = atlas.round().astype(np.uint8)
        alpha = atlas[..., 3].ravel()
        count = round(coverage * alpha.size)
        order = np.argsort(-alpha, kind='stable')
        adjusted = np.minimum(result[..., 3].ravel(), 127)
        adjusted[order[:count]] = np.maximum(128, result[..., 3].ravel()[order[:count]])
        result[..., 3] = adjusted.reshape(result.shape[:2])
        yield result
