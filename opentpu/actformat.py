"""Stationary floating-point elements and their DRAM representation (docs/isa.md)."""
from __future__ import annotations

import numpy as np

from . import fp32 as F

INT8, FP16, BF16, E4M3, E5M2 = range(5)
CODES = {"int8": INT8, "fp16": FP16, "bf16": BF16, "e4m3": E4M3, "e5m2": E5M2}
MARK = 0x4F540000


def code(fmt):
    if isinstance(fmt, str):
        fmt = CODES.get(fmt.lower(), -1)
    if fmt not in CODES.values():
        raise ValueError(f"unknown activation format {fmt!r}")
    return int(fmt)


def width(fmt):
    return 2 if code(fmt) in (FP16, BF16) else 1


def _fp8_table(fmt):
    """Positive finite values in encoding order, including the subnormal range."""
    mant, bias, last = (3, 7, 126) if fmt == E4M3 else (2, 15, 123)
    c = np.arange(last + 1)
    e, m = c >> mant, c % (1 << mant)
    return np.ldexp(np.where(e, 1 << mant, 0) + m,
                    np.maximum(e, 1) - bias - mant).astype(np.float32)


_TABLE = {f: _fp8_table(f) for f in (E4M3, E5M2)}


def encode(x, fmt):
    """RNE with canonical quiet NaN. OFP8 uses saturating conversion."""
    fmt = code(fmt)
    x = F.ftz(x)
    u = x.view(np.uint32)
    if fmt == BF16:
        return np.where(np.isnan(x), 0x7fc0,
                        (u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    if fmt == FP16:
        with np.errstate(over="ignore", invalid="ignore"):
            return np.where(np.isnan(x), 0x7e00, x.astype(np.float16).view(np.uint16)).astype(np.uint16)
    if fmt == INT8:
        raise ValueError("INT8 uses the MX activation quantizer")
    tab = _TABLE[fmt]
    mag = np.minimum(np.abs(x).astype(np.float64), tab[-1])
    hi = np.minimum(np.searchsorted(tab, mag), len(tab) - 1)
    lo = np.maximum(0, hi - 1)
    mid = (tab[hi].astype(np.float64) + tab[lo]) * 0.5
    c = np.where((mag > mid) | ((mag == mid) & ((hi & 1) == 0)), hi, lo)
    return np.where(np.isnan(x), 0x7f if fmt == E4M3 else 0x7e,
                    c | ((u >> 24) & 128)).astype(np.uint8)


def decode(raw, fmt):
    fmt = code(fmt)
    if fmt == BF16:
        return (np.asarray(raw, np.uint32) << 16).view(np.float32)
    if fmt == FP16:
        return np.asarray(raw, np.uint16).view(np.float16).astype(np.float32)
    if fmt == INT8:
        return np.asarray(raw, np.uint8).view(np.int8).astype(np.float32)
    c = np.asarray(raw, np.uint8)
    tab = _TABLE[fmt]
    mag = c & 127
    value = tab[np.minimum(mag, len(tab) - 1)]
    value = np.where(mag < len(tab), value, np.float32(np.nan))
    if fmt == E5M2:
        value = np.where(mag == 124, np.float32(np.inf), value)
    return np.where(c & 128, -value, value)


def quantize_rows(x, fmt):
    """FP8 uses one normal power-of-two scale per row; FP16 and BF16 use unity."""
    fmt = code(fmt)
    x = F.ftz(x)
    scale = np.ones(x.shape[0], np.float32)
    if fmt in _TABLE:
        bits = np.max(F.bits(F.fabs(x)), axis=1)
        exp = ((bits >> 23) & 255).astype(np.int32)
        shift = exp - 127 - (8 if fmt == E4M3 else 15) + ((bits & 0x7fffff) > 0x600000)
        shift = np.where((exp == 0) | (exp == 255), 0, np.clip(shift, -126, 126))
        scale = np.ldexp(scale, shift)
        x = F.mul(x, np.ldexp(np.ones_like(scale), -shift)[:, None])
    return encode(x, fmt), scale


def pack_rows(codes, scales, D, fmt, offsets=None):
    """Pack ACT rows for LDA. codes is [rows, KB*D], scales [rows] or [rows, KB].
    INT8 also takes the four MX offset bytes per block. Returns uint8 [rows, payload_bytes]."""
    fmt = code(fmt)
    vals = np.asarray(codes)
    if vals.ndim != 2 or D <= 0 or vals.shape[1] % D:
        raise ValueError("ACT rows must contain whole D-element blocks")
    rows, k = vals.shape
    kb = k // D
    sc = np.asarray(scales, dtype="<f4")
    if sc.shape == (rows,):
        sc = np.broadcast_to(sc[:, None], (rows, kb))
    if sc.shape != (rows, kb):
        raise ValueError("ACT needs a scale per row or block")
    records = np.empty((rows, kb, 8), np.uint8)
    records[:, :, :4] = np.ascontiguousarray(sc).view(np.uint8).reshape(rows, kb, 4)
    if fmt == INT8:
        if np.shape(offsets) != (rows, kb, 4):
            raise ValueError("INT8 ACT needs four offset bytes per block")
        records[:, :, 4:] = offsets
    else:
        records[:, :, 4:].view("<u4")[..., 0] = MARK | fmt
    planes = [vals.astype(np.uint8)]
    if width(fmt) == 2:
        planes.append((vals.astype(np.uint16) >> 8).astype(np.uint8))
    return np.concatenate([*planes, records.reshape(rows, 8 * kb)], axis=1)


def unpack_rows(payload, D, fmt):
    """Unpack QACT ST rows without alignment padding into codes, block scales and metadata bytes."""
    fmt = code(fmt)
    data = np.asarray(payload, dtype=np.uint8)
    size = width(fmt)
    if data.ndim != 2 or D <= 0 or data.shape[1] % (D * size + 8):
        raise ValueError("ACT payload must contain whole blocks and their records")
    rows, n = data.shape
    kb = n // (D * size + 8)
    k = kb * D
    rec = np.ascontiguousarray(data[:, k * size:]).reshape(rows, kb, 8)
    meta = rec[:, :, 4:]
    if fmt and np.any(meta.view("<u4")[..., 0] != (MARK | fmt)):
        raise ValueError("stored ACT format differs from instruction")
    scales = np.ascontiguousarray(rec[:, :, :4]).view("<f4").reshape(rows, kb)
    vals = data[:, :k]
    if size == 2:
        vals = vals.astype(np.uint16) | (data[:, k:2*k].astype(np.uint16) << 8)
    elif fmt == INT8:
        vals = vals.view(np.int8)
    return vals, scales, meta
