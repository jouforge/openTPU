"""The typed ACT record is shared by the host, QACT ST, LDA and the MXU."""
import numpy as np
import pytest

from opentpu import actformat as A, isa as I, quant as Q, rtlsim
from opentpu.isasim import Config, Machine


def test_typed_spill(have_verilator):
    cfg = Config(D=32, LANES=8, MCOLS=4, ACT_ROWS=8, SEQ_WC=True, QONCE=True, ACTFMT=True)
    kb, rows, stride = 3, 3, 256
    x = np.random.default_rng(80).normal(size=(rows, kb * cfg.D)).astype(np.float32)
    x[0, :8] = [0, -0., 2**-24, 2**-14, 1.00390625, -2.5, 448, 65504]
    dram = np.full(cfg.DRAM_BYTES, 0xa5, np.uint8)
    dram[:x.nbytes] = x.ravel().view(np.uint8)
    prog = [I.ld(0, 0, x.size)]
    for f in A.CODES.values():
        base = 8192 + f * 2048
        prog.extend([I.qact(0, rows, 0, kb, kb * cfg.D, afmt=f, store=(base, stride)),
                     I.lda(base, rows, kb, kb, stride, afmt=f)])
    # A normal negative dot times the smallest positive row scale flushes to -0.
    w, sc, base = 24576, 24704, 4096
    dram[w:w+cfg.D] = 0
    dram[w] = 0xff
    dram[sc:sc+4] = np.array([2.0**-126], dtype="<f4").view(np.uint8)
    dram[base:base+4*cfg.D] = np.full(cfg.D, 0.125, dtype="<f4").view(np.uint8)
    prog.extend([I.ld(base, 512, cfg.D), I.qact(512, 1, 0, 1, cfg.D, afmt="fp16"),
                 I.mm(w, sc, 1024, 1, 1, cfg.D, 1, 1, 0, 4, afmt="fp16", rsc=True)])
    prog.append(I.halt())
    ref = Machine(cfg, [prog], [dram.copy()]).run().slices[0]
    actual, t, _ = rtlsim.run(cfg, [prog], [dram.copy()],
                              uarch={"WIN": 16, "SEQ_WC": 1, "QUANT_SWW": 4, "QUANT_PW": 2})
    np.testing.assert_array_equal(actual[0], ref.dram)
    assert t[0][1024] == ref.tmem[1024] == 0x80000000


@pytest.mark.parametrize("v80", [False, True], ids=["rows", "v80-wg8"])
def test_mixed_mxu(have_verilator, v80):
    from opentpu import target as T
    from opentpu.host.checks import mixed_program

    cfg = Config(D=32, MCOLS=4, ACT_ROWS=8, LANES=8, ACTFMT=True, QONCE=True, SEQ_WC=True)
    ua = {"SEQ_WC": 1, "WIN": 16, "QUANT_SWW": 4, "QUANT_PW": 2}
    if v80:
        cfg = T.config("v80", DRAM_BYTES=1 << 22)
        ua = T.sim_uarch("v80")
    prog, dram, expect, approximate = mixed_program(cfg)
    m = Machine(cfg, [prog], [dram.copy()]).run().slices[0]
    image, actual, _ = rtlsim.run(cfg, [prog], [dram.copy()], uarch=ua, axi=v80, stall=25)
    np.testing.assert_array_equal(image[0][:len(dram)], m.dram[:len(dram)])
    for pair, base in expect.items():
        idx = base + np.arange(approximate.size)
        ref = m.tmem[idx]
        err = np.linalg.norm(ref.view(np.float32) - approximate.ravel()) / np.linalg.norm(approximate)
        assert err < 0.35, (pair, err)
        np.testing.assert_array_equal(actual[0][idx], ref, err_msg=str(pair))


def test_typed_kernel():
    from opentpu import language as ol, target as T
    from opentpu.runtime import Input, Output, Weight, compile_kernel, run

    @ol.jit
    def kernel(x, w, out):
        a = ol.load(x)
        st = ol.stationary(a.rows, a.cols, afmt="bf16")
        ol.quantize_into(st, a, 0)
        ol.store(out, ol.dot(st, w))

    rng = np.random.default_rng(72)
    x, w = (rng.normal(size=(3, 128)).astype(np.float32) for _ in range(2))
    cfg = T.config("v80", DRAM_BYTES=1 << 20)
    for fmt in ("fp16", "bf16", "e4m3", "e5m2"):
        comp, images = compile_kernel(kernel, cfg, x=Input(x), w=Weight(w, fmt=fmt), out=Output((3, 3)))
        assert any(ins.op == I.MMF for ins in comp.programs[0])
        got = run(comp, images).outputs["out"]
        assert np.linalg.norm(got - x @ w.T) < 0.12 * np.linalg.norm(x @ w.T)


def test_float_epilogue(have_verilator):
    from opentpu import target as T

    cfg = T.config("v80", DRAM_BYTES=1 << 22)
    n, m, D, wg = 11, 3, cfg.D, cfg.WG
    rng = np.random.default_rng(23)
    x, w = rng.normal(size=(m, D)).astype(np.float32), rng.normal(size=(n, D)).astype(np.float32)
    q, _ = Q.quantize_grouped(w, "bf16", wg, D, at=8192)
    dram = np.zeros(cfg.DRAM_BYTES, np.uint8)
    dram[:x.nbytes] = x.ravel().view(np.uint8)
    dram[8192:8192+q.nbytes] = q.ravel()
    dram[4096:4096+4*m] = np.array([0.5, 3, -2], np.float32).view(np.uint8)
    rs, dst = n + 2, 4096
    prog = [I.ld(0, 0, x.size), I.ld(4096, 2048, m), I.qact(0, m, 0, 1, D, afmt="fp16")]
    for acc, alpha in ((False, None), (True, None), (True, 2048)):
        prog.append(I.mm(8192, 0, dst, n, 1, q.shape[1], rs, m, 0, 0, unit=True, acc=acc,
                         ascale=alpha, wf=I.WBF, grp=wg, afmt="fp16", rmax=True))
    # Switch arrays on one accumulator, with both stationary operands live.
    iw = 32768
    qi, si = Q.quantize_grouped(w, "int8", wg, D, at=iw)
    sc = iw + qi.nbytes
    dram[iw:sc] = qi.ravel()
    dram[sc:sc+si.nbytes] = si.ravel()
    prog.append(I.qact(0, m, 1, 1, D))
    im = I.mm(iw, sc, dst, n, 1, qi.shape[1], rs, m, 1, si.shape[1], grp=wg, acc=True)
    fm = I.mm(8192, 0, dst, n, 1, q.shape[1], rs, m, 0, 0, unit=True, wf=I.WBF,
              grp=wg, afmt="fp16", acc=True, rmax=True)
    prog.extend([im, im, fm, im, fm, I.halt()])
    ref = Machine(cfg, [prog], [dram.copy()]).run().slices[0]
    _, t, _ = rtlsim.run(cfg, [prog], [dram.copy()], uarch=T.sim_uarch("v80"), axi=True, stall=25)
    np.testing.assert_array_equal(t[0][dst:dst+m*rs+m], ref.tmem[dst:dst+m*rs+m])


@pytest.mark.parametrize("fmt", A.CODES)
def test_host_act_record(fmt):
    D, kb = 32, 2
    codes = np.arange(2 * kb * D, dtype=np.uint16).reshape(2, -1)
    if A.width(fmt) == 2:
        codes |= (0x80 + codes % 13) << 8
    scales = np.array([1.0, 0.5], np.float32)
    offsets = np.arange(2 * kb * 4, dtype=np.uint8).reshape(2, kb, 4)
    rows = A.pack_rows(codes, scales, D, fmt, offsets)
    end = D * kb
    assert rows.shape == (2, I.qrow_bytes(kb, D, fmt))
    np.testing.assert_array_equal(rows[:, :end], codes.astype(np.uint8))
    if A.width(fmt) == 2:
        np.testing.assert_array_equal(rows[:, end:2*end], codes >> 8)
    for r in range(2):
        for k in range(kb):
            at = A.width(fmt)*end + 8*k
            assert rows[r, at:at+4].tobytes() == scales[r:r+1].astype("<f4").tobytes()
            tag = offsets[r, k].tobytes() if fmt == "int8" else bytes([A.code(fmt), 0, 0x54, 0x4f])
            assert rows[r, at+4:at+8].tobytes() == tag
    v, s, _ = A.unpack_rows(rows, D, fmt)
    np.testing.assert_array_equal(v.view(np.uint8) if fmt == "int8" else v, codes)
    np.testing.assert_array_equal(s, np.broadcast_to(scales[:, None], (2, kb)))


@pytest.mark.parametrize("fmt", Q.FP_FORMATS)
def test_host_float_weights(fmt):
    x = np.random.default_rng(58).normal(size=(3, 384)).astype(np.float32)
    rows, scales = Q.quantize_mxu(x, fmt)
    sw, dw, mult = Q.unpack_scales(scales, fmt, 3)
    np.testing.assert_array_equal(Q.pack_scales(fmt, sw), scales)
    assert np.all(dw == 0) and np.all(mult == 1)
    expected = Q.dequantize_mxu(rows, scales, fmt, 384)
    got = Q.quantize(x, "mx-" + fmt)
    np.testing.assert_array_equal(got.deq, expected)


def test_mmf_window(have_verilator):
    """Cross a 16-tile window and all six-sum rotations, including a shared K tail."""
    from opentpu import target as T

    cfg = T.config("v80", DRAM_BYTES=1 << 22)
    d, wg, kb = cfg.D, cfg.WG, 4
    n, m = 16 * cfg.MCOLS + 3, 2
    rng = np.random.default_rng(128)
    x = rng.normal(size=(m, kb * d)).astype(np.float32)
    w = rng.normal(size=(n, kb * d)).astype(np.float32)
    w[:, -(d // 2):] = 0
    dram = np.zeros(cfg.DRAM_BYTES, np.uint8)
    dram[:x.nbytes] = x.ravel().view(np.uint8)
    prog = [I.ld(0, 0, x.size), I.qact(0, m, 0, kb, kb * d, afmt="fp16")]
    dst, stride = 4096, n + 3
    for fmt, base in (("fp16", 1 << 16), ("fp4", 1 << 19)):
        tail = fmt == "fp4"
        data, scales = Q.quantize_grouped(w, fmt, wg, d)
        if tail:
            data = Q.kt_rows(data, wg, d)
            scales = Q.kt_scales(scales, fmt, kb, wg)
        scale = base + data.nbytes
        dram[base:scale] = Q.hash_rows(data, base, wg, d).ravel()
        dram[scale:scale+scales.nbytes] = scales.ravel()
        prog.append(I.mm(base, scale, dst, n, kb, data.shape[1], stride, m, 0, scales.shape[1],
                         wf=I.WFORMATS[fmt], grp=Q.grp_r(fmt, wg), afmt="fp16", kt=tail,
                         acc=tail, rmax=True))
        # Preserve both the FP16 output and the accumulation with the FP4 tail.
        prog.append(I.st(36864 if tail else 32768, dst, (m + 1) * stride))
    prog.append(I.halt())
    ref = Machine(cfg, [prog], [dram.copy()]).run().slices[0]
    actual, _, _ = rtlsim.run(cfg, [prog], [dram.copy()], uarch=T.sim_uarch("v80"), axi=True, stall=25)
    np.testing.assert_array_equal(actual[0], ref.dram)


def test_mmf_full_rate(have_verilator):
    """A 256-vector burst fills the 128 x 8 array and reuses two weight chunks per tile."""
    from opentpu import target as T

    cfg = T.config("v80", DRAM_BYTES=1 << 22)
    m, n, d = cfg.act_rows, 16 * cfg.MCOLS, cfg.D
    rng = np.random.default_rng(1024)
    x, w = (rng.normal(size=(rows, d)).astype(np.float32) for rows in (m, n))
    base, dst = 1 << 16, 4096
    data, _ = Q.quantize_grouped(w, "fp16", cfg.WG, d, at=base)
    dram = np.zeros(base + data.size, np.uint8)
    dram[:x.nbytes] = x.ravel().view(np.uint8)
    dram[base:] = data.ravel()
    prog = [I.ld(0, 0, x.size), I.qact(0, m, 0, 1, d, afmt="fp16"),
            I.mm(base, 0, dst, n, 1, data.shape[1], n, m, 0, 0, wf=I.WHALF, unit=True,
                 grp=cfg.WG, afmt="fp16"), I.halt()]
    ref = Machine(cfg, [prog], [dram.copy()]).run().slices[0]
    _, t, stats = rtlsim.run(cfg, [prog], [dram.copy()], uarch=T.sim_uarch("v80"), axi=True,
                             stall=25, trace=True, plusargs=["+mxf_profile"])
    np.testing.assert_array_equal(t[0][dst:dst+m*n], ref.tmem[dst:dst+m*n])
    vectors = m*n // cfg.MCOLS
    last_stage = (d-1) // 6 * 6
    assert f"MMF issued={vectors} full={vectors-last_stage} chunks={2*n//cfg.WG}" in stats["trace"]
