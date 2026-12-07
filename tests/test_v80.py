"""V80's synthesized board wrapper on eight AXI HBM models, driven by the board host."""
from pathlib import Path

import numpy as np
import pytest

from boards.v80.scripts.prepare import prepare
from opentpu import rtlsim
from opentpu import target as T
from opentpu.host.board import BoardBackend, SimTransport


class V80Simulation(SimTransport):
    def __init__(self, directory, channel_bytes):
        super().__init__(ch_bytes=channel_bytes, target="v80")
        self.directory = directory

    def sim_build(self):
        prepare(self.directory)
        # Board RTL with the behavioural technology cells and the NoC memory model.
        root = Path(__file__).resolve().parents[1]
        srcs = [self.directory / "otpu_v80_config.vh", *(root / "rtl" / f for f in T.sources("v80", family="generic")),
                rtlsim.TB / "otpu_hbm_model.sv", rtlsim.TB / "tb_v80.sv"]
        return "tb_v80", srcs, {"WORDS": len(self.ch[0]) * self.nch // 4}


@pytest.mark.parametrize(("model", "fmt"), [("qwen3", "int8"), ("qwen3", "fp16"), ("qwen35", "fp4")])
def test_v80_board_model(have_verilator, model, fmt):
    from test_bcuwg_board import _tiny
    from opentpu.host.boardmacro import build_id
    from opentpu.llm.qwen3 import Engine

    weights, spec = _tiny(model)
    cfg = T.config("v80", DRAM_BYTES=32 << 20)
    transport = V80Simulation(rtlsim.BUILD / "v80_config", cfg.DRAM_BYTES // 8)
    ref = Engine(spec, weights, cap=256, cfg=cfg, wformat=fmt)
    board = Engine(spec, weights, cap=256, cfg=cfg, wformat=fmt,
                   backend=lambda c, m: BoardBackend(c, m, transport=transport))
    info = board.backend.info
    assert info["cfg"]["platform"] == T.load("v80").platform_id
    assert info["cfg"]["DRAM_BYTES"] == 32 << 30
    assert info["cfg"]["channels"] == 8 and info["cfg"]["beat_bytes"] == 128
    assert info["core_khz"] == round(1000 * T.load("v80").platform["core_mhz"])
    assert info["build_id"] == build_id()
    for token in (11, 222, 333):
        expected = ref.step(token).view(np.uint32)
        actual = board.step(token).view(np.uint32)
        np.testing.assert_array_equal(actual, expected)
        assert board.stats[-1]["instructions"] == ref.stats[-1]["instructions"]


def test_qdma_bar_and_channel_addresses(tmp_path, monkeypatch):
    """BAR2 and queue zero belong to one PF. Only the register window is mapped."""
    import os
    from opentpu.host import board as host

    dev = "qdma:0000:41:00.1"
    assert host.pci_device_path(dev).name == "0000:41:00.1"
    with pytest.raises(ValueError):
        host.pci_device_path("qdma:../resource0")
    pci = tmp_path / "0000:41:00.1"
    pci.mkdir()
    monkeypatch.setattr(host, "pci_device_path", lambda _: pci)
    monkeypatch.setenv("OTPU_RUN_DIR", str(tmp_path / "locks"))
    pl = T.load("v80").platform
    (pci / "vendor").write_text("0x10ee")
    (pci / "device").write_text("0x50b5")
    bar = pci / "resource2"
    with bar.open("wb") as f:
        f.truncate(pl["bar2_offset"] + 4096)
    monitor = host.open_transport(dev, dma=False)
    try:
        monitor.reg_write(0x84, 0x87654321)
        assert monitor.reg_read(0x84) == 0x87654321
        with bar.open("rb") as f:
            f.seek(pl["bar2_offset"] + 0x84)
            assert f.read(4) == bytes.fromhex("21436587")
    finally:
        monitor.close()
    with pytest.raises(OSError, match="queue 0"):
        host.open_transport(dev)
    queue = pci / "qdma-pf" / "qdma41001-MM-0"
    queue.parent.mkdir()
    queue.touch()
    actual_open = os.open

    def open_device(path, flags, *args, **kwargs):
        if Path(path) == Path("/dev") / queue.name:
            path = queue
        return actual_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_device)
    transport = host.open_transport(dev)
    try:
        data = np.arange(64, dtype=np.uint8)
        for channel in (0, 1, 7):
            offset = pl["hbm_base"] + channel * pl["channel_bytes"] + pl["channel_bytes"] - 64
            transport.mem_write(channel, pl["channel_bytes"] - 64, data + channel)
            with queue.open("rb") as f:
                f.seek(offset)
                assert f.read(64) == (data + channel).tobytes()
            np.testing.assert_array_equal(transport.mem_read(channel, pl["channel_bytes"] - 64, 64),
                                          data + channel)
        # The QDMA driver allocates one contiguous scatterlist per system call.
        writes, reads = [], []
        pwrite, readinto = os.pwrite, host._readinto

        def write(fd, buf, off):
            writes.append(len(buf))
            return pwrite(fd, buf, off)

        def read(fd, buf, off):
            reads.append(len(buf))
            return readinto(fd, buf, off)

        monkeypatch.setattr(os, "pwrite", write)
        monkeypatch.setattr(host, "_readinto", read)
        block = 256 << 10
        data = np.random.default_rng(80).integers(0, 256, 2 * block + 64, dtype=np.uint8)
        transport.mem_write(1, 64, data)
        np.testing.assert_array_equal(transport.mem_read(1, 64, len(data)), data)
        assert reads == writes == [block, block, 64]
    finally:
        transport.close()
