# Alveo V80

The `v80` target builds an openTPU user design for the Alveo V80 PQ. It uses the
AMR V80 base design, PF1 BAR2 for the openTPU registers, QDMA MM queue zero for
host transfers, and both HBM2e stacks. The target, address map and measurements
are in [docs/v80.md](../../docs/v80.md).

## Build

Use Vivado with the XCV80 part, the V80 board files and a synthesis/implementation
license. Install openTPU's Python dependencies in the build environment. The
default board directory is the one checked out by the AMR build on qfpga0.
`AMR` may also point at the `alveo_v80/platforms/v80_base` directory of AMD's
amr_vivado_designs repository. The build reads its scripts, IP and constraints.

```sh
python -m pip install -e .
export AMR="$HOME/workspace/amr/build_v80/amr_vivado_designs/alveo_v80/platforms/v80_base"
make -C boards/v80 core     # accelerator only, out-of-context utilization
make -C boards/v80 bd       # validate the block design, clocks and address map
make -C boards/v80 synth
make -C boards/v80 impl
```

`PYTHON`, `VIVADO`, `JOBS` and `OUT` override the interpreter, tool binary, job
count and build directory. The default output root is `build/vivado_v80`.
The build reports setup, hold, routing, DRC and hierarchical resource use.
The Versal flow produces separate boot and PL PDIs. The live-load image is
`v80_base_wrapper_pld.pdi` from the completed implementation.

## Bring-up

The management PF and the user PF share a card. Use `ami_tool overview` and
`dma-ctl dev list` to identify both functions on the intended card. For the
qfpga0 card their BDFs are `41:00.0` and `0000:41:00.1`. Its queue device
prefix is `qdma41001`. With the board available for programming, a compatible
AMR boot image present and a timing-closed build, load the PL image using AMI.

```sh
sudo ami_tool pdi_program -d 41:00.0 -i "$PL_PDI"
```

Use the installed QDMA driver's `dma-ctl`. Inspect the current queue allocation.
For an unused user PF with `qmax` zero and an unallocated queue zero, provision
one bidirectional memory-mapped queue as follows. An already started queue can
be used directly.

```sh
echo 1 | sudo tee /sys/bus/pci/devices/0000:41:00.1/qdma/qmax
sudo dma-ctl qdma41001 q add idx 0 mode mm dir bi
sudo dma-ctl qdma41001 q start idx 0 dir bi
```

The test process needs access to PF1's `resource2` and the QDMA queue device.
Set the device and target in that process's environment. The memory diagnostic
writes to HBM, so run it with exclusive use of the card. The model stage reads
the Qwen3-0.6B checkpoint in `models/Qwen3-0.6B`.

```sh
export OTPU_DEV=qdma:0000:41:00.1 OTPU_TARGET=v80
otpu-smi --dev "$OTPU_DEV"
otpu-diag --dev "$OTPU_DEV" --only mem --mem full
otpu-selftest --dev "$OTPU_DEV" --model qwen3
```

## Board simulation

Run on the build host with Verilator, a C++ compiler, pytest, NumPy, CPU PyTorch
and Transformers. The test drives the synthesized board wrapper's datapath on
eight AXI memory models, checks the NoC addresses and compares model logits
with the ISA simulator.

```sh
python -m pytest -q tests/test_target.py tests/test_v80.py
```
