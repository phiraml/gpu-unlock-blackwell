# probe

`mma_rate.py` measures the thing the unlock changes, the issue-rate gap between
FP16 tensor FMA into FP32 and into FP16. Everything in this repository's
feasibility claim rests on this number, so it is a script rather than a
paragraph.

Torch only. Run it before and after any unlock attempt and diff the receipts.

```
python mma_rate.py                    # table and verdict
python mma_rate.py --json mine.json   # also write a receipt to diff
```

`5090-stock.json` is the baseline taken on an RTX 5090, driver 610.88, 575 W,
under WSL2 on 2026-10-24.

## Register-resident companion: `mma_issue_rate.cu`

`mma_rate.py` goes through cuBLAS and therefore inherits its kernel selection,
memory traffic and power-cap behaviour; its ratio can move with SM clock (see
issues #2 and #7). `mma_issue_rate.cu` complements it: one 256-thread block is
confined to one SM, each warp has eight independent accumulator chains, and the
kernel times register-only `mma.sync` loops with `clock64()`. It reports
FLOP/SM/clock for FP16→FP16, FP16→FP32 and BF16→FP32, so the ratio is
independent of clock and board power.

Build and run (CUDA Toolkit with `sm_120a` support; no admin or driver install):

```
nvcc -O3 -std=c++17 -arch=sm_120a -o mma_issue_rate mma_issue_rate.cu
./mma_issue_rate --trials 63 --json my-card.json
```

On Windows, build from a Visual Studio developer prompt (or call `VsDevCmd.bat`
first) so `cl.exe` is on `PATH`.

`cuobjdump --dump-sass mma_issue_rate` should show `HMMA.16816.F16`,
`HMMA.16816.F32` and `HMMA.16816.F32.BF16`. The program validates its output
against the exact closed form (`2,147,483,648.0` summed across the block) on
every trial. Use the median: occasional min/max excursions come from desktop
scheduling or preemption and do not affect it.

`rtx5080-gb203-2026-12-29.json` is a receipt from an RTX 5080 (GB203 desktop,
`10de:2c02`, 84 SMs, driver 621.40, CUDA 13.5, VBIOS `98.03.3b.00.cf`):
median 1014.98 FLOP/SM/clk for FP16→FP16, 511.17 for FP16→FP32 and 511.24 for
BF16→FP32 — 0.5036× and 0.5037×. It is a one-SM issue-rate probe, not a GEMM or
application benchmark.
