# GPU tensor issue-rate baseline report template

Use this for a **stock, user-space** baseline report (or an after-unlock measurement). Do not include serial numbers, UUIDs, raw firmware dumps, or private keys.

## Title

`[Baseline] <GPU model> (<die>, <PCI ID>) — register-resident issue-rate baseline`

## Hardware

- GPU / die:
- PCI device ID / subsystem ID:
- SM count / L2 (if known):
- Memory / stock power limit:
- VBIOS:
- Board partner / laptop model (optional):

## Software stack

- OS / build:
- NVIDIA driver:
- CUDA toolkit / runtime:
- Probe commit or source hash:
- Build command:
  `nvcc -O3 -std=c++17 -arch=sm_120a -o mma_issue_rate mma_issue_rate.cu`
- SASS verification (`cuobjdump --dump-sass mma_issue_rate`):
  `HMMA.16816.F16`, `HMMA.16816.F32`, `HMMA.16816.F32.BF16` — spills: `0`

## Method

- Probe: `probe/mma_issue_rate.cu`
- Run command: `./mma_issue_rate --trials 63 --json <file>.json`
- Configuration: 1 CTA × 256 threads on one SM; 8 warps; 8 independent accumulator chains per warp; 256 steps × 64 rounds per mode; rotated mode order; 63 trials per mode.
- Validation: exact closed-form checksum `2,147,483,648.0` matched on every trial.
- No driver install, no firmware/register writes, no clock or power changes.

## Results — FLOP/SM/clock

| Path | Median | Min | Max | Ratio vs FP16-acc |
|---|---:|---:|---:|---:|
| FP16 × FP16 → FP16 acc |  |  |  | 1.0000 |
| FP16 × FP16 → FP32 acc |  |  |  |  |
| BF16 × BF16 → FP32 acc |  |  |  |  |

Full receipt: `<file>.json`

## Optional cross-check

- `mma_rate.py` cuBLAS result (if run):
- Any register readback (only if separately captured; state tool and access method):

## Limitations

- Register-resident issue rate on one SM, not a GEMM, cuBLAS or application benchmark.
- Min/max include occasional desktop scheduling excursions; use the median.
- No raw register/PLM/fuse readback unless explicitly reported.
- No claim of an unlock or workaround.
