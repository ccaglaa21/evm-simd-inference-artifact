# Artifact: Data Vectorization in EVM Smart Contracts

This repository is the reproducibility artifact of the manuscript
*"Data Vectorization in EVM Smart Contracts: SIMD Instructions and Memory Views for On-Chain Machine Learning Inference"*
(Ç. Nazar, S. Topal). It contains the patches that add the `MatrixHeader`
descriptor and sixteen integer SIMD instructions to the evmone interpreter,
every program and script behind the numbers of the paper and of its
supplementary material, the trained weights, and the outputs of the runs that
the paper reports.

The work extends the first author's M.Sc. thesis *Data Vectorization in
Blockchain Smart Contracts* (Gebze Technical University, May 2026).

## Contents

| Path | What it is |
|---|---|
| `EVMONE_COMMIT.txt`, `EVMC_COMMIT.txt` | pinned upstream commits: evmone `4938c0a3`, EVMC `496ce0f` |
| `simd_opcodes.patch` (748 lines) | group-level instructions, header operations, lane instructions, gas table, jump-destination analysis for the immediate byte, build flags |
| `xmacc_n.patch` (330 lines) | row-level instructions `XMACC_N` and `XMACC_N16` |
| `xmacc_v.patch` (250 lines) | row-level view instruction `XMACC_V` |
| `xmatmul.patch` (241 lines) | matrix-level instruction `XMATMUL` |
| `xprecompile.patch` (90 lines) | measurement only: an exported function with the row kernel of `XMATMUL` behind a call interface, which the test host of `experiments/xpre_host.hpp` maps to an address as a reference precompile. It adds no instruction and changes no gas output |
| `evmc_changes.patch` | one opcode constant added to the EVMC header (not used by the interpreter) |
| `numpy_simd.hpp` | `MatrixHeader` operations, copied into `lib/evmone/` before the patches are applied |
| `libsimdpp-2.1/` | header-only SIMD library, vendored from github.com/p12tic/libsimdpp at `55860b50` (Boost Software License 1.0) |
| `experiments/` | 42 C++ programs (gas, accuracy, safety and timing) and the Solidity baseline `ATVBaseline.sol` |
| `training/` | 31 Python scripts: training and quantization, accuracy sweeps, gas schedule, summaries, bounds, figures |
| `data/` | trained weights and biases (seed 42), image batches, floating-point reference predictions, spot-check weights of a second seed |
| `Dockerfile`, `run_selftest.sh` | isolated build of the patched interpreter and a self-test |
| `run_all.sh` | compiles and runs the gas, accuracy and safety programs, one output file per program |
| `run_views.sh` | three complete runs of the timed experiments on the vector build and on the scalar fallback build |
| `run_autovec.sh` | three runs of the same timed experiments on a fifth build per machine: default compile options, auto-vectorizer on, no hand-written vector path (`outputs/autovec_runs/`, analysed by `training/price_autovec.py`) |
| `run_nettime.sh` | three runs of the four network contracts (Paths S, N, N16, M) with their timing block on the vector, scalar fallback and auto-vectorized builds (`outputs/net_runs/`, summarised by `training/net_time_summary.py`) |
| `run_pre.sh` | three runs of the precompile measurement on the same three builds: `pre_bench` (XMATMUL and a reference precompile with the same row kernel on the same shapes) and the network contracts of Path M and Path P (`outputs/pre_runs/`, analysed by `training/price_precompile.py`) |
| `run_extra.sh` | three runs of the additional timed cases (`price_extra`): `XMACC_V` and `XMATMUL` with a partial last group, the standard instructions on an unpatched evmone and, on x86-64, a scalar build compiled for the native instruction set (`outputs/extra_runs/`, analysed by `training/price_extra.py`, which also reads a pinned session of `run_views.sh` in `outputs/pinned_runs/`) |
| `compare_outputs.sh` | compares the outputs of a run on another machine with `outputs/`, file by file |
| `.github/workflows/arm64.yml` | builds and runs everything on a 64-bit ARM runner of GitHub Actions and compares the outputs with `outputs/` |
| `outputs/` | outputs of the reported runs (see *Machines and runs*) |

## Instruction set

The four patches are applied to evmone in the order of the table above. The
instructions are defined from the Frontier revision on in the baseline
interpreter and are left undefined in the advanced interpreter.

| Instruction | Opcode | Gas | Patch |
|---|---|---|---|
| `XADD_IMM`, `XSUB_IMM` | `0xc7`, `0xc9` | 17 | `simd_opcodes.patch` |
| `XMUL_IMM` | `0xc8` | 21 | `simd_opcodes.patch` |
| `XGT_IMM` | `0xca` | 19 | `simd_opcodes.patch` |
| `XMACC` | `0xcb` | 23 | `simd_opcodes.patch` |
| `XRELU` | `0xcc` | 14 | `simd_opcodes.patch` |
| `XSUM32` | `0xcd` | 14 | `simd_opcodes.patch` |
| `XPACK` | `0xce` | 15 | `simd_opcodes.patch` |
| `XTRANSPOSE` | `0xdd` | 22 | `simd_opcodes.patch` |
| `XGATHER` | `0xe3` | 22 + k | `simd_opcodes.patch` |
| `XBCAST` | `0xe4` | 18 | `simd_opcodes.patch` |
| `XMACC_S` | `0xe5` | 74 | `simd_opcodes.patch` |
| `XMACC_N` | `0xe6` | 24 + 12 g | `xmacc_n.patch` |
| `XMACC_N16` | `0xe7` | 32 + 24 h | `xmacc_n.patch` |
| `XMATMUL` | `0xe9` | 270 + e (5 + 9 g) + 6 p | `xmatmul.patch` |
| `XMACC_V` | `0xea` | 50 + 10 g + 4 s | `xmacc_v.patch` |

`g` is the number of groups of eight elements in a row, `h` the number of
sixteen-element words, `k` the number of gathered elements, `s` the number of
elements read through a column stride other than one, `e` the number of output
entries and `p` the number of elements copied into the buffer of a strided
operand. The prices are the output of `training/price_calibration.py`
(`outputs/price_calibration.txt`). Five instructions (`XRELU`, `XGT_IMM`,
`XADD_IMM`, `XSUB_IMM`, `XMUL_IMM`) carry a one-byte immediate. Stack, memory
and halting behaviour of every instruction are listed in Table S2 of the
supplementary material.

Two limits of these encodings are stated in the paper. The values `0xe6` and
`0xe7` are assigned to `DUPN` and `SWAPN` by EIP-8024, and the extension of the
jump-destination analysis for the immediate byte is not backward compatible.
A deployment would need other opcode values and another immediate encoding.

## Build and self-test (about 10 minutes, Docker)

```
docker build -t evmone-simd .
docker run --rm -m 6g evmone-simd
```

The image clones evmone and EVMC at the pinned commits, applies the patches,
builds `libevmone.so` from scratch and runs `atv_closed_form`, which checks the
closed-form gas model of the strided kernel of Table S5 against the measured
gas. The last line must be `SELFTEST: OK (closed-form reproduced, zero error)`.

On x86-64 the interpreter is compiled with
`-march=native -mavx2 -mfma -O3 -DSIMDPP_ARCH_X86_AVX2`, so the host must have
AVX2. On a 64-bit ARM host the Dockerfile replaces these flags by
`-O3 -DSIMDPP_ARCH_ARM_NEON`. The scalar fallback build of either machine is
produced by the stages described below.

## Reproducing the numbers

There are three kinds of runs. Gas, accuracy and safety outputs do not depend
on the machine. Times do.

### 1. Gas, accuracy and safety programs: `run_all.sh`

```
mkdir -p outputs
docker run --rm -m 6g -e RUN_FALLBACK=1 -e RUN_SANITIZE=1 -v "$PWD/outputs:/out" evmone-simd sh /work/evmone/run_all.sh
```

This is the run that `outputs/MANIFEST.txt` records. The default stage takes
about 4 minutes, and the stages are switched on with environment variables.

| Variable | Stage | Time |
|---|---|---|
| (default) | every gas, accuracy and safety program on the vector build, and the Python scripts that need only `data/` | about 4 min |
| `RUN_FALLBACK=1` | builds the scalar fallback library (`-O3 -fno-tree-vectorize -fno-tree-slp-vectorize`, no vector backend), reruns the programs into `outputs/fallback/` and compares every file with the vector build (`FALLBACK_COMPARISON.txt`) | about 13 min |
| `RUN_SANITIZE=1` | builds the interpreter twice more with AddressSanitizer and UndefinedBehaviorSanitizer and runs the fourteen safety programs and eight gas programs on each (`sanitize_avx2/`, `sanitize_scalar/`, `SANITIZE_SUMMARY.txt`) | about 15 min |
| `RUN_SWEEPS=1` | five-seed accuracy sweeps over the full test sets (`seed_sweep*.py`), needs the raw MNIST and Fashion-MNIST files mounted at `/work/evmone/mnist_data` and `/work/evmone/fashion_data` | about 3 min per seed and script |
| `RUN_TRAIN=1` | retrains the networks and regenerates the weight files into `outputs/data_regen/`, needs the same raw files | machine dependent |
| `RUN_TIMING=1`, `RUN_SCALING=1`, `RUN_PRICE=1` | timing and price studies of the strided kernel of the supplementary material and a single run of the dense-layer scaling. The paper takes its times from `run_views.sh` instead | machine dependent |

A stage that is not switched on keeps its files from an earlier run, and
`MANIFEST.txt` notes this for every such file.

### 2. Timed experiments: `run_views.sh`

```
mkdir -p outputs/scaling_runs
docker run --rm -m 6g -v "$PWD/outputs/scaling_runs:/out" evmone-simd sh /work/evmone/run_views.sh
```

The script builds the vector library and the scalar fallback library of the
machine and runs three programs three times on each.

| Program | Measures | Files in `outputs/scaling_runs/` |
|---|---|---|
| `price_bench` | time of every added instruction and of the reference step | `<machine>_run<r>_price_<build>.txt` |
| `rowmacc_scaling` | dense layer, Paths S, B, N, N16 and M, nine row lengths | `<machine>_run<r>_<build>.txt` |
| `gram_views` | Gram matrix, Paths S, V, K, MV and MK, 23 shapes, and the shapes at the per-transaction cap | `<machine>_run<r>_gram_<build>.txt` |

`<machine>` is `x86` or `arm64`, `<r>` is 1, 2 or 3 and `<build>` is `avx2`,
`neon` or `scalar`. The `price_bench` files of the session from which the
prices were derived are kept in `outputs/price_calibration_runs/`, and those of
the second session, which was measured after the prices had been fixed, in
`outputs/price_validation_runs/`.

A rerun of this script measures new times. The committed files are the ones
that the paper reports and are not overwritten by `run_all.sh`.

### 3. Analysis scripts

These scripts read the committed output files and write one text file each.
They need Python 3 only and are run on the host from the repository root, for
example `python3 training/timed_summary.py`.

| Script | Reads | Writes |
|---|---|---|
| `price_calibration.py` | `outputs/price_calibration_runs/` | `outputs/price_calibration.txt`: reference rates, covering gas on the four builds, the gas schedule, coverage of the first session, standard instructions at their current prices |
| `price_validation.py` | the schedule and `outputs/price_validation_runs/` | `outputs/price_validation.txt`: coverage of the second session |
| `timed_summary.py` | `outputs/scaling_runs/` | `outputs/timed_summary.txt`: gas and time tables of the dense layer and of the Gram matrix on the four builds, time ratio divided by gas ratio in the 128 comparisons, spread of the three runs |
| `price_sensitivity.py` | `outputs/price_calibration_runs/`, `outputs/timed_summary.txt` | `outputs/price_sensitivity.txt`: the schedule and the gas ratios when only the two vector builds must be covered |
| `symmetric_bound.py` | `outputs/timed_summary.txt` | `outputs/symmetric_bound.txt`: Gram-matrix ratios against a scalar baseline restricted to the upper triangle (scaled, not measured) |
| `tx_overhead.py` | `data/mnist_batch.txt`, the three network outputs, `outputs/scaling_runs/x86_run1_gram_avx2.txt` | `outputs/tx_overhead.txt`: intrinsic gas and call data of the whole transactions, test of the call-data floor of EIP-7623 |
| `argmax_updates.py` | weights and first images in `data/`, `outputs/mnist_codecopy16.txt`, `outputs/fashion_codecopy16.txt` | `outputs/argmax_updates.txt`: the 41 gas between the MNIST and the Fashion-MNIST contract |
| `precompile_bound.py` | `outputs/mnist_rowmacc.txt`, `data/deep_meta.txt` | `outputs/precompile_bound.txt`: break-even prices of a dot-product precompile (also run by `run_all.sh`) |

The figure scripts `training/fig_*.py` need matplotlib and draw from the same
files. `fig_schedule.py`, `fig_dense.py`, `fig_time.py`, `fig_gram.py`,
`fig_cold_cost.py` and `fig_levels.py` write to `outputs/`. `fig_header.py`
writes `fig_header.pdf` to the repository root, together with a second
schematic that the paper does not use.

## Machines and runs

| Run | Machine | Record |
|---|---|---|
| Timed experiments, x86-64 (`run_views.sh`, three runs, AVX2 and scalar build) | Intel i7-11800H, 8 cores, Ubuntu 22.04 without a virtual machine | `outputs/scaling_runs/x86_MACHINE.txt` |
| Timed experiments, AArch64 (three runs, NEON and scalar build) | Arm Neoverse-N2, 4 cores, GitHub-hosted runner | `outputs/arm64/MACHINE.txt` |
| Gas, accuracy and safety programs, x86-64 (`run_all.sh`, AVX2 and scalar build, sanitized builds) | Intel i5-1135G7 inside a VirtualBox virtual machine | `outputs/MANIFEST.txt` |
| Gas, accuracy and safety programs, AArch64 (three runs, NEON and scalar build) | the same runner | `outputs/arm64/MANIFEST_run<r>.txt` |
| Auto-vectorized build (`run_autovec.sh`), network timing (`run_nettime.sh`), precompile measurement (`run_pre.sh`), additional timed cases (`run_extra.sh`), three runs each | the same two machines as the timed experiments | `x86_MACHINE.txt` and `arm64_MACHINE.txt` in `outputs/autovec_runs/`, `outputs/net_runs/`, `outputs/pre_runs/`, `outputs/extra_runs/` |
| Pinned session, x86-64 (`run_views.sh` with `--cpuset-cpus=2`) | the same x86-64 machine | `outputs/pinned_runs/` |

The 41 gas, accuracy and safety files are byte-identical between the two
x86-64 builds (`outputs/FALLBACK_COMPARISON.txt`), between the two AArch64
builds (`outputs/arm64/FALLBACK_COMPARISON_run<r>.txt`) and between the two
architectures (`outputs/arm64/ARM64_COMPARISON_run<r>.txt`). The gas tables of
the timed programs are the same in all twelve runs of each program, which
`timed_summary.py` and `run_views.sh` test.

`MANIFEST.txt` lists the date, the pinned commits, the compiler, the processor,
the result of every program and the sha256 of the output files that were
present at the end of the run. The files `atv_wallclock.txt`,
`rowmacc_wallclock.txt` and `rowmacc_scaling.txt` in `outputs/` are kept from
earlier runs, as the manifest notes, and the paper does not take its times
from them.

The workflow `.github/workflows/arm64.yml` repeats both kinds of runs on the
ARM runner at every push and fails if an output differs from `outputs/`. It
commits its files only when it is started by hand.

## Where each reported number comes from

| Paper | Program or script | Output |
|---|---|---|
| Gas schedule (Table 1, Fig. 3, Table S6), coverage of the first session (Table 3), standard instructions at their current prices | `price_bench`, `price_calibration.py` | `price_calibration.txt` |
| Coverage of the second session (Table 3) | `price_bench`, `price_validation.py` | `price_validation.txt` |
| Dense layer: gas and time of Paths S, B, N, N16, M, program sizes (Section 5.2, Figs. 4 and 5a, Table S3) | `rowmacc_scaling`, `timed_summary.py` | `scaling_runs/`, `timed_summary.txt` |
| Gram matrix: gas and time of Paths S, V, K, MV, MK, program sizes (Section 5.3, Figs. 5b and 6, Table S4) | `gram_views`, `timed_summary.py` | `scaling_runs/`, `timed_summary.txt` |
| Largest shape within the per-transaction cap (Fig. 7) and the cost of the copy-and-return part (Section S3) | `gram_views` | `scaling_runs/x86_run1_gram_avx2.txt`, last tables |
| Time ratio divided by gas ratio in 128 comparisons, spread of the three runs | `timed_summary.py` | `timed_summary.txt`, last two blocks |
| Sensitivity to the price rule (Section 5.3, Section S6) | `price_sensitivity.py` | `price_sensitivity.txt` |
| Baseline that uses the symmetry of the Gram matrix (Section 5.6, Section S3) | `symmetric_bound.py` | `symmetric_bound.txt` |
| On-chain choice between Path V and Path K (Section S7) | `gram_select` | `gram_select.txt` |
| Cold and marginal cost with weights as contract code: Path S, Path N, Path N16, deployment figures (Section 5.4, Fig. 8) | `mnist_swar_codecopy`, `mnist_codecopy`, `mnist_codecopy16` | files of the same names |
| Cold cost with weights in storage, marginal cost of Path B | `mnist_rowmacc` (Path N), `mnist_loops` (Paths S and B) | files of the same names |
| Fashion-MNIST contract of Path N16 | `mnist_codecopy16 fashion` | `fashion_codecopy16.txt` |
| Network contract with the matrix-level instruction, Path M: one `XMATMUL` per layer, conversion between the layers with standard instructions | `mnist_matmul`, `mnist_matmul fashion` | `mnist_matmul.txt`, `fashion_matmul.txt` |
| Whole transactions as a share of the cap, call-data floor of EIP-7623 | `tx_overhead.py` | `tx_overhead.txt` |
| The 41 gas between the two datasets | `argmax_updates.py` | `argmax_updates.txt` |
| Execution fidelity, quantization match and task accuracy on the 500 canonical images (Table 4) | `test_fullnet_500_acc`, `fashion_onchain_acc`, `seedchk_evm` (second seed, 100 images) | files of the same names |
| The 14 images on which the integer and the floating-point model of Fashion-MNIST disagree | `fashion_diag.py` | `fashion_diag.txt` |
| Accuracy on the 10,000 test images and quantization loss over five seeds (Table 4) | `seed_sweep.py`, `seed_sweep_fashion.py` | files of the same names |
| Calibration of the shifts from training images | `seed_sweep_fashion_cal.py` | `seed_sweep_fashion_cal.txt` |
| Effect of the output-layer bias (Section 5.4, Section S4) | `output_bias.py` | `output_bias.txt` |
| Clipped activations, worst-case bound of the accumulators (Section 4.2, Section S4) | `bias_scale.py`, `overflow_bound.py` | files of the same names |
| Break-even prices of a precompile (Section 5.6, Section S4) | `precompile_bound.py` | `precompile_bound.txt` |
| Strided group-level kernel (Table S5) | `atv_closed_form` | `atv_closed_form.txt` |
| Hand-written safety cases | `test_security_opcodes`, `test_security_matrix`, `sec_oob`, `sec_xgather`, `sec_xgather2`, `sec_xtranspose_big`, `sec_xmacc_n`, `sec_xmacc_v`, `sec_xmatmul`, `sec_saturate`, `sec_jumpdest` | files of the same names |
| Randomized differential tests (24,000, 32,000 and 60,000 trials) | `sec_fuzz`, `sec_fuzz_lanes`, `sec_fuzz_views` | files of the same names |
| Equivalence of the builds (Section 5.5) | `run_all.sh`, `compare_outputs.sh`, the ARM workflow | `FALLBACK_COMPARISON.txt`, `arm64/` |
| Sanitized builds, 44 program runs (Section 5.5) | `run_all.sh` with `RUN_SANITIZE=1` | `SANITIZE_SUMMARY.txt`, `sanitize_avx2/`, `sanitize_scalar/` |

All paths in the last column are under `outputs/`. The remaining `atv_*`, `mnist_*` and `int8_*` programs and scripts are earlier studies and cross-checks. `run_all.sh` runs them as well, and their outputs are part of the 41 compared files.

The integer networks take their rescaling shifts from the first 100 training images and add the output-layer bias to the output scores. The programs of the table above (`mnist_codecopy`, `mnist_codecopy16`, `mnist_matmul`, `mnist_swar_codecopy`, `mnist_rowmacc`, `mnist_loops`, `test_fullnet_500_acc`, `fashion_onchain_acc`, `seedchk_evm`) and the Python simulations implement this model, and `mnist_codecopy`, `mnist_codecopy16` and `mnist_matmul` also compare the ten output scores of the contract with the C++ reference. Eight earlier studies (`mnist_sload`, `mnist_layers`, `mnist_e2e_cb`, `mnist_loader_loop`, `mnist_unrolled_simd`, `mnist_batch_marginal`, `mnist_deploy_cb`, `mnist_swar_baseline`) read the same weight files and keep the instruction sequence without the output-layer bias, in the contract and in their own reference alike. The paper takes no number from them.

## What the artifact does not contain

The timed experiments were run without core pinning and without control of the
frequency governor, and the AArch64 times come from a hosted virtual machine.
No network of several nodes, no second client and no precompile implementation
are part of the artifact.

## License

The files written for this work are released under the Apache License 2.0
(see `LICENSE`). evmone and EVMC, which the Dockerfile clones, are Apache-2.0.
libsimdpp is distributed under the Boost Software License 1.0. See
`THIRD_PARTY_LICENSES`.

## Citation

See `CITATION.cff`. The archived releases of this repository are available at
Zenodo: https://doi.org/10.5281/zenodo.23495117
