# Compatibility and validation status

[Documentation home](../README.md) | [Validation](validation.md) | [K3 → K3.1](k3-to-k31.md)

## Pins

| Component | Value | Notes |
|---|---|---|
| Model | `moonshotai/Kimi-K3.1-Pro` @ `80aff651` (25 Nov 2026) | 96 shards, 1561 GB, MXFP4 (compressed-tensors). Only `encoding_k3.py` changed since `d9e99b07` (multi-part text content is merged before tokenizing) |
| Draft | `RadixArk/Kimi-K3.1-Dflash2-Preview` @ `ea257b38` (6 Nov 2026) | 5.6 GB, `DFlash2DraftModel`, trained block 5 |
| Image | `lmsysorg/sglang@sha256:5901db14…` (= `dev-kimi-k31-pro-mi35x`, 9 Nov 2026) | sglang `de0f4918`, aiter `5405ee00`, sgl-amd-mono `219f40b`, ROCm 10.0.0, Python 3.12 |
| Node | bun159 (Nov) and bun161 (Dec): ROCm 10.1.0, amdgpu 7.1.9, 8 × MI355X (287 GiB), GTT 1133 GiB, MEC fw 0x2c | |

The image tag `dev-kimi-k31-pro-mi35x` moves. Upstream's MI355X AgentX numbers
were measured on digest `5901db14`, which is the one pinned here.

## Checked on Bunya (bun159, 10 Nov 2026)

| Check | Result |
|---|---|
| `gpucheck` | `rocm` mode: 8 devices, gfx950. `devices` mode: aiter cannot read rocminfo (use `rocm`) |
| `check` | registry knows `KimiK31ForConditionalGeneration`; DSA backend pinned to `triton` on ROCm; levers present: monokernel, DFLASH, block verification, ReplaySSM, DCP a2a, runtime reserve, row-sharded prefill |
| `flagcheck` | every flag of all four profiles accepted. `SGLANG_AMD_MONO_K31_WIDE` is inert on this digest (sgl-amd-mono 9cc3c30 made wide the default) |
| Image env | sets `HSA_NO_SCRATCH_RECLAIM=1` and `SGLANG_SET_CPU_AFFINITY=1` itself; the launcher overrides affinity to 0 for the Slurm cgroup |
| CPU tests | `python3 -m unittest discover -s tests`: all pass |

Serving measurements are in [Bunya measurements](#bunya-measurements).

## Upstream verification status (cookbook, 10 Nov 2026 cells)

| Cell | Upstream status |
|---|---|
| Agg TP8 · monokernel, DFlash 8 (c1, c4) | verified with DFLASH. **Hangs on Bunya at block 8** (below); this repo runs block 6 |
| Agg TP8 · DCP8 + HiCache, DFlash 6 / 5 (c8 … c56) | verified with DFLASH + HiCache L2 |
| any cell, `SPECULATIVE=none` | not verified |

Upstream's AgentX DFLASH acceptance was **simulated** (`SGLANG_SIMULATE_ACC_LEN`, 3.25–3.68), so real accept/reject patterns were never exercised in those runs. Upstream's
HiCache ratios assume a 1511 GiB GTT. This repo scales them for Bunya, and
adds a TTM shim without which SGLang refuses any HiCache pool on these nodes.

## Bunya measurements

bun159, 10 Nov 2026, the pinned image, weights and draft. Logs are in `logs/`
(`stress-*.log`, `kimik31-server-20261110-*.log`). Bench files are in
`$MODEL_CACHE_DIR/bench-k31/`. Each figure is a single run with no error bars.

### Startup

| Start | Time to ready | Notes |
|---|---|---|
| Cold (first ever) | 5159 s | ~62 min GPFS weight read (I/O-bound: every rank reads all 96 shards), ~20 min one-time FlyDSL/aiter JIT, ~3 min graph capture |
| Warm restart, same node | 311–371 s | JIT cache on scratch and weights in page cache |
| Restart after a HiCache run | ~20 min | HiCache pins ~0.86 TB of host RAM, which evicts part of the weights from page cache |

### Default profile (`lowlatency`, AGENTS=4, DFLASH block 6, monokernel)

KV pool 1,407,104 FP8 tokens at 1M context. The monokernel runs target-verify
for batch 1–4 × 6 tokens. `toolcheck` passes (2.8 s).

**Real agentic text** (`agentstress.py`, one growing session, 20k-token turns,
effort `low`, temperature 1.0):

| Context | DFLASH + monokernel | No speculation | K3 repo baseline (13 Oct, no spec) |
|---|---|---|---|
| 0–60k | **238** tok/s | 75 | 59 |
| 60–120k | **257** tok/s | 75 | 55 |
| 120–160k | **255** tok/s | 74 | 50 |

Real-text DFLASH accept length was 3.3–3.8 (upstream simulated 3.399). TTFT
for each new 20k-token turn was ~1.2 s with prefix-cache hits (cached 143,872
of 164,347 at turn 8). All needles were found and nothing was corrupted, in
both runs. **DFLASH is a ~3.3× win at every context length on real text,** so
it stays the default.

**Random-prompt bench** (`bench-kimik31.sh`, 1024 in / 512 out, n=64).
Acceptance is inflated to 5.6–5.7, so TPOT here overstates real decode:

| Concurrency | Output tok/s | Median TTFT | Median TPOT |
|---|---|---|---|
| 1 | 410 | 114 ms | 2.15 ms |
| 2 | 549 | 134 ms | 3.12 ms |
| 4 | 838 | 158 ms | 4.24 ms |
| 1 @ 100k in (`longcontext`, n=4) | 101 | 5.1 s (cold prefill) | 2.23 ms |

### `throughput` profile (AGENTS=16, DCP8 + HiCache + DFLASH)

It starts only with the TTM shim (see [troubleshooting](troubleshooting.md)).
The device KV pool is 11.15M tokens. HiCache pinned 32.9 GB KV + 74.9 GB KDA
state per rank (~862 GB total) with ratio 1.5 / mamba-host 6. `toolcheck`
passes. Random bench at concurrency 16, n=96: **1536 output tok/s**, median
TTFT 1.17 s, median TPOT 7.39 ms.

### 9 Dec 2026: 10 Nov recipe, block A/B and hang (bun161)

Same pinned image and draft, model `80aff651`, `AGENTS=4`. Real-text
`agentstress` sessions to 160k (8 turns of 20k), alternating effort `high` and
`low`, looped by `loop-until-hang.sh` (a hang = server log idle > 60 s):

| DFLASH block | Row-sharded | Monokernel | Sessions | Hangs | Decode tok/s (mean) | TTFT (median) | Accept len |
|---|---|---|---|---|---|---|---|
| 8 | on | on | 4 | 3 | ~300 before hanging (288 / 303 / 316 by context band, effort low) | 1.0 s | 4.26 |
| 8 | off | on | 1 | 1 | – | – | – |
| 8 | on | off | 1 | 1 | – | – | – |
| 6 | off | on | 12 | 0 | 255 | 1.20 s | 3.42 |
| **6** | **on** | **on** | **12** | **0** | **258** | **1.10 s** | 3.46 |

The hang: in the prefill of the turn after a block-8 decode, every GPU sits at
100% utilisation (~330 W) and every scheduler waits in
`torch.cuda.Stream.synchronize()` (`process_batch_result_prefill`), until the
300 s watchdog kills the server. It is not the monokernel and not row-sharding.
The v1 draft was trained at block 5, and upstream's block-8 numbers used a
simulated acceptance. **Block 6 is the default.** Logs and stack dumps are in
`$MODEL_CACHE_DIR/k31-debug-20261209/`; `logs/kimik31-server-20261209-b8-high-hang.log`.

### Draft v2 and newer images (9 Dec 2026)

| Image | Draft | Result |
|---|---|---|
| `lmsysorg/sglang:v1.0.0-rocm10-mi35x` (1 Dec) | v2 | cannot load v2: its corrector head needs sglang#52165 (merged 4 Dec) |
| `rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261208` (`0e09224b`, sglang `994642fb`, aiter `09497204`) | v2, block 8, monokernel on | **fails at startup**: the bundled sgl-amd-mono expects `KimiK3MoE.next_attn_read`, which this SGLang no longer has |
| same | v2, block 8, monokernel off | 6 sessions / 48 turns clean, accept len **4.10**, decode 214 tok/s, TTFT 1.10 s |

Draft v2 at block 8 did not hang, but without the monokernel it is slower
than block 6 with it. The next step is an image whose SGLang and
sgl-amd-mono agree again (v2 + block 8 + monokernel).

### Not yet measured on Bunya

The 5–56 agent cells of the 10 Nov recipe pass `flagcheck` but have only been
served at 16 agents (old recipe). The concurrent multi-agent soak at 16+
sessions with real text has not been run.

### `LOAD_FORMAT=presharded` (works with the shim, validated 9 Dec 2026)

On 11 Nov a presharded load read the dump for ~33 min and then failed:
`--enable-amd-monokernel: … the KDA in_proj is not merged`.
`PreshardedModelLoader._load_from_presharded` never calls the model's
`post_load_weights()` (still true in SGLang v1.0.0 and on main, Dec 2026). For
K3.1 that step builds the merged decode buffers (KDA in_proj, MoE front, DSA
indexer k-gate, MLA `w_kc`/`w_vc`, o_proj full weight), each as a view of, or
copy derived from, parameters it does not modify. The shim
(`K31_PRESHARDED_POSTLOAD`, set by the launcher) adds the call.

Validated on bun161, pinned image, default recipe (block 6):

| Check | Result |
|---|---|
| Dump run (normal load + write) | 428 s to ready; 1.5 TB |
| Tensor fingerprints, normal load vs presharded reload (`tools/fpdiff.py`) | target: **3,546 / 3,546 tensors identical on all 8 ranks**, private merged buffers included. Draft: identical values; `w_kc`/`w_vc` of its 5 layers come back contiguous instead of transposed views (layout only) |
| `toolcheck`, 6-session real-text soak | pass; 48 turns, no hang, no bad turn; decode 263 tok/s, TTFT 1.10 s, accept 3.58 (normal load: 258, 1.10 s, 3.46) |
| Cold start (dump not in page cache) | **2243 s** (cold start from the HF checkpoint on the same node: ~65 min) |
| Warm restart | **183 s**, weights 72 s (HF checkpoint: 239–333 s) |

The dump is keyed by TP/EP/quantization and model structure
(`TP-8-sig-<hash>`); a change there writes a new dump on the next start.
Different images need their own dump.
