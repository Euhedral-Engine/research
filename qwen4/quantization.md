# Qwen4 mixed precision and quality

[Ranked experiments](README.md) · [Execution measurements](execution.md) · [Papers](papers.md)

## What transfers from Dense

The [original roadmap](../quantization/README.md) separated calibration, allocation, cache effects and executed quality. The later Euhedral Dense NVFP4-Trellis-RCO point used trellis on all 320 projections, with 114 at 4.0 bits, 88 at 3.5, 45 at 3.0 and 73 at 2.5. It kept NVFP4 heads and a Q3 token embedding. It measured 11.17 GiB and held-out KL 0.072 on its own reference. The transferable result is how to search. The widths, layer mix, cache and scores are specific to Dense.

Build a small feasible set for each fused object. Measure cold-weight one-row, two-row and real prefill buckets. The Dense cost table uses 512-row prefill and five-row verify. Qwen4 has 512-wide intermediate experts with very uneven **row counts** and different verification widths. Cache the cost per actual shape, representation, activation format and row histogram. Include mixed-format launches and pack/unpack work. Preserve distinct budgets for prompt processing, decode, verification, and a complete tool turn.

## Three external controls worth reproducing

| Evidence | What it supports | Main limitation |
|---|---|---|
| [NInfer 5090 results](https://github.com/Neroued/ninfer/blob/master/docs/performance/qwen4-35b-a3b.md) and [architecture](https://github.com/Neroued/ninfer/blob/master/docs/maintainer/qwen4_exp-model.md) | Calibrated W4A4 routed experts, row FP8 fixed projections, embedding and head, host NF4 PLE. With no drafting, its 260,107-token retrieval profile reports 35,191 prefill and 320.8 decode tokens/s. | Different model conversion, graph, placement, cache and workload. Reproduce the no-draft case first. A structured DFlash2 saturation number would confound workload and acceptance. |
| [Basalt precision tables](https://github.com/jesdga95/basalt/blob/main/docs/precision/qwen4-35b-a3b.md) and [STQ packs](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) | On 417 conversations the published NVFP4 row reports KL 0.0721 and 93.71% top-1, 4-bit STQ reports 0.0628 and 94.03%, 3-bit STQ reports 0.1117 and 91.95%. [Xylolabs](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-Basalt) also ranks its 4-bit STQ ahead of NVFP4 on its own three-way average. | Basalt's published NVFP4 row uses INT8 KV and STQ uses FP16 KV. Its reference uses top-K probabilities. STQ uses a different prompt path. These numbers cannot establish an isolated format gain or Euhedral quality. |
| [ISTA-DASLab Qwen4 GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | A per-layer gate/up versus down allocation is a credible cheap search. Scalar Q3_K at 3.50 bpw averaged 79.26 versus 79.44 BF16 on four tasks including coding. The IQ3_XXS 3.25 build averaged 76.08 versus 75.91 on five. | Budgets exclude token embedding, PLE and MTP and include non-expert linears. The IQ and scalar averages have different denominators. Reported noise is large enough to preclude a superiority claim. |

## Larger placement, 25–27 GiB

Preserve calibrated expert W4A4, the router, normalization, GDN state and small gates, QSA indexer, FP8 KV, PLE and tokenizer. Test shared-expert linears first as a small independent control, then GDN QKV/Z/output as the high-volume test. Follow with QSA projections and the hyper-connection (HC) mixers separately. Use a BF16 tile-tuned control, row-scaled FP8 E4M3 and symmetric INT8. Hold activation precision fixed to estimate storage damage, then test native A8 separately. Account for any hidden BF16 copy or expansion. One stored weight layout can have distinct prefill and decode kernels.

Combine QKV and Z only where the input is shared and branch-specific scales, output slices and rounding remain valid. Check token-row scaling under split prefill. The N=8192 grids can represent GDN QKV, QSA query/gate or HC up with different K. The N=256 grids can represent HC down or routing. Label K and N from the caller before tuning. Keep scale conversion and reads in the timed region.

An aggressive follow-up is W4A4 on selected GDN linears. [Minima](https://arxiv.org/abs/2609.04098) gives direct Qwen3.8 evidence. [Joint KV and state quantization](https://arxiv.org/abs/2611.38968) warns that low-bit recurrent **storage** is a different experiment. Test drift at chunk boundaries and by context depth with the recurrent state unchanged.

### Shared-expert weight-only screen

A CPU screen used 34 archived, real layer-zero BF16 MoE inputs from one 33-token unsplit prompt and its forced continuation. The inputs were tapped after hyperconnection mixing, at the shared-expert input. It used the artifact's BF16 gate, up, and down weights as a control. Both candidates used FP32 per-output-row scales, nearest-even quantization, BF16 dequantized weights, and identical CPU projection and BF16 SwiGLU boundaries.

| Relative L2 error against BF16 weights | E4M3FN | Symmetric INT8 |
|---|---:|---:|
| Gate | 0.995% | 0.861% |
| Up | 0.920% | 0.847% |
| Down with fixed BF16 activation | 1.346% | 0.904% |
| Combined shared expert | 1.434% | 1.002% |

INT8 had lower error across this request's four comparisons. The screen measures one layer's weight sensitivity. Native activation quantization, packed-weight admission, performance, and held-out quality still need evaluation.

### GDN weight-only screen

The layer-zero screen used a verified native capture of an unsplit 33-token prompt and one forced continuation. QKV and Z used the captured GDN input. The output projection used the captured gated-normalization output, holding the recurrent computation fixed. Both 8-bit candidates used the same CPU reference with BF16 dequantized weights and per-output-row scales. CPU BF16 output differed from the captured native BF16 outputs by at most 0.013% relative L2 across these three projections.

| Relative L2 error against BF16 weights | E4M3FN | Symmetric INT8 |
|---|---:|---:|
| QKV | 1.235% | 0.671% |
| Z | 1.226% | 0.509% |
| Output | 2.079% | 2.106% |

INT8 had lower QKV and Z error on this request. E4M3FN had the lower output error, by 0.027 percentage points. The independent projection screen holds GDN state and output activation fixed. Testing the changed projections through the recurrence requires a separate comparison. A CPU carry control replayed the archived 33-row BF16 prompt and the next forced row using the seven QKV words that changed at a prompt partition boundary. A, B, and their derived controls stayed fixed. Both FIR streams matched their native captures bit for bit. Carrying the changed QKV through FP32 recurrence changed four BF16 output words, including one on the forced row. Reinitializing the recurrence before that row changed 3,442 words. The CPU BF16 control differed from native recurrence on 18 words, more than the measured change between the CPU arms. This isolates the effect of the archived QKV change in the CPU recurrence. The [native comparison](#gdn-z-through-the-readout) below follows separate QKV and Z substitutions through the model.

### Layer-zero W8A8 arithmetic screen

The same 33 prefill rows and one forced row were evaluated with per-activation-row scales in addition to per-output-weight-row scales. The CPU screen dequantized to BF16 around FP32 matmul and rounded outputs to BF16. The shared-expert comparison chained gate, up, SwiGLU, and down. Each GDN projection used its exact BF16 operand, so recurrent state remained fixed in the comparison.

| Output or projection | Prefill E4M3FN | Prefill INT8 | Forced E4M3FN | Forced INT8 |
|---|---:|---:|---:|---:|
| Shared expert combined | 2.121% | 1.198% | 2.099% | 1.046% |
| GDN QKV | 1.614% | 1.563% | 1.843% | 1.903% |
| GDN Z | 1.532% | 1.296% | 1.605% | 1.360% |
| GDN output | 2.939% | 3.968% | 2.795% | 3.055% |

The shared expert favors INT8 on this fixture. GDN still shows projection-dependent behavior, with the output preferring E4M3FN in both phases. Measure standalone native kernels and carried recurrent drift before choosing a common serving format.

The native shared-gate operator also ran the two exact phase fixtures. INT8 activation codes, scales, integer accumulators and BF16 epilogue matched the integer-dot CPU oracle. At 33 input rows the promoted BF16 kernel took 11.207 µs and INT8 took 8.260 µs including activation packing and scaling. At one row BF16 took 2.733 µs and INT8 took 8.269 µs. INT8 used a cuBLAS integer GEMM, padded to 36 or four rows respectively, with an 8 MiB library workspace. Gate relative L2 against native BF16 was 1.079% in prefill and 0.855% on the forced row. Keep the existing one-row path and measure actual wide prefill before changing shared-expert dispatch.

#### Wide shared expert operator

Two shared gate/up projections consumed one INT8 activation pack and separate integer GEMM and scale passes. The control ran the tuned BF16 projection pair at the same row counts. Every activation code, integer accumulator and BF16 result on the INT8 path matched its numerical reference. Timing alternated arms over replicated weight addresses beyond L2. Rows repeat the captured 33 native operands to exercise wide launch shapes. Those repetitions add timing coverage only.

| Input rows | Tuned BF16 µs | W8A8 µs | W8A8 scratch bytes before 8 MiB library workspace |
|---:|---:|---:|---:|
| 128 | 25.764 | 14.587 | 524,800 |
| 512 | 47.860 | 22.727 | 2,099,200 |
| 4,096 | 293.854 | 48.923 | 16,793,600 |
| 7,936 | 576.991 | 91.497 | 32,537,600 |

The wide operator used 1,050,624 packed bytes per projection versus 2,097,152 BF16 bytes. Captured prefill relative L2 was 1.079% for gate and 1.026% for up, compared with BF16. The same guarded run measured both projection arms and their packing and scaling costs. It excludes SwiGLU, down projection, model execution and serving memory placement. Gate the wide-only model variant on complete requests and independent quality.

A separate cutover run passed the same exact integer checks. At one row the BF16 and W8A8 pair took 5.431 and 14.382 µs. At 16 rows they took 12.361 and 14.485 µs. At 17 rows the BF16 launch changed and the pair took 18.738 and 14.517 µs. This isolated crossover uses the promoted BF16 launch geometry. A model comparison can start with the confirmed wide shapes and a larger threshold to limit the mixed arithmetic to eligible prefill chunks.

The first shared INT8 serving attempt stopped during startup. The explicit arena and initialization of 11 cuBLAS/cuSOLVER handle pairs preceded a device-wide free-memory measurement that exceeded the explicit arena size by 1,851,441,152 bytes against a 256 MiB vendor reserve. The measurement does not attribute individual allocations. The existing serving graph assigns shared projection work to one lane. A source-only candidate charges the same vendor reserve with one handle pair and lane workspace. Its 4,096-row device charge is 377,667,584 bytes versus 629,489,664 for 11 lanes. The 4K device arm with one handle pair admitted the complete 10,240-expert bank at 27 GiB. Measured vendor overhead was 171,786,240 bytes. It executed 40 activation packs and 80 GEMMs in prefill with zero expert transfers. It emitted 128 tokens and first differed from the archived greedy continuation at token 35. The combined INT8-head and INT8-projection arm also admitted the full bank and first differed at that token. A paired teacher-forced replay held the target head and archived trajectory fixed and retained eight raw BF16 score rows. At output token 35, the BF16 top-two margin was 0.25 nats and the alternate raw top choice repeated. At that position the archived-token NLL increased by 0.553 nats and KL was 0.0852 nats. The maximum sampled KL was 0.1543 nats. The forced tokens themselves matched. Keep BF16 shared projections.

A separate E4M3FN weight-only pilot uses BF16 reconstructed from per-row FP8 gate/up weights. It round-tripped all 4,194,304 alternate bytes against the independent CPU reconstruction and verified the stock planner can keep all 10,240 experts at 27 GiB with the alternate and capture workspace. The private probe selects layer zero only for the registered prefill spans. The canonical 4K and independent Spanish fixtures both have archived BF16 score controls. The native down projection, BF16 head, FP8 KV, and singleton path use the stock model. The canonical 4K BF16 control matched all 128 archived IDs and eight complete BF16 score rows. The weight-only arm kept the full resident bank with no expert transfers during measurement. It changed output token 35 from 16,838 to 1,911. The forced row at position 3,997 repeated that change, with a 0.25-nat native top-1 margin and 0.197 nats higher archived-token NLL. Three positions exceeded the 0.02-nat KL gate, with a maximum of 0.0761 nats. On the independent 51-token Spanish request, the BF16 control matched the archived raw score rows exactly. The alternate changed the first output token from 27,186 to 1,642 at a 1.125-nat native margin. The teacher-forced first row repeated that change and increased archived-token NLL by 0.594 nats. Four of eight rows exceeded the 0.02-nat KL gate, with a maximum of 0.276 nats. Placement matched, all 10,240 experts stayed resident, and neither run moved expert records during measurement. Keep the BF16 shared projection. Measuring FP8 throughput requires a native fixed-linear kernel.

A separate CPU screen evaluated native FP8 represented dot products against the captured BF16 gate on 33 prefill rows and one forced row from the same trajectory. Row-scaled E4M3 on both operands produced 1.417% and 1.358% relative L2. Block-32 MXFP8 on both produced 1.571% and 1.520%. The same frozen gate registered 0.998% and 0.906% with the failed weight-only E4M3FN recipe. The CPU model leaves tensor-core accumulation order, gate/up cancellation, and independent mixed-layer inputs untested. Defer both tested recipes and keep BF16 shared projections.

The isolated shared down and GDN Z wide runs passed the same integer checks. Their timings include activation packing, integer GEMM and the BF16 epilogue for one projection.

| Projection and rows | Tuned BF16 µs | W8A8 µs | W8A8 scratch bytes before 8 MiB library workspace |
|---|---:|---:|---:|
| Shared down, 4,096 | 61.572 | 45.132 | 35,667,968 |
| Shared down, 7,936 | 113.784 | 100.060 | 69,106,688 |
| GDN Z, 4,096 | 447.006 | 166.159 | 75,513,856 |
| GDN Z, 7,936 | 1,730.726 | 361.211 | 146,308,096 |

At 7,936 rows the GDN Z operator saved more time than either shared-expert arm and used more workspace. These operator controls use fixed inputs. The following model tests check recurrent state and logit drift.

#### GDN Z through the readout

A CPU replay recomputed the verified integer Z checkpoint and carried the resulting BF16 projection through the actual sigmoid, RMS weights and BF16 output projection, using captured layer-zero recurrence output. Z feeds the gated readout. With QKV, A and B fixed, the layer’s recurrence and FIR history are independent of Z. Changed readout can affect later layers and future steps.

Across 33 prefill rows, pooled relative L2 was 1.294% at Z and 0.512% after the output projection against paired BF16. The last prefill row measured 0.717%. Two low-norm rows measured 4.64% and 4.42% with absolute L2 deltas of 0.00301 and 0.00280. The BF16 replay and native output differed by 0.013% pooled. One forced decode row measured 0.556% against paired BF16, as a sensitivity check for the arithmetic. Preserve BF16 singleton execution.

A native layer-zero comparison reproduced the archived BF16 control and exact W8A8 integer checkpoints. With identical QKV, A and B, convolution, FIR history, recurrent output and FP32 recurrent state agreed bit for bit. The gated and final projection errors against paired BF16 were 0.512% and 0.513% across the 33 prefill rows. The final projection differed from the independent CPU replay by 0.015%. A 16-row prefill and the singleton after the 33-row span used BF16 and matched exactly. This is a fixed-operand layer comparison.

A guarded serving pilot enabled INT8 Z at layer zero only for the 33-row prompt and kept BF16 for the singleton. Both arms used FP8 KV and all 10,240 experts with no expert transfers. Both BF16 score rows matched the sealed reference bytes. The pilot recorded one eligible INT8 launch and the same two forced IDs, 16 and 22. The top token also agreed. Independent recomputation from the raw logits measured 0.824250 nats of BF16-to-INT8 KL at the final prompt row against a 0.02-nat gate. Token 2 probability fell from 28.975% to 0.775%. The next forced row measured 0.000067 nats. Keep BF16 for Z. The cause of the prompt disparity and quality across longer contexts remain open.

A native layer-zero QKV-only screen ran INT8 weight and activation arithmetic for the 33 prefill rows. The CPU integer reference matched packs, scales, padded accumulators and the BF16 epilogue. Native BF16 reproduced the archived projection, FIR, recurrence and output. Across two independent candidate replays, full FP32 checkpoints matched each other byte for byte. Candidate GDN output error was 1.414% relative L2 across prefill. The next singleton computed the same BF16 QKV bytes as baseline and still had 0.783% output error. The full FP32 state differed from baseline by 1.878% after prefill and 1.864% after the forced step. Restoring the baseline FIR and state before the singleton recovered the complete native forced state and output. The operator comparison isolates the effect of carrying the changed state forward.

In a full-model check, only layer zero used INT8 QKV for the 33-row prefill. The control and candidate used the same executable, FP8 KV, 10,240 resident experts and no expert transfers. The next row used BF16 in both arms. Both runs forced the reference tokens, so their emitted IDs alone cannot establish agreement.

| Score position | BF16 winner | Candidate winner | Top-five overlap | KL from BF16 (nats) |
|---|---:|---:|---:|---:|
| Last prompt row, 32 | 16 | 550 | 4/5 | 1.751631 |
| Forced continuation, 33 | 22 | 22 | 3/5 | 0.000052 |

At the last prompt row, BF16 scored ID 16 at 22.750 and ID 2 at 22.250. INT8 QKV put ID 550 first at 23.750, ID 2 second at 21.250 and ID 16 third at 20.375. The original winner therefore trailed the new winner by 3.375. Its 0.875 gap to ID 2 measures the reversal of the original top two. That row exceeded the 0.02-nat screening limit and changed the greedy choice. Keep BF16 QKV. The forced row measures the next step on the reference trajectory only.

#### Isolating the GDN output projection

A layer-zero check changed only the output matrix on 33 prefill rows. The weight-only candidate rounded each row to the signed 8-bit grid with one FP32 scale, then materialized BF16 weights for the existing CUDA projection. The earlier convolution, gates, recurrence and normalized input matched their reference checkpoints. The original output matched the captured BF16 values exactly.

The candidate changed 59,318 of 67,584 output words. Relative L2 was 2.1081%, with a 2.5851% maximum on row 15 counting from zero. The forced singleton and the independent 16-row prefill bypassed the change and both matched exactly. This isolates projection error before measuring model logits.

A separate full-model check used the same executable and FP8 KV in both arms, with 10,240 static experts and zero expert transfers. The reference reproduced both archived BF16 score rows. The candidate substituted the same 16 MiB materialized weight in layer zero exactly once, on the 33-row prefill. The next step used the original projection. Both arms were forced to emit IDs 16 and 22. The scores show what greedy decoding would have selected.

| Score position | BF16 winner | Candidate winner | Top-five overlap | KL from BF16 (nats) |
| --- | ---: | ---: | ---: | ---: |
| Last prompt row, 32 | 16 | 550 | 4/5 | 0.799432 |
| Forced continuation, 33 | 22 | 22 | 3/5 | 0.000202 |

On the last prompt row, ID 550 scored 22.125 against 20.875 for the original winner. The 1.250 gap changed the greedy choice and the divergence exceeded the 0.02-nat limit. The forced continuation follows the reference history and cannot repair that failure. Keep the BF16 output projection. No combined low-precision GDN run qualifies on these individual results.

**Space-time framing.** The check preserves BF16 activation storage and computation. It tests numerical sensitivity only. Keeping the rounded codes in FP32 through rescaling preserved 172,209 negative zeros that a cast through signed integers would turn positive. All nonzero reconstructed BF16 weights matched across the two conversions.

### GDN W4A4 arithmetic screen

The 34 layer-zero captures also support a projection-only W4A4 control with fixed GDN state. The BF16 CPU replay stayed within 0.013% relative L2 of native. W4 and A4 use E2M1 with E4M3 scales per 16 values and a global FP32 scale. Each weight global spans one matrix. Activation globals are fitted to positions 0–15 and frozen across later positions and forced decode. The dequantized operands use FP32 CPU matmul and BF16 output rounding.

| Projection | Positions 16–32 W4 only | Positions 16–32 A4 only | Positions 16–32 W4A4 | Forced W4A4 |
|---|---:|---:|---:|---:|
| QKV | 3.61% | 3.03% | 4.71% | 4.29% |
| Z | 3.04% | 2.58% | 4.01% | 3.32% |
| Output | 7.37% | 6.76% | 9.97% | 9.24% |

The output projection receives the original gated-normalization activation. Its W4A4 error is higher than either single-side control and substantially above the two 8-bit weight-only errors. Keep the all-three-projection variant out of native trials at this quality screen. Independent prompts, selective projection choices, and recurrence or retrieval drift remain open.

### Layer-zero HC weight-only screen

A guarded capture at `6b85a5a4` retained exact BF16 inputs and outputs from both layer-zero HC mixers for a 33-token prefill and one forced step with FP8 KV. The output IDs remained `[16, 22]`. The validator checked all 16 phase, site and operand fields and clean retirement. CPU BF16 replay matched three of four forced projection outputs bit for bit. Its largest relative L2 residual across phases was 0.0236%.

| Projection | Prefill E4M3FN | Prefill INT8 | Forced E4M3FN | Forced INT8 |
|---|---:|---:|---:|---:|
| Attention down | 0.634% | 0.495% | 0.557% | 0.392% |
| Attention up | 1.790% | 0.799% | 2.472% | 0.881% |
| MoE down | 1.047% | 0.929% | 0.939% | 0.807% |
| MoE up | 1.813% | 0.826% | 1.717% | 0.746% |

Each comparison used per-output-row weight scales and the exact projection input. Both up projections used the original post-SiLU activation, so down error could not enter the up comparison. INT8 had lower relative L2 in all eight comparisons. A CPU gate control also reproduced all 17,408 captured post-SiLU BF16 words across both sites and phases. Quantizing both matrices in the same chain gave these two-site results with actual BF16 boundaries and the native scaled SiLU. Values are relative L2 percent against the paired BF16 chain.

| HC site and phase | E4M3FN | INT8 |
|---|---:|---:|
| Attention prefill | 1.880% | 0.928% |
| Attention forced | 2.572% | 0.883% |
| MoE prefill | 1.968% | 1.048% |
| MoE forced | 1.943% | 0.925% |

The prefill worst-row errors also favored INT8, at 1.275% versus 2.594% for attention and 1.425% versus 2.774% for MoE. This CPU weight-only replay covers two sites in one layer on a captured input. Quality beyond the captured prompt, QSA chaining and native timing remain open.

Across 40 layers, each attention and MoE HC site has a 256 × 8,192 down matrix and an 8,192 × 256 up matrix. Storing both as INT8 with one FP32 scale per output row saves 332,840,960 bytes across 80 sites, excluding the final mixer. Using the archived native BF16-head and FP8 KV plans at 4,096 rows, the budget also accounts for the static route table and current planner slack.

| Device cap and context | Existing native slots | Projected native slots | Projected automatic rows | Device bytes left after growth |
| --- | ---: | ---: | ---: | ---: |
| 24 GiB / 32K | 10,126 | 10,240 | 4,608 | 17,260,736 |
| 25 GiB / 128K | 10,093 | 10,240 | 4,352 | 15,704,256 |

Neither projection family alone reaches full native residency. These projections exclude any new loader or kernel workspace. The current HC execution requires BF16 matrices. A guarded one-site pilot reconstructed both row-INT8 matrices to BF16 for the layer-zero MoE mixer during ordinary prefill. The BF16 control matched the full archived score bytes and natural continuation for the 51-token Spanish prompt. Both arms kept the BF16 head, FP8 KV, full expert residency and identical partitioning. The candidate changed the first natural choice from 27,186 to 1,642. The BF16 winner's first score margin moved from +1.125 to −0.750, and the maximum forced-tail KL reached 0.3283 nats against a 0.02 gate. Keep BF16 HC. This experiment tested the reconstructed weights at one site and did not measure packed storage or runtime speed.

An exact packing screen checked all 160 BF16 projection bodies against their EDRL CRCs, then counted per-tile exponent streams while keeping the BF16 sign and fraction bits. The best fixed-window escape layout saved 193,517,056 bytes. Canonical exponent coding with a per-matrix codebook and a byte offset per group saved 213,229,568 bytes. Both layouts charged their indexes and 256-byte matrix alignment. The codec controls reproduced all 65,536 BF16 word patterns, and sampled first, middle and last groups from every matrix reconstructed the original bytes. These are CPU storage counts. At 24 GiB / 32K, the canonical layout saves 11,042,816 bytes more than the raw charge for the 114 missing native records. At 25 GiB / 128K it falls 47,484,928 bytes short of the raw charge for 147 missing records. A restart census charged 32-bit group starts, 16-bit relative bit offsets, lookup tables, descriptors, bounded input padding and aligned extents. Restarting every 128 values with one 4 MiB BF16 staging buffer left 3,118,848 bytes over the raw 32K gap. A second buffer exceeded the gap by 1,075,456 bytes. The 32- and 64-value variants also missed with one buffer. The CPU and CUDA decoder reconstructed all 8,388,608 bytes of an actual attention down/up pair. A guarded CUDA operator compared the unchanged BF16 linear with the same linear after decoding into a reused 4 MiB buffer. All projection bytes matched under synthetic activations. The invalid restart guard also refused the device input in all four cases.

| Projection | Rows | Native BF16 (µs) | Decode and BF16 linear (µs) |
| --- | ---: | ---: | ---: |
| Down | 1 | 4.804 | 47.572 |
| Up | 1 | 4.800 | 49.396 |
| Down | 7,936 | 619.436 | 664.464 |
| Up | 7,936 | 271.892 | 322.892 |

The singleton operator took about ten times as long. Wide projections took 7.27% and 18.76% longer. Keep BF16 serving. The storage arithmetic still leaves a possible 32K placement gain, but the staged decoder charges this extra work on the serving path.

### Layer-three QSA weight-only screen

A separate FP8-KV capture passed the 33-row prefill and forced-step golden, with all 12 operand fields validated. Using the captured inputs, CPU BF16 reproduced native key, value and output projections bit for bit on the forced row. The largest phase-relative residual was 0.0144%.

| Projection or slice | Prefill E4M3FN | Prefill INT8 | Forced E4M3FN | Forced INT8 |
|---|---:|---:|---:|---:|
| Query | 1.585% | 0.953% | 1.646% | 1.014% |
| Gate | 0.660% | 0.400% | 0.616% | 0.380% |
| Key | 1.702% | 1.341% | 1.577% | 1.207% |
| Value | 1.678% | 1.631% | 1.863% | 1.722% |
| Output | 3.142% | 2.345% | 2.899% | 2.049% |

INT8 had lower aggregate relative L2 for all ten phase and projection comparisons. The largest value-projection prefill row error was 2.072% at INT8 and 1.971% at E4M3FN. O used the original post-gate attention values for every arm.

A native tap captured the attention values just before the gate for the same 33 prefill rows and forced row. All 12 original fields matched their archived bytes, and applying the original gate reproduced all 139,264 post-gate BF16 values exactly. Recomputing both BF16 projections and the BF16 sigmoid and multiplication boundaries produced 0.0514% prefill and 0.0640% forced-row relative L2 error against native O.

| Phase | Format | Gate only L2 | O only L2 | Both L2 | Both max absolute |
|---|---|---:|---:|---:|---:|
| Prefill | E4M3FN | 0.771% | 3.142% | 3.234% | 0.03711 |
| Prefill | INT8 | 0.536% | 2.345% | 2.401% | 0.04004 |
| Forced | E4M3FN | 0.690% | 2.899% | 2.952% | 0.02344 |
| Forced | INT8 | 0.540% | 2.049% | 2.119% | 0.02768 |

INT8 had lower relative L2 in every arm. E4M3FN had lower maximum absolute error with both projections changed. The isolated O accounted for most of the observed aggregate error. This CPU replay keeps the native attention core, query, keys, values, and history fixed.

A separate CPU replay propagated each Q, K and V weight change through BF16 head normalization, partial RoPE, group-16 FP8 KV and causal attention. It used the same 33 prefill rows and forced continuation, with the original gate and BF16 O projection. With captured native Q/K/V, pre-gate relative L2 against the native capture was 0.00444% on prefill and 0.00362% on the forced row. Replacing the appropriate Q, K or V inputs with recomputed BF16 projections kept all pre-gate controls within 0.070%.

| Changed projections | Prefill E4M3FN output L2 | Prefill INT8 | Forced E4M3FN | Forced INT8 |
|---|---:|---:|---:|---:|
| Query | 0.708% | 0.457% | 0.607% | 0.528% |
| Key | 1.406% | 1.180% | 1.416% | 1.030% |
| Value | 2.719% | 2.504% | 2.676% | 2.834% |
| Query, key and value | 3.132% | 2.768% | 3.226% | 3.035% |

Each result compares its own BF16 projection replay. Value changes had the largest effect on this output. INT8 reduced prefill error for every tested group. The forced value row favored E4M3FN. This is one short attention capture with one split and every causal key visible. The [independent long-context K check](#independent-long-context-k-check) tests how a change in this family propagates through selected attention.

At `c8b05cfb`, a separate layer-three V-only device pair compared BF16 with the reconstructed E4M3FN weights on the archived 32K retrieval request. Fixed 4,096-row prefill passed the preset gate, with maximal forced-tail KL of 0.000227 nats. At fixed 7,936 rows, natural IDs and teacher-forced top-1 scores still matched. The first score shared two of the top five candidates and missed the three-of-five threshold. It had KL of 0.002685 nats. Retain BF16 V for serving.

A native O-only operator compared the promoted BF16 projection, W8A16 with full weight reconstruction, and W8A8 with activation packing and output scales included. The integer codes, accumulators and BF16 results matched their checkpoints. The wide sizes repeated the 33 prefill rows for timing.

| Rows | BF16 median µs | W8A16 median µs | W8A8 median µs |
|---:|---:|---:|---:|
| 1 | 11.47 | 24.93 | 12.43 |
| 33 | 59.80 | 63.41 | 12.72 |
| 4,096 | 482.58 | 488.72 | 132.56 |
| 7,936 | 1,931.67 | 1,941.08 | 274.39 |

The W8A8 operator raised relative L2 versus BF16 from 2.35% to 3.33% on the prefill rows and from 2.05% to 3.41% on the forced row compared with weight-only INT8. A 7,936-row W8A8 pass used 97,549,312 scratch bytes plus an 8 MiB BLAS workspace. A single-layer serving witness has passed CPU dispatch and scoring controls. It substitutes layer-three O on ordinary 32–4,096-row prefill when the span uses full attention. It retains BF16 O for selecting spans, skinny prefill and decode, and keeps FP8 KV in both arms. The scratch witness reserves 335,568,896 extra device bytes including the vendor reserve. The guarded comparisons cover archived short scoring, exact bypass and seven teacher-forced scores on a two-needle prompt derivative. The 32K trial below measures admission and retrieval on the same fixture.

The staged 32K comparison uses fifteen 2,048-row spans and a 1,892-row tail in both arms. Only the first span exercises W8A8. Both retrieval needles appear in later spans. The guarded natural greedy pair admitted all 10,240 experts with FP8 KV and matched seven output IDs and the stop reason across both arms. The trial took 58.349 s including load, with 7,651 MiB free at minimum. A separate teacher-forced pair captured all 248,320 logits at each of seven positions. Both arms ranked the archived token first at every position and shared four of five top choices on each row. Maximum BF16-to-W8A8 KL was 0.002081 nats over all seven rows and 0.001156 nats over the six decode rows. The forced trial completed in 59.866 s including load and left at least 7,655 MiB free. These checks cover one retrieval fixture and the one changed span. The normal 4,096- and 7,936-row partitions of this fixture use the existing BF16 projection, so the operator timing does not establish a request speedup.

A separate layer-three pilot exercised the FP8 selected-attention output. At a 7,936-row width, W8A8 replaced O on four full spans containing both retrieval needles. The 868-row tail and decode kept BF16. The same-runtime natural pair matched all seven output IDs and the stop reason. The separate teacher-forced pair kept top-1 on all seven rows, with maximum BF16-to-W8A8 KL of 0.000920 nats and mean forced-token NLL change of −0.000125 nats across the six decode rows. Both pairs kept all 10,240 experts and FP8 KV with zero expert transfers. They completed under 54 seconds including load. This is one retrieval fixture. The 4,096-row comparison replaced seven full spans and bypassed its 3,940-row tail. The natural IDs and stop matched again. All seven teacher top-1 tokens matched and maximum BF16-to-W8A8 KL was 0.002725 nats. The preset quality gate still failed because one row retained only two of five top scores, below the required three. Both models assigned the shared top token more than 99.9996% probability on that row. The three displaced BF16 top-five alternatives had 0.00000072 combined probability. Keep the width-specific failure in the record. It limits this pilot even though that rank change had little probability mass. The pilot failed the 4,096-row quality check. Keep BF16 for serving. This single retrieval fixture does not establish broader quality or an end-to-end speedup.

The separate current-stack layer-three INT8 O arm executed the expected single launch on the 51-row Spanish prompt. The archived BF16 control completed its full continuation. The candidate first changed output 17, from ID 4,976 to 637, then reached EOS after 54 generated tokens versus 60 for the BF16 control. An independently verified retry kept the same rejection gate and observed ordinary prompt and decode geometry, zero request expert transfers and clean shutdown. Retain BF16 O for serving.

A separate CPU audit replayed 657 upstream sparse selector rows with exact ordered IDs and counts, including 16 cutoff ties. The upstream fixture has different model geometry from the native capture. At fixed layer input, this layer's selector reads its own indexer queries and pooled keys, separate from the attention Q and K projections.

On the native 33+1 capture, the CPU replay scored every causal key in the available short window. Only the prefill projection under test changed. The forced Q and K projections, archived gate, V, FP8 cache codec and BF16 output projection stayed fixed. Changing prefill Q left the next attention output unchanged. Changing prefill K carried through the cached keys, with 1.132% E4M3FN and 0.831% INT8 relative L2 error in the forced attention core against the paired CPU BF16 control. Each changed the highest-scoring attention token in one of 16 forced heads. The K control's forced attention core differed from native by 0.00668% relative L2.

A private live K-only check used the same stack for the BF16 control and the candidate on the 32,612-token keyed retrieval prompt. Both arms used FP8 KV, all 10,240 experts, and four 7,936-row spans plus an 868-row tail. The layer-three candidate reconstructed row-scaled INT8 weights to BF16 for the four full prefill spans. The tail and all decode rows retained BF16 projection weights. Q, V, the indexer, and cache append kept their original dispatch. The two arms matched the seven archived greedy IDs and the stop reason. On seven full teacher-forced score rows, both put the archived ID first. The minimum top-five overlap was three and the maximum BF16-to-candidate KL was 0.002144 nats. The six decode score rows had maximum KL 0.001245 nats and mean teacher-token NLL change −0.000062 nats. These runs cover one retrieval fixture. The raw scores do not show which blocks the selector chose, and the reconstructed path does not measure native INT8 projection speed.

#### Independent long-context K check

The same weight reconstruction failed on a second, technical prompt of 32,612 tokens. Both private runs used the same executable, FP8 KV, a complete GPU expert bank and no graph capture. The candidate changed only the layer-three K projection for four 7,936-row prefill calls. The 868-row tail and decode used the original BF16 weights. The BF16 control reproduced all 128 archived outputs. The candidate first diverged at output 22 (ID 321 in place of 1,892). Only 22 of 128 IDs agreed at the same output index. Both requests reached the length limit.

Seven teacher-forced rows from positions 32,611 through 32,617 kept the same top token and at least three of the top five. The first decode row still exceeded the 0.02-nat limit with 0.047199 nats of KL across all 248,320 logits. Mean KL over the six decode rows was 0.011359 nats and teacher-token NLL rose by 0.016407 nats on average. A short top-token check alone would have passed.

The selector traces cover the four full-span ends, the last prompt row and the first decode row. All 24 sampled selections across both layers and both runs matched the top 512 blocks recomputed from the recorded scores. No cutoff was tied. Layer three had identical scores and block IDs in both arms. Layer seven replaced 9, 10, 12, 9, 26 and 10 blocks in order. These observations show downstream changes without isolating what caused the first different output.

**Space-time framing.** Reconstructing the weights before the BF16 projection isolates a storage change. The cached keys outlive that projection and can affect later rows. Keep BF16 K. This trial establishes a quality failure and gives no native INT8 timing.

#### Isolating the query weights from the gate

A separate layer-three test on the same 32,612-token technical prompt rounded only the query weights to a signed INT8 grid and reconstructed them as BF16 before multiplication. Each of the 16 heads occupies 512 projection rows, with the first 256 for queries and the next 256 for the gate. Rounding changed 7,584,719 of 8,388,608 query weights. All 8,388,608 gate weights stayed byte-identical.

Both guarded processes used the same private executable, FP8 KV and all 10,240 experts on device. Only the candidate's first four 7,936-row chunks used the reconstructed matrix. The 868-row tail and decode kept the original weights. Both arms emitted 128 tokens and ended at the length limit. BF16 matched the archive. The candidate changed output 10 from ID 321 to 11.

The six sampled rows preserved the full projection input, adjacent gate, K and V bytes. At the four full-chunk ends, 3,262, 3,279, 3,342 and 3,229 of 4,096 query outputs changed. The two later samples had zero changes. Layer-three selection scores and ordered block IDs matched. At layer seven, 9–23 of 512 blocks changed per sample. All 24 captured selections agreed with an independent sort and none tied at the cutoff.

| Forced position | KL from BF16 (nats) | Top five in common |
| ---: | ---: | ---: |
| 32,611 | 0.003763 | 4 |
| 32,612 | 0.071524 | 4 |
| 32,613 | 0.000104 | 5 |
| 32,614 | 0.000003 | 5 |
| 32,615 | 0.034609 | 5 |
| 32,616 | 0.065870 | 5 |
| 32,617 | 0.000008 | 4 |

**Space-time framing.** Both arms reserved the same additional 32 MiB device matrix. Keeping BF16 multiplication isolates rounding error. All seven forced top tokens matched, yet three distributions exceeded 0.02 nats and the natural continuation changed. Keep the original query weights. This test gives no native INT8 timing or memory saving.

### Output-head admission boundary

The 248,320 × 2,048 output head is 1,017,118,720 bytes in BF16. A planar row-8 representation with a separate FP32 scale for each output row takes 509,552,640 bytes before any new scratch. Both planes are already 256-byte multiples.

At 32K with a fixed 4,096-row prefill workspace, applying this delta to the promoted planner receipt projects that the full expert bank and static route would need at least 24,283.88 MiB. The same projection with the original head needs 24,767.93 MiB. A 24 GiB cap is between those boundaries. At 7,936 rows the projections are 25,101.61 and 25,585.66 MiB respectively. These byte-model thresholds include the existing static-route charge and fixed placement. Actual admission will depend on the new native head and workspace.

A guarded 4K capture retained eight exact head inputs and native logits. The streamed CPU BF16 replay preserved each row's top-1, top-5 and top-32 membership with at most 0.0026% relative logit error. Both row-scaled formats preserved all eight top-1 outputs and every top-5 member. E4M3FN retained 253 of 256 top-32 members and INT8 retained 254. Centered relative logit L2 ranged from 2.61–3.32% for E4M3FN and 0.95–1.06% for INT8. The largest greedy margin change was 0.125 for both. At the smallest native margin, softmax KL was 0.000460 for E4M3FN and 0.001059 for INT8. This fixed-operand test covers one prompt and seven forced continuation positions. In a separate guarded CUDA operator run, the original head matched all eight captured BF16 logit rows bit for bit. The INT8 path passed the fixed-input CPU checkpoint and top-1 and top-5 checks. Its median per-row kernel time was **307.21 µs** versus **609.58 µs** for BF16, including in-register dequantization. The INT8 weights and scales charged 510,601,216 bytes in the scratch allocator, compared with 1,017,118,720 bytes for BF16. The operator measured eight successive one-row graph nodes with separate weight buffers. The CPU planner accepted an alternate typed sidecar accounting at 32K and 24 GiB. BF16 yielded 10,126 expert slots and host routing. INT8 yielded 10,240 slots and qualified device routing, with 306,436,544 bytes of base slack before the route charge. At 64K and 24 GiB both plans had a partial bank. At 128K and 25 GiB the alternate head crossed from 10,093 slots to a full bank. The tested piece map requested exactly 509,552,640 sidecar bytes and zero original head bytes. The guarded 24 GiB serving pair reproduced that crossing. BF16 loaded 10,126 slots and made 10,012 expert transfers during the 32K request. INT8 loaded all 10,240 slots, qualified for device routing and made zero expert transfers. Both matched all 128 archived output IDs. TTFT moved from 8.042 to 3.840 s and decode from 26.23 to 120.31 tokens/s. The fixed arena fell from 4,633,597,440 to 4,126,031,360 bytes. Startup rose from 37.375 to 38.743 s. This measurement combines head compression, full admission and the change in routing. Request time was 12.883 versus 4.895 s. At 25 GiB both head formats admitted all 10,240 experts, used device routing and made zero expert transfers. In that paired 32K run, decode moved from 119.64 to 126.91 tokens/s and the request from 4.900 to 4.818 s. Both arms matched all 128 archived IDs, and all four grants passed the startup-inclusive timeout and teardown checks. A separate quality replay produced identical natural token IDs for three independently authored short cases. On 24 teacher-forced positions all top-1 tokens matched and the largest softmax KL against BF16 was 0.0001622. Both heads passed the Spanish prose check. Both returned a correct Rust expression outside the scorer's accepted forms. Both fenced the requested raw JSON, failing its wire-format check.

At 27 GiB both heads returned the same seven archived IDs on the 262,112-token retrieval prompt, with zero expert transfers. The INT8 head allowed the automatic chunk width to grow from 5,632 to 7,936 rows. TTFT fell from 32.426 to 27.681 s and startup-inclusive time fell from 73.811 to 68.386 s. This comparison includes the change in prefill width.

A separate BF16 reload restored the 1,017,118,720-byte BF16 head, uploaded zero INT8 head bytes, reproduced all three original short continuations and finish reasons, and retired all tracked device memory. Missing, wrong-length, forbidden-code and wrong-digest sidecars each failed CPU validation before CUDA. These controls qualify the tested fixtures and alternate-head rollback path. A separate opt-in loader validates the typed sidecar against the original BF16 source descriptor before admission and rechecks the actual upload bytes in 256 KiB pieces. Its CPU build and three integrity controls passed. The actual artifact and sidecar reproduced all 48 previous planner cases. At 32K and 24 GiB it admitted 10,126 BF16 slots or 10,240 with INT8. At 25 GiB each arm admitted 10,240. The opt-in INT8 plan scheduled 509,552,640 sidecar bytes and zero bytes of original head upload. Ordinary startup keeps the BF16 head and provides rollback. A separate guarded device pair exercised the authenticated loader at 32K and 24 GiB with FP8 KV and 4,096-row capacity. Both arms matched all 128 archived IDs. BF16 admitted 10,126 slots and issued 10,012 expert transfers, while INT8 admitted all 10,240 slots and issued zero. Steady decode moved from 26.56 to 71.67 tokens/s, TTFT from 9.721 to 3.928 s, and process startup from 56.627 to 49.254 s. The INT8 arm uploaded exactly 509,552,640 authenticated head bytes and zero BF16 head bytes. This pair crosses an expert placement boundary. A separate ordinary startup in the same typed build restored the full BF16 head upload, 10,126 slots, host routing and all 10,012 transfers. It matched all 128 IDs and retired all tracked device allocations. The rollback measured 28.26 decode tokens/s. A combined build with the optional shared gate/up pack verified 24 actual EDRL planner/account cases using both pinned packs and a modeled 11-lane geometry. At 32K and 27 GiB all four combinations retained every expert slot. This is CPU plan evidence. Allocations, kernel dispatch and combined model quality still need device checks.

The authenticated typed loader's first 4K serving pair used the same binary, a fixed 4,096-row prefill workspace and a 27 GiB engine budget. Both runs stayed fully resident with FP8 KV, zero expert movement and all 128 archived IDs. The INT8 arm uploaded 509,552,640 companion bytes and zero original head bytes. The BF16 control uploaded the original 1,017,118,720-byte head. Decode was 132.78 and 139.66 tokens/s respectively. Request time was 1.433 and 1.413 s. These timings are one order. A Rust exporter streamed the exact BF16 source head and reproduced the verified 509,552,640-byte companion byte for byte. Its focused controls refused invalid source rows, CRC mismatch and destination collisions. The full export and comparison used 0.49 GiB of CPU memory. The product quantization command reproduced the same bytes with a 0.52 GiB peak. A separate Linux smoke used the normal YAML field and engine startup at the same 24 GiB placement boundary. The INT8 run matched all 128 IDs with zero expert transfers and 117.29 decode tokens/s. Setting the companion to off and restarting restored the 10,126-slot BF16 layout, all 128 IDs and 10,012 transfers at 26.88 tokens/s. After switching companion reads to the native asynchronous file opener, the combined Linux build repeated both results. INT8 measured 118.13 decode tokens/s with zero expert transfers. Turning the setting off brought back 10,012 transfers and measured 26.40 tokens/s. Both runs reproduced all 128 IDs. A native Windows device run remains open.

At 128K, a matched pair at revision c8b05cfb used the same 26 GiB cap, FP8 KV, 31 prefill chunks of 4,096 plus the 1,024-row tail, 10,240 resident slots, and zero expert transfers. The only configuration change was the optional INT8 head companion. BF16 matched all 64 archived output IDs. INT8 first changed output 59 from 1,754 to 799, and the final five IDs differed as well. Keep BF16 as the 128K quality control. At 26 GiB both heads already fit the full bank and measured 116.51 and 116.68 decode tokens/s respectively in these single runs.

A teacher-forced comparison scored four matching positions around the 128K change. Every BF16 value entering the two heads matched bit for bit. At output 59 the BF16 head gave ID 1,754 a score of 21.125 and ID 799 a score of 21.000. The INT8 head assigned both 21.125. Greedy tie-breaking chose ID 799. The matching head inputs and raw scores explain the natural divergence at that token.

An offline top-two rerank applied to tied INT8 winners matched the BF16 winner in all 28 fixed-prefix samples, including 24 short code, JSON and Spanish score rows and the four 128K samples. It triggered twice and would read two original 4,096-byte head rows each time. Reading the eight highest-ranked INT8 candidates directly from the original BF16 head and projecting them on the CPU reproduced all 32 sampled native BF16 scores at 128K. An isolated CUDA witness kept the eight-byte selection key, skipped the file reads at both confident positions, and authenticated the original two weight rows at each of the two ties. All four projected BF16 score words matched the full-head reference. The first rerank kept token 11, and the second restored token 1,754. Seven additional device ranking controls passed. A separate natural 128K serving comparison then matched all 64 BF16 IDs after two retries. It authenticated 16 KiB of original weight rows with the same full bank, FP8 KV, and 4,096-row prefill geometry. Turning retry off restored all 64 IDs of the earlier INT8 continuation, including the different token at output 59, and read no original head rows. All arms retired with zero expert movement. A hardened owner moved tie observations to a bounded request-local buffer, took ownership of staging before submission, and checked shutdown before an accepted retry issued new reads. The hardened BF16, retry, and INT8 rollback runs repeated the same continuations. Retry again authenticated 16 KiB across two ties, and rollback read no original head rows. The three guards lasted 53.125, 54.234, and 55.285 s. This fixture qualifies two ties end to end. General ranking coverage and balanced timing remain open.

The preserved BF16 reference also matched all 512 outputs of a separate natural coding request. The same-binary plain INT8 and retry arms both chose ID 18,098 at output 217, where BF16 chose ID 16,349. Retry authenticated 48 KiB across six ties, none at the first divergent position. The full retry continuation matched plain INT8. All arms used FP8 KV and all 10,240 experts without transfers, and the guards stayed below 46 s. Keep BF16 as the default head. The earlier 128K result remains evidence for those two ties.

A forced replay of the coding prefix captured full score rows at outputs 1, 16, 216, and 217. All four BF16 score digests matched the archive, and the BF16 inputs to the two heads matched bit for bit at all four positions. At output 217, BF16 scored IDs 16,349 and 18,098 at 23.75 and selected the lower ID. INT8 scored ID 18,098 at 23.875 and ID 16,349 second at 23.75. The third INT8 candidate scored 20.875. Offline reranking those two candidates by their reference BF16 scores recovered ID 16,349. An inclusive margin of 0.125 would have selected this position and the tie at output 16. A two-row retry would read 8 KiB of original weights per trigger. The four forced positions establish the rank and margin at this divergence.

A natural device run of that coding request with the inclusive 0.125 margin matched all 512 BF16 IDs. It selected ID 16,349 at output 217 and authenticated 160 KiB across 20 decode retries. Both arms kept all 10,240 experts resident with FP8 KV and zero expert movement. BF16 and INT8 with retry measured 138.66 and 145.17 decode tokens/s in this single process order. The coding divergence informed the threshold. On a separate 32,612-token document the same margin matched all 128 BF16 outputs, with seven decode retries and 56 KiB of authenticated original weights. Both retained the full bank and moved zero experts. Decode measured 117.17 and 120.24 tokens/s, and both requests took about 4.129 s in one process order. At 128K with a 4,096-row limit, a separate pair matched all 64 BF16 outputs with four retries and 32 KiB of authenticated reads. One retry ran at the scored prefill boundary. The final retry recovered ID 1,754 at output 59. Both arms used FP8 KV, all 10,240 experts, and zero expert movement. Decode measured 111.14 and 118.45 tokens/s, with requests of 16.251 and 16.198 s in this one order. These three fixtures establish natural output agreement for the tested prompts. Disabling retry in the same binary restored all 512 archived plain INT8 coding outputs, including ID 18,098 at output 217, with no reads of original head rows. Four more natural requests ran with the frozen margin and a shared owner within each process. Both arms matched 242 archived IDs across Spanish prose, the canonical 4K document, an Osaka JSON request, and a Rust request. The three short prompts reached the archived end-of-sequence tokens. The candidate made five retries, all in the 4K document, and authenticated 40 KiB of original weights. The 4K document shares most of its prefix with the tested 32K document. The other three prompts were outside margin calibration, and their agreement required zero retries. These checks measure agreement with BF16, including its original formatting choices. A fresh reverse-order pair reproduced all 242 outputs, the three natural stops, and the five 4K retries. Summed request time moved from 2.436 to 2.330 s with BF16 first and from 2.415 to 2.422 s with retry first. Startup-inclusive process time moved from 43.887 to 42.615 s and from 42.545 to 44.284 s. The full-residency timing gain did not repeat.

A held-out technical request tested the same frozen 0.125 margin at 26 GiB, with both formats fully resident. The BF16 arm reproduced all 512 archived outputs. The retry arm matched the first 477 and made 23 authenticated two-row reranks. It refused output 478 at position 988 with the selector's ambiguous-maximum status. Both arms used FP8 KV, moved zero expert records during the request and retired cleanly.

Matched captures at position 988 reproduced identical 2,048-value inputs to the heads. Both score rows had 248,320 finite values. IDs 1,528, 26,502 and 26,564 tied at 21.125 under both heads. No other INT8 candidate came within 0.125. Ordinary greedy selection picked the lowest ID, 1,528, reproducing the BF16 winner. Replaying the private two-candidate selector reproduced its refusal because three winners cannot fit in the retry packet. This explains the refusal on that row. The shipped INT8 option uses ordinary greedy selection on this path. Keep BF16 as the default.

A second private retry kept the same 0.125 margin and the two-candidate path. It can also carry exactly three equal winners. Four or more remain unsupported. The 26 GiB technical run repeated all 23 earlier pair reranks. At position 988 it read three original BF16 rows, confirmed the three equal scores and chose the lowest ID. It then finished all 512 outputs with no further reranks. The entire continuation matched the BF16 control. The draft was off, all 10,240 experts remained on the device with FP8 KV and no experts moved during the request.

The captured score rows at 988 put the next distinct score 2.125 below the winning group in both heads. The top-five sets matched and KL from BF16 was 0.0000084 nats. The actual rerank used 12,288 bytes for the three rows and 200,704 bytes including the 23 pairs. Decode measured 143.05 tokens/s in this one diagnostic traversal. The older BF16 control used a different build. These data confirm the continuation of a known case, with no independent speed or general quality claim for the extension.

An independent 40-token lighthouse story used the same frozen rule without changing the 0.125 margin. A single executable ran BF16 first and then INT8 with retry, each for 512 natural outputs. Both matched every archived ID and stopped at the length limit. At input position 389 (output 351), the retry loaded IDs 13, 579 and 25,111. Each scored 18.875 in BF16. It selected ID 13. None of the story's outputs informed the earlier rule.

**Space-time framing.** Both arms used a 26 GiB device limit, 32K context, FP8 KV, one 40-row prefill and a fully resident expert bank. Neither reused a prefix or transferred experts. The retry made 27 two-row reads and one three-row read, 233,472 bytes in total. BF16 and retry decoded at 133.82 and 143.85 tokens/s, respectively, in this one order. This second natural triple tests the packet and the tie rule. It gives no bound on omitted winners, sampled output quality or larger ties.

A separate offline audit reconstructed the candidate set at 33 distinct positions with full paired BF16 and INT8 score rows. The 24 short fixed-prefix rows covered code, a city tool call and multilingual text. The nine selected rows from the long retrieval, coding and technical probes also had byte-identical saved inputs to the two heads. Those inputs were unavailable for the earlier short rows.

Using the frozen inclusive margin, 27 positions kept one candidate, five sent a pair and one sent an exact triple. The smallest gap to a fourth candidate was 1.25. Plain INT8 disagreed with BF16 at retrieval output 59 and coding output 217. The BF16 winner was inside the retry set in every row. With ties resolved by smaller token ID, the top-five sets matched in 32 rows and shared four IDs in the last case. Maximum KL was 0.0027644 nats. These rows informed the rule or its diagnosis. The independent story supplied event scores and generated IDs only. Neither exercise establishes general distribution quality.

At 24 GiB and 32K with FP8 KV and a fixed 4,096-row prefill limit, a CPU replay of the real artifact planner admitted 10,126 slots with BF16 and 10,240 with INT8 plus the frozen margin retry. The compact INT8 head and static route left 306,313,408 device bytes after all modeled charges. The retry uses existing device logits storage and adds 12,288 pinned host bytes. Full resident routing assumes the required CUDA kernels resolve. The live comparison confirmed both placements. BF16 loaded no expert records at startup and transferred 10,012 during the request. INT8 plus retry loaded all 10,240 at startup and transferred none during the request. Both arms matched all 128 archived output IDs. The candidate made seven retries and authenticated 56 KiB of original head rows.

| 24 GiB / 32K | Startup (s) | Request (s) | Startup plus request (s) | Decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| BF16 partial bank | 37.848 | 12.952 | 50.800 | 26.75 |
| INT8 and margin retry, full bank | 43.368 | 5.150 | 48.517 | 111.72 |
| Fresh BF16 rollback, partial bank | 34.925 | 13.373 | 48.298 | 25.78 |

The rollback restored the original BF16 head, all 128 output IDs, 10,126 slots, and 10,012 request-time expert transfers. It made zero retries. The request-time gain held against both BF16 runs. Startup plus request was 2.283 s shorter than the initial BF16 run and 0.219 s longer than rollback. This comparison measures the combined head and residency change at the capacity boundary.

A second boundary test at 25 GiB used a 128,000-token prompt, FP8 KV, and the same 4,096-row prefill limit. BF16 admitted 10,093 slots and transferred 10,435 expert records during generation. The authenticated INT8 head and margin retry admitted all 10,240 slots, loaded them during startup, and transferred zero experts during the request. All three arms matched all 64 archived output IDs. The candidate authenticated 32 KiB across four retries, including the scored prefill boundary and the previously divergent output 59.

| 25 GiB / 128K | Startup (s) | Request (s) | Startup plus request (s) | Decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| BF16 partial bank | 37.497 | 29.890 | 67.387 | 25.80 |
| INT8 and margin retry, full bank | 41.767 | 16.444 | 58.211 | 114.35 |
| Fresh BF16 rollback, partial bank | 37.557 | 29.378 | 66.935 | 27.39 |

The rollback restored the original BF16 head, 10,093 partial slots, 10,435 request-time expert transfers, zero retries, and clean teardown. The candidate shortened the request by 12.934–13.445 s and startup plus request by 8.724–9.176 s against the two BF16 runs. The three arms measure the combined head and residency change at the capacity boundary. Keep BF16 as the default head.

## The 20 GiB test case

The 32K control was 2,536 records short. Each occupied 1,773,568 bytes. Keeping all other allocations unchanged requires recovering 4,497,768,448 bytes, or 4,289.41 MiB. The 40 × 256 records hold 32,212,254,720 routed weights. One effective bit per weight costs 3,840 MiB. The current bank occupies 17,320 MiB including alignment, or 4.5104 effective bits. With no other change the budget allows about 3.3934 bits.

The [4K fallback on the packed decode build](execution.md#host-fallback-at-20-gib) also admitted 7,704 records. Its second request still transferred 4,819 records, or 7.96 GiB. Include repeated-request traffic and decode tokens/s in the precision comparison even if a smaller format falls just short of full residency.

The 20 GiB control maps the 970 MiB token embedding to pinned host memory. Its placement records 1,017,118,720 mapped bytes and no staging ring. The earlier estimate counted 484.05 MiB of embedding savings toward device capacity. That saving applies only to host memory here. The corrected **device estimates** retain the existing 1,671,616 bytes of slack and replace each resident BF16 matrix below with one byte per weight plus four bytes per output row.

| Object | Shape or scope | BF16 MiB | Saved MiB |
|---|---|---:|---:|
| GDN QKV, Z and output | 30 layers, 2048→8192, 2048→4096, 4096→2048 | 1,920 | 958.36 |
| QSA Q with gate, K, V and O | 10 layers, 8192 + 512 + 512 outputs and 4096→2048 | 520 | 259.57 |
| Shared experts | 40 layers, two 2048→512 and one 512→2048 | 240 | 119.53 |
| HC input mixes | 80 sites, 8192↔256, final mixer excluded | 640 | 317.42 |
| Output head | 248320 × 2048 | 970 | 484.05 |
| Token embedding | 248320 × 2048, already host mapped | 970 host | 0 |
| Total device |  | 4,290 | 2,138.94 |

Before charging device routing, the five hypothetical changes leave 15,906,404,352 bytes for experts. Full residency also needs a 123,136-byte static routing table. Charging it once leaves **15,906,281,216 bytes, or 3.9504 effective bits per weight**, before new scratch or record alignment. That is 2,150.59 MiB short of the native bank. Even an unpadded four-bit payload exceeds it by 190.59 MiB. Basalt's reported 15.15 GiB bank exceeds it by about 344 MiB. At nominal 3.5-bit gate/up and 4.5-bit down, the payload takes 14,720 MiB, leaving 449.41 MiB for metadata, alignment and other allocations.

The quality screens leave all five device matrix families in BF16 by default. The optional INT8 head remains available for qualified fixtures. With the default BF16 head and linears, the same 20 GiB, 32K, 4,096-row plan leaves 13,663,444,736 bytes for expert records and new allocations after preserving the original placement, reserve, slack, and 123,136-byte static route. The embedding stays host-mapped.

The full bank has 10,240 records of 3,145,728 weights each. After subtracting new workspace and other allocations from the available bytes, divide by 10,240 and round down to a 4 KiB boundary. The resulting uniform stride has to cover all planes, scales, indices and padding within a record.

| Extra allocations outside the bank | Maximum bytes per record | Effective record bits per weight | Unused after alignment |
| ---: | ---: | ---: | ---: |
| 0 MiB | 1,331,200 | 3.3854 | 30.48 MiB |
| 64 MiB | 1,327,104 | 3.3750 | 6.48 MiB |
| 128 MiB | 1,318,912 | 3.3542 | 22.48 MiB |
| 256 MiB | 1,306,624 | 3.3229 | 14.48 MiB |
| 512 MiB | 1,277,952 | 3.2500 | 38.48 MiB |

Six [combined W56 and W48 records](#combined-gateup-and-down-records) each occupied 1,327,104 bytes. Extrapolating their stride to 10,240 records gives 13,589,544,960 bytes, leaving 70.48 MiB for all new allocations. One more 4 KiB page per record would consume 40 MiB of that allowance. Materializing a 2,048-wide BF16 input across 4,096 rows and eight routes would alone require 128 MiB. Any implementation would need to bound the live work per wave or reuse storage already charged.

| Candidate with default BF16 matrices | Projected shortfall at 20 GiB |
| --- | ---: |
| W56 gate/up with native down | 1,809.52 MiB |
| Native gate/up with W48 down | 2,409.52 MiB |
| W64 gate/up with native down | 3,089.52 MiB |
| Lossless compact with two pools | 3,469.52 MiB |

The trellis rows extrapolate measured record sizes to all 10,240 experts before new directories or transform workspace. The lossless row includes pool rounding, typed and scale-loan slabs, and the eager module allowance, with the static route charged once. Its modeled floor is 25,112,895,744 bytes (23.39 GiB). At 24 GiB / 32K the [installed comparison](#installed-qwen4-runtime) placed 10,126 native experts or all 10,240 compact experts on the device. [Narrower prefill](#full-native-decode-with-a-narrower-prefill) also fit the full native bank.

Native draft residency requires a fresh budget. Even the optional 31-tensor BF16 inventory is 1,717,249,536 bytes before its workspace. The 32K draft sizing experiment charged 1,994,422,808 device bytes in total for the draft path. With the same 20 GiB cap, admitting it first reduced target slots from 7,704 to 6,580. Retaining 7,704 slots required a 23,467,587,672-byte cap in that plan. This is a sizing result. A live draft must also preserve the placement used to measure the target. A 20 GiB cap is a test condition on a larger card. The 16 GiB case must be planned separately.

Keep the host BF16 gather as the control. A resident 8-bit embedding would consume another 485.95 MiB before buffers. Treat the mapped FP8 n-gram table independently. [NInfer's PLE-only ablation](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer) makes NF4 worth trying for host space, with under 0.1% relative PPL movement on its own corpus. It buys no expert slots while the table stays on the host. In the [grouped 32K trace](execution.md#grouped-prefill-results), the copies took 2.607 ms of 4,462.272 ms. Even halving copy time alone would save at most 0.03% of that interval. After [parallel read issuance](execution.md#parallel-read-issuance), exposed wait fell from 551.737 to 91.098 ms while copies still took 2.517 ms. Keep parallel issuance fixed in future format tests and measure host space separately from request speed.

### Lossless scale packing

In a layer-three sample of eight real routed experts, gate/up used 34–44 scale codes per matrix and down used 30–38. None fit a 16-entry exact dictionary without escapes. Byte histograms averaged about 3.85 bits per scale, and independent compression retained roughly 56% of each plane on average. This is one layer and a storage screen. Even halving the full 1,920 MiB of scale bytes would recover only 960 MiB before alignment and metadata. That leaves roughly 1,190 MiB of the projected gap after the five fixed-weight changes above. Revisit [lossless packing with escapes](https://arxiv.org/abs/2612.19178) only with evidence of a placement benefit.

### The largest record controls admission

Euhedral's measured planner sizes every slot to the largest expert record. Mixing a single full-size record with smaller ones can erase the entire device saving. Host staging also uses the largest aligned record. Validate the final allocation against actual slot counts, staging buffers, pinned memory, transient peaks, scales and verifier scratch.

Recomputing the 20 GiB projection from the qualified partial-bank receipt preserves the 4,096-row workspace and its existing slack. The five matrix changes save 2,242,836,480 bytes under the stated scaling layout. After charging the 123,136-byte static device table, the maximum record is **1,552,384 bytes padded to the converter's 4 KiB record boundary**. A candidate with 917,504 raw gate/up bytes and 589,828 native down bytes can place at most **44,800 bytes of companion data before the 256-byte-aligned down projection**. Adding one more byte there raises the padded stride by 4 KiB and the full bank by 40 MiB. With no extra gate/up metadata, the padded bank leaves about 409 MiB after static charges. Growing the workspace to 7,936 rows would cost another 857,456,640 bytes.

These are projected bounds. The current static route still requires native record size, offsets, and layout. A full-shaped serializer control must account for the actual trellis scales, codebooks, transforms and restart fields before the planner can qualify mixed-record admission.

| Candidate | Nominal expert bits before overhead | Result at 20 GiB with 4,096-row prefill |
|---|---:|---|
| All projections at four bits | 4.000 | The raw payload alone needs 15,360 MiB. It exceeds the BF16 plan by 2,329.52 MiB and the hypothetical five-cut plan by 190.59 MiB. |
| Gate/up at 3.5 bits, native down | 3.833 | The [padded W56 stride](#fixed-record-format-checks) misses the BF16 plan by 1,809.52 MiB. The five-cut projection leaves 329.41 MiB before scratch. |
| Native gate/up, down at three bits | 4.000 | The padded record exceeds even the five-cut projection by 270.59 MiB. |
| Half native and half 3.5-bit trellis | 4.000 | Keeping 5,120 native slots and charging just 3.5 bits for each remaining weight needs at least 15,380 MiB, already 210.59 MiB over the five-cut projection. |
| Gate/up at 3.5 bits, down at three bits | 3.333 | The [combined records](#combined-gateup-and-down-records) fit the BF16 projection with 70.48 MiB left for other allocations. Five of six sampled experts lost to native after refitting down. |
| GSQ scalar mixture across layers | Varies | [Six published layouts](#published-gsq-expert-allocations) fit with per-layer strides. No tested fixed stride fit. The best local errors on the four coding experts still trailed native. |

NVFP4 is counted at 4.5 including group scales here. A 3.5-bit trellis label does not include all companion data. These are format proposals. The current Qwen4 importer enforces the pinned NVIDIA recipe. Use an experimental conversion and explicit metadata for changed layouts. Do not reinterpret a validated NVIDIA record.

### Exact expert-scale dictionary screen

A bounded round-trip used three deterministic sampled experts in each of 40 layers. All 120 full-record CRCs and both scale planes per record passed. A 15-entry per-plane dictionary uses one reserved nibble for raw literal escapes. The stream includes a restart offset for each 1,024-scale tile, enabling independent exact decoding. After 256-byte plane alignment the retained scale bytes ranged from 52.73% to 60.81%, with a median of 53.78%. Projected total record strides at 4 KiB alignment ranged from 1,683,456 to 1,699,840 bytes.

Sizing every slot to the largest sampled record projected 720 MiB saved. The full-bank scan read the two raw scale planes of every expert and reproduced all 120 original size receipts and their exact scale digest. The largest projected stride was 1,708,032 bytes, versus 1,699,840 in the sample. At that uniform stride the full bank would save 640 MiB. At each layer's maximum it would save 758 MiB, and individually padded records would save 865.68 MiB before extra addressing. These counts include the dictionaries, restart indexes, literal escapes and padding. The corrected 20 GiB plan still needs about 2,150 MiB after the fixed-weight cuts. At 24 GiB and fixed 4,096-row prefill, the actual BF16-head planner receipts give a narrower target. After accounting for every missing native slot and the current device route charge, the 640 MiB uniform saving leaves an arithmetic budget of 448.07 MiB for new workspace at 32K and 88.07 MiB at 64K. At 128K the resulting bank remains 631.93 MiB over. The matched INT8-head planner reduces fixed residency by 507,566,080 bytes. At 64K it still admits 10,199 native slots, and a uniform packed bank would then leave 572.12 MiB for new work. At 128K the same head admits 9,774 native slots. A uniform packed bank remains 147.88 MiB over, a per-layer packed bank remains 29.88 MiB over, and individually padded records would leave 77.81 MiB before new addressing and workspace. Grouping the recorded sizes into two fixed-stride pools gives 9,841 records at 1,687,552 bytes and 399 at 1,708,032 bytes. After charging an additional 16-byte address entry per expert and the existing static route, two pools would leave 44.17 MiB. Three pools would leave 71.91 MiB. A CPU directory check mapped all 10,240 source records into two pools and resolved all 122,880 ordered demands from an archived 4K decode trace. The second pool supplied 4,672 demands, and 2,559 of 15,360 layer steps touched both pools. The check rejected a missing source, a one-byte-short budget, a truncated directory, an owner swap and a truncated 64-bit offset. One archived eight-expert prefill packet placed seven records in the smaller pool and one in the larger pool. All eight source CRCs and reconstructed native bytes matched. The packet test refused invalid owners and classes, misalignment, short extents and a corrupt restart. The guarded RTX 5090 comparison then reconstructed the same seven small-pool records and one large-pool record on the GPU. It matched the native record bytes, per-expert projections and ordered BF16 combine. The eight-record packet used 13,521,024 bytes including its directory, plus 1,773,572 bytes of rebuild scratch, and the correctness grant completed in 3.489 s. These are capacity estimates at a 24 GiB cap and fixed 4,096-row prefill. A compact bank needs typed addressing and unpacking. The [private serving measurements](#private-startup-and-serving-measurements) include admission and complete requests.

A CPU startup proof checked all 10,240 real directory descriptors against the two pool extents. Its ledger charged 17,288,704,000 bytes for the pools, 163,840 for the directory, and 3,481,600 for one native and one compact host buffer. It refused either budget one byte short. Seven real encoded payloads retired and the proof refused directory publication because 10,233 payloads were missing. A separate simulation with complete record retirement waited for the directory marker before publication. The controls checked that corrupt or duplicate inputs, cancellation, and failed records returned both claims after outstanding work retired. A second CPU harness ran the current population callback bodies with a typed test map and synthetic transfers. The final record marker gated the directory copy, and the table marker gated delivery. Confirmed failures released the claims. A missing retirement kept the corresponding claims held. Only seven packed payloads were materialized and separately verified against source bytes. The current static loader requires a single native stride. A Rust spool writer validated the complete 10,240-cell geometry and wrote seven cross-layer sample cells. All seven matched the independently encoded records byte for byte. The verifier refused that sample as a complete bank. The proposed complete file is 17,289,363,456 bytes including its header, directory and record certificates. Only the sample was written. In a device charge model with 2 MiB allocation rounding, eight native reconstruction loans leave 23,197,888 bytes at the 24 GiB, 128K INT8-head and FP8-KV boundary. Sixteen leave 8,517,824 bytes, and 24 exceed the budget by 6,162,240 bytes. These are model charges. A private CPU owner reconstructed eight real mixed-pool cells and matched the native records byte for byte. Deterministic completions kept each loan until gate/up and down retired. They verified refusal of a ninth live loan, reuse with stale-handle rejection, cancellation, lost-marker drain and native rollback. An eight-cell CUDA witness then exercised the actual gate/up and down readers. It held the down stream while gate/up retired, refused a ninth loan and early rollback, and allowed reuse only after the last reader retired. All native, compact and rollback outputs matched exactly, and all tracked allocations retired. The diagnostic observed 28,300,800 allocator-live bytes for the compact arm and 14,776,832 for the native control. The compact arm held both its source cells and eight reconstructed native slots. The later full-bank trial used real payloads for every record.

A CPU preflight scheduled all 10,240 real descriptors in 1,280 eight-record upload windows and rejected the incomplete spool before allocation. At 24 GiB and 128K with the INT8 head, FP8 KV and 4,096-row prefill, the stock planner admits 9,774 native expert slots. The existing resident prefill kernel requires 256 valid native addresses in each layer and one fixed-stride arena. A reconstruction path needs to bind the active slots one wave at a time and retain each through its down projection. One archived 3,964-row layer used 242 experts across 31 such waves. The CPU replay preserved each pair's storage location, its MMA or scalar tile class, and the final combine order. This qualifies dispatch geometry. With every wave full, the modeled 128K bound is 1.134 TB of compact reads and reconstruction writes before projection. A split code and scale view would write at most 64.4 GB of reconstructed scales at that same bound. The device comparisons below measure the cost of these two layouts.

The private prefill wave kernel compiled for SM120a. A layer-only input generator reused 12 verified compact cells and encoded the missing 230 cells from their exact EDRL source offsets. An independent CPU check verified all 242 records against their native bytes. The complete layer subset occupies 408,674,304 bytes. The device test also needs the complete 3,964-row BF16 input, of which the archive retained 301 rows. The guarded capture matched all 301 known rows, matched the recorded route spans, and supplied all 3,964 BF16 input rows. It completed in 39.453 seconds with at least 7,819 MiB free. The guarded layer comparison processed all 31 waves and 31,712 token-expert pairs using eight native reconstruction loans. Native, compact, and native rollback matched both raw pair and final BF16 hashes. The packed arm also refused a stale lane, and all arms left zero tracked device allocations at exit. The 4.972-second guard covers this layer diagnostic. The subsequent full-bank measurements include admission and serving.

A separate split-plane prefill probe stages unchanged compact codes and global scales beside 196,608 bytes of decoded E4M3 scales per expert. CPU checks bound three verified compact records to 53 archived operands spanning scalar execution, paired MMA and an MMA tail. The eight scale loans require 1,572,864 bytes in the layout model, compared with 14,188,544 bytes for eight native-stride loans. Each direct record removes 1,576,960 bytes of unchanged reconstruction copies in each direction, keeps the two scale-decode launches, and adds a checked binding launch. The guarded native, split-plane, and native rollback runs matched the activated BF16 intermediates and raw down output on all 53 sampled operands. Wrong owner, short cell, and failed decode were refused, and the downstream retirement released all tracked allocations. The guard completed in 1.532 seconds for the three-expert fixture. The full-layer timing then replayed the same 31 waves with six interleaved CUDA graph samples per arm. The 3,964 BF16 rows exercised 242 experts and 31,712 pair outputs. Every replay matched the raw projection and final ordered combine digests. Both source banks were already resident. The bracket covers wave preparation, binding, gate/up, down quantization and down projection. Common input quantization, ordered combine, upload and hashes ran outside the bracket.

| Record access | Median full-layer graph (ms) | Copy or decode in separately instrumented waves (ms) |
|---|---:|---:|
| Native contiguous | 2.640 | 0.021 |
| Reconstruct native records | 5.048 | 2.489 |
| Use split code and decoded scale planes | 3.837 | 1.308 |

Split planes avoided 381,624,320 bytes of unchanged reconstruction copies across the waves and still decoded 47,579,136 bytes of scales. Eight scale loans occupy 1,572,864 bytes versus 14,188,544 bytes of native reconstruction loans before view metadata. Split planes reduced operator time by 24% versus full reconstruction and took 45% longer than native. The timed operator holds both banks and both loan sets. Keep native where it fits. A separate serving trial must verify an actual admission gain and measure the full request at that boundary.

A CPU replay of the planner at `c8b05cfb` ran 38 cap points with the 128K context, FP8 KV and fixed 4,096-row prefill. At 24 GiB, the stock planner admitted 9,774 native expert slots with the INT8 head and 9,488 with BF16. The full native static plan with the INT8 head first admitted at 26,595,952,448 bytes, or 25,364 MiB rounded up. One byte below that threshold fit all 10,240 slots and failed the static route charge.

The compact ledger independently verified all 10,240 descriptors. It keeps the stock overhead and route charge, then accounts for two compact pools, directory and scale lengths, wave metadata, the live checked view, and eight loans. Under 2 MiB allocation rounding, the INT8-head split-plane model starts at 24,536 MiB with 40.12 MiB left at 24 GiB. Full reconstruction starts at 24,548 MiB and leaves 28.12 MiB at 24 GiB. The BF16-head split-plane model is still 443.93 MiB short at that cap. The stock decisions come from the planner. The compact figures are modeled from the known geometry and measured loan size. These figures motivated the subsequent 24 GiB comparison with the INT8 head against ordinary fallback.

The full compact bank contains all 10,240 lossless records in 17,289,363,456 bytes, including header, directory and per-cell certificates. The bounded writer validated and decoded every record before publication. A separate read of the published file checked the original EDRL byte for byte and sealed the whole-file digest. A private CPU startup adapter exercised the current publication callbacks and checked both physical pools, the one-byte-short device and host bounds, and the final body and table retirement gates. Seven bodies came from real certified records in the mock copy backend. The other complete-publication callbacks were synthetic. The rollback exercise returned all compact claims before the native fallback claimed resources. A guarded CUDA witness then staged seven real packed records across both physical pools. It published the directory after copy retirement and resolved and read back all seven complete bodies. A separate cancellation case retired its accepted copy, released all compact resources, and reproduced the original native fallback record. A separate full-bank run retired all 10,240 body copies and published the typed directory on the GPU. It matched seven complete body readbacks across both pools and returned the device and pinned allocation counters to zero. The 17,288,704,000 bytes of body payload took 17.889 s to read, verify and copy. The full guard took 18.209 s. The device request charged 17,293,238,528 bytes, and the allocator reported a free-memory reduction of 17,295,212,544 bytes. This qualifies standalone publication. The integrated 24 GiB trials below add the model, state and operator workspace to this placement.

The 24 GiB native fallback reached the expected 9,774 slots with the INT8 head, FP8 KV, and fixed 4,096-row prefill. It completed the 128,000 + 64 request under a 68.077 s guard and retired all tracked resources. It moved 16,060 expert records totaling 28,483,502,080 bytes with zero transfer failures. The first 58 outputs matched the archived continuation. Output 59 changed from ID 1,754 to 799, and the verifier refused parity. Preserve that result as a fallback quality observation. The resident follow-up keeps the head, input, and chunk geometry fixed and gives the native route enough memory for all 10,240 slots. Its first scratch run stopped before inference on a private GDN recording assertion inherited from a benchmark overlay. The clean rerun used an independently byte-checked export of the unmodified integration source. At 26 GiB it kept all 10,240 native expert slots with zero expert movement, a 16.850 s request and 116.68 decode tokens/s. It reproduced all 64 IDs from the earlier 24 GiB run, including the first change at output 59. That mismatch occurs with full residency too. The matched BF16 head control held the 26 GiB placement, FP8 KV and every request quantum fixed. This arm completed in 16.452 s with 116.51 decode tokens/s under a 56.211 s guard and reproduced the entire archived continuation. The INT8 comparator provides the same-head baseline for compact residency tests. Its archived quality failure still applies.

A private one-row decode operator held the layer-zero route fixed at eight experts from a held-out multilingual capture. On a single stream with rotating expert weights, native and split-plane graph medians were 27.137 and 37.356 µs per route. Split planes added 10.219 µs, including two scale reconstructions and checked binding. Both activation packs, rounded SwiGLU, raw and weighted down rows, and the final ordered BF16 combine matched. The separate unpack diagnostic took 8.032 µs. Keep native at full residency. These are operator costs at the tested layer and route. A subsequent guarded two-pool consumer used the actual publisher directory and the original physical offsets with bounded pool prefixes. It matched native pair outputs and ordered combine across 31 prefill waves and both singleton DP4A and scalar modes. It passed eight refusal and 41 event retirement checks with zero tracked allocation delta. The full directory and small physical prefixes qualify the consumer ABI. A same-context Flash probe held the full native bank at 26 GiB plus a private 272 MiB device and 2 MiB pinned charge. It authenticated a record from the live native address table, uploaded ten compact cells at their original two-pool offsets, and ran the frozen 53-row prefill and eight-pick singleton through the Flash owner lane. The prefill pairs, singleton pairs, and ordered BF16 output matched the independent native references. The probe retired the accepted readback prefix after an injected refusal, released the compact claims, and reproduced the eight archived IDs on the ordinary native 32K graph. The guarded load lasted 49.160 s and returned tracked device memory to baseline. A separate complete layer-zero overlay then consumed real device picks in seven ordinary singleton decode steps. It admitted all 256 compact layer-zero records with a 436,207,616-byte device charge and one 2 MiB pinned loan. Prefill and the other 39 layers retained the native bank. The request reproduced all eight archived IDs with zero expert transfers under a 61.313 s guard. Same-binary native rollback matched the 15 request quanta and all eight IDs with zero compact dispatches or compact allocation under a 46.659 s guard. This validates singleton graph routing and rollback for one layer. A separate 3,964-row layer-zero prefill used its live router output to dispatch all 31 compact waves through the engine's existing ordered finish. It reproduced the eight archived IDs and zero expert transfers under a 46.968 s guard. Same-binary native rollback reproduced those IDs and all eight quanta with zero compact waves under a 44.333 s guard. Both kept the other layers native and returned tracked device allocations to baseline. The two witnesses qualify prefill and singleton on one layer. A separate 24 GiB startup run on the 128K FP8 and INT8-head geometry replaced the native bank allocation, staged all 10,240 certified compact records and read back seven payload samples through the published directory. It held zero native slots. The actual combined expert and auxiliary charge was 17,293,238,528 bytes, and the plan left 42,072,256 bytes after reserving the future sequence workspace. The stock startup control admitted 9,774 native slots at the same cap. Both returned tracked device allocation to baseline. The compact load was guarded for 54.129 s, including cleanup. This qualifies replacement startup.

A separate private Flash run completed the 128,000 + 64 request at the 24 GiB cap with all 10,240 compact records, FP8 KV, a fixed 4,096-row prefill workspace, and the INT8 head. It executed 1,280 compact prefill layer dispatches over 37,867 waves and 2,520 compact singleton layer dispatches. No native slot or expert transfer was recorded. Same-binary rollback at 26 GiB used all 10,240 native slots. Both runs matched all 64 archived IDs for this INT8 head, retired all 95 request quanta, and returned tracked device allocation to baseline.

| Fully resident arm | GPU cap (GiB) | Time to first token (s) | Request (s) | Decode (tokens/s) | Startup and cleanup guard (s) |
|---|---:|---:|---:|---:|---:|
| Compact | 24 | 19.005 | 19.547 | 116.19 | 76.065 |
| Native rollback | 26 | 15.715 | 16.906 | 52.92 | 62.010 |

The earlier full-resident native run measured 116.68 decode tokens/s on the same input geometry. The single-order rollback timing therefore leaves decode attribution open. Compact residency crossed the measured 24 GiB boundary and prefill took 3.290 s longer than in the same-binary native control. Keep native where it fits. Two orders of a same-binary comparison tested both layouts at the 24 GiB cap. Each fresh process ran the same 128,000 + 64 request with FP8 KV, the INT8 head and a 4,096-row workspace. All four runs matched all 64 archived INT8 IDs and returned tracked allocations to baseline. Native had 9,774 slots and executed 16,024 and 16,005 transfers, totaling 28,419,653,632 and 28,385,955,840 bytes. It retired 6,250 and 6,231 evictions. Compact kept all 10,240 records resident with zero transfers and evictions.

| Process order and arm | Startup (s) | Time to first token (s) | Request (s) | Decode (tokens/s) | Startup and cleanup guard (s) |
|---|---:|---:|---:|---:|---:|
| Native first | 40.854 | 29.036 | 31.645 | 24.15 | 72.802 |
| Compact second | 63.411 | 19.022 | 19.655 | 99.59 | 83.374 |
| Compact first | 68.229 | 19.164 | 19.713 | 114.81 | 88.244 |
| Native second | 38.580 | 33.315 | 36.664 | 18.81 | 75.689 |

Compact reduced request latency by 37.89% and 46.23%. Startup through cleanup took 10.572 and 12.555 s longer for the compact process. All runs retained the ordinary operating system page cache. A separate same-runtime benchmark issued the same 128K request twice per process at 24 GiB. All eight requests matched all 64 INT8 IDs with zero prefix hits, and all four processes cleaned up below 107 s. The native warm request still transferred and evicted 6,654 or 6,625 records. Compact moved zero expert records at every request.

| Process order and arm | Startup (s) | First request (s) | Second request (s) | Launch through second completion (s) |
|---|---:|---:|---:|---:|
| Native first | 40.063 | 33.740 | 31.566 | 105.373 |
| Compact second | 64.522 | 20.852 | 20.494 | 105.872 |
| Compact first | 61.223 | 19.544 | 18.517 | 99.288 |
| Native second | 40.404 | 31.850 | 32.561 | 104.819 |

Compact reduced request time in both orders. Launch through second completion changed by +0.499 and −5.530 s, so two requests did not consistently repay startup on this fixture.

A private startup adapter then opened the source-bound compact bank, checked all 10,240 bodies, and published them in 1,280 batches with 1,289 confirmed markers including directory and sample operations. It bound the reader to the opened source and compact file and requires externally supplied source and compact-header hashes. At the 24 GiB planner cap it admitted zero native slots, completed the 128,000 + 64 request with all archived same-head INT8 IDs, and made zero expert transfers or evictions. Startup took 60.188 s, the request 20.000 s, and decode ran at 65.77 tokens/s. The guarded process ended cleanly in 80.506 s with at least 7,725 MiB free. This single compact run verifies the reader in the private runtime. The later [installed runtime](#installed-qwen4-runtime) tested a separate companion with index-based compatibility and ordinary admission.

The 25 GiB CPU qualification uses the default BF16 head, FP8 KV, and fixed 4,096-row prefill at 128K. The same private binary admitted the complete compact bank with a 26,243,686,208-byte budget including the 8 MiB module allowance, leaving 599,859,392 bytes. Its stock native arm selected 10,093 partial-bank expert slots. Full native static admission needs 27,103,518,528 bytes. The accounting controls refused a one-byte-short budget, and both launch configurations passed validation against the archived BF16 fixture. Both guarded device arms reproduced all 64 archived BF16 IDs, exact quantum geometry, and the length finish. The compact arm published all 10,240 records through 1,289 confirmed markers, with zero native slots or expert transfers. The stock arm admitted 10,093 native slots, transferred 10,436 records, and evicted 343. Both retired all tracked allocations.

| 25 GiB BF16 process order and arm | Startup (s) | Request (s) | Decode (tokens/s) | Startup through cleanup (s) |
| --- | ---: | ---: | ---: | ---: |
| Native first | 38.108 | 31.569 | 23.57 | 69.817 |
| Compact second | 58.406 | 19.846 | 102.51 | 78.401 |
| Compact first | 63.711 | 19.564 | 106.44 | 83.406 |
| Native second | 40.539 | 30.623 | 24.01 | 71.309 |

The two process orders reduced request latency by 37.14% and 36.11%. Startup and cleanup together left the single-request compact processes 8.584 and 12.097 s slower. These gains apply to the constrained native fallback at this placement. A two-request comparison used the same compact and native plans, retained the bank between requests, and disabled prefix reuse. All eight requests matched the 64 archived BF16 output IDs and exact prefill and decode partitions. Every process completed normal cleanup with zero tracked device bytes left.

| 25 GiB BF16 process order and arm | Startup (s) | First request (s) | Second request (s) | Startup through cleanup (s) |
| --- | ---: | ---: | ---: | ---: |
| Native first | 39.482 | 30.618 | 31.819 | 102.086 |
| Compact second | 62.909 | 19.322 | 18.269 | 100.630 |
| Compact first | 52.998 | 19.707 | 18.705 | 91.550 |
| Native second | 40.069 | 31.044 | 27.756 | 99.009 |

The second native request transferred 399 or 401 expert records, down from 10,436 or 10,437 on the first. Compact transferred zero in both requests. With two requests, compact repaid its startup cost in both orders, by 1.457 and 7.459 s through cleanup. Compact startup differed by 9.912 s between orders. The test covers a constrained private runtime and one 128K workload.

Time from shell readiness to serving readiness was 21.325 and 27.485 s with compact, versus 3.361 and 3.988 s with native. The compact interval includes binding and publication along with sequence construction. A separate batched DMA calibration projects about 0.687 s for the full compact payload under its own synchronization path. A guarded 25 GiB BF16 run then measured 22.571 s of compact publication within 60.752 s to readiness. The loader read 17,288,704,000 payload bytes into pinned buffers in 13.493 s, spent 7.017 s on SHA-256 and 0.677 s on CRC, and spent 0.052 s enqueueing copies. The interval from enqueue return to the confirmed callback occupied 0.724 s, and callback to caller wake occupied 0.317 s. Together, reads and certificate checks accounted for 21.186 s, or 93.9% of publication. The read interval includes host file-access time. The callback interval includes driver and host scheduling. All 1,289 markers, the original 64 output IDs and final reader retirement passed. With the measured interval lengths held fixed, overlapping read and certificate work with confirmation and wakeup could hide at most 1.041 s. A private comparison now overlaps sequential file-order reads with certificate checks within each batch. The checker borrows completed slices from the existing eight staging loans. Both arms validate the same 10,240 body CRCs and SHA-256 digests, confirm the same upload markers, and reproduce all 64 archived output IDs. Both charge the same 18 MiB pinned and 7.25 MiB pageable budget for publication.

| Process order and arm | Preparation (s) | Read/check overlap (s) | Bank publication (s) | Readiness (s) | Startup through cleanup (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial first | 21.099 | 0.000 | 22.439 | 59.809 | 79.337 |
| Worker second | 16.287 | 7.434 | 17.799 | 63.304 | 85.186 |
| Worker first | 14.873 | 6.745 | 16.226 | 56.624 | 76.735 |
| Serial second | 15.880 | 0.000 | 17.239 | 54.057 | 74.418 |

The checker reduced publication by 4.640 and 1.013 s and time from shell readiness to serving readiness by 3.884 and 0.850 s. The worker processes spent 7.378 and 3.418 s longer before shell readiness, outside the checker stage. All four processes produced 37 byte-identical driver-cache files from empty per-process caches. Total readiness took 3.495 and 2.567 s longer in the worker runs. Retain the checker as a publication-stage candidate. These runs do not establish an end-to-end startup improvement.

The timed compact consumer handles 4,096-row chunks, an optional 1,024-row tail, and singleton decode. A separate CPU graph qualification routed prompt chunks from 17 through 4,096 rows through the existing compact consumer, including the canonical 3,964-token prompt, and refused 1–16-row prompt chunks before execution. The 25 GiB planner ledger projects an automatic width of 6,656 rows with 28,221,632 bytes remaining. The private runner still uses fixed 4,096-row chunks. A subsequent guarded pair ran the canonical 3,964-token prompt at the same 25 GiB cap with 128K capacity, BF16 head, and FP8 KV. Both arms reproduced the same 128 archived output IDs and retired cleanly. Compact ran all 40 prefill layers over 1,190 compact waves and all 5,080 singleton decode layer dispatches with zero expert transfers. The native partial bank moved 9,466 records without eviction.

In that process order, request time was 7.772 s native and 1.682 s compact. Startup through cleanup was 46.903 s native and 63.611 s compact. This single order qualifies the ordinary wide prompt and describes its timing. A further private CPU control routed the one- and sixteen-row prompt buckets through the existing compact prefill graph. It preserved the prompt partition and kept scored singleton decode on its separate static path. The guarded device pair matched native and compact output IDs and all eight full BF16 score-row hashes for 4,096+8, 4,096+1, and two one-token prompts separated by reset. Each process used the normal Flash owner with host greedy selection and BF16 head. The compact arm published the full bank, completed 240 prefill and 160 decode layer dispatches, and moved zero experts during the requests. Native moved 9,424 records. Both retired cleanly. These private timings cover the sampled shapes. The [installed runtime](#installed-qwen4-runtime) includes publication before readiness.

A separate CPU read screen used 31 physically ordered, eight-record batches from both pools, totaling 419,311,616 bytes per pass. One positioned vector call per batch replaced eight single-record calls while preserving the same CRC and SHA checks. Warm buffered reads performed no physical storage reads and saved an estimated 0.133 s when scaled to the complete bank. In a separate direct-I/O comparison with equal measured physical bytes, the whole-bank estimate was 2.566 s faster. The cold buffered control found too few fully nonresident ranges and stopped without evicting shared pages. Keep the buffered reader. A separate release-profile test of the integrated reader overlapped buffered reads with the unchanged CRC and SHA checks across 96 real batches, with equal buffers and zero physical reads in all four timed passes. The checker saved an estimated 0.569–0.584 s when scaled to the full bank, below its one-second investigation threshold. Keep the serial publisher.

A cold CPU screen wrote four independent 419,311,616-byte certified samples to ext4 using direct writes. All samples had zero resident Linux page-cache pages before reading. Both policies read the same number of physical bytes and verified the same record CRCs and SHA digests. Buffered single-body reads took 204.972–213.747 ms. Direct vectors reading eight bodies per submission took 62.111–64.279 ms. Measured read and certificate time scales to a 5.620–5.710 s whole-bank saving. The comparison changes both I/O policy and batching. Its fresh sample files have their own allocation layout. Both integrated serving orders used the actual bank and the same binary at 24 GiB and 32K. Direct vectors passed the held file's alignment checks with actual CUDA-pinned loans. All four processes matched all 128 archived outputs, moved zero experts during serving and confirmed final reader retirement.

| Process order and publisher | Physical reads (GB) | Body read (s) | Certificate checks (s) | Publication (s) | Runtime ready (s) | Launch through cleanup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Buffered scalar first | 15.972 | 6.957 | 6.865 | 14.859 | 52.476 | 57.751 |
| Direct vectored second | 17.289 | 2.616 | 7.429 | 10.941 | 48.169 | 53.458 |
| Direct vectored first | 17.289 | 2.620 | 7.437 | 11.006 | 48.564 | 53.928 |
| Buffered scalar second | 17.181 | 8.019 | 6.875 | 15.885 | 50.908 | 56.263 |

Direct saved 3.918–4.879 s in publication and 2.334–4.293 s through cleanup. The body read path changes I/O policy and submission width together. Both buffered arms fetched most of the bank from storage. All request times fell between 5.159 and 5.244 s. Keep the direct-vector candidate for this measured storage-backed startup profile.

A full-bank page-cache census after the comparison found 51.08% of the 4,220,875 body pages resident. The seven-body sample reported 73.79% on the same snapshot. Two read-inaccessible mapping queries took 87 and 94 ms and returned the same whole-bank count. The initial mapping accounted for 45,056 process storage bytes, and both residency queries recorded zero additional storage reads. Keep the seven-body observation as sample telemetry. An automatic I/O selector needs coverage representative of the full bank.

The same-binary direct and buffered publisher comparison was extended to the 25 GiB / 128K profile with a BF16 head and FP8 KV. The real planner admitted 6,656 automatic prefill rows, 26,815,323,968 device bytes and zero native expert slots. Twelve CPU checks and the independent 64-output BF16 reference passed verification. The first buffered process matched all 64 archived IDs in 20 prefill chunks and 63 singleton steps. It ran 800 prefill and 2,520 singleton layer calls, with zero native expert transfers and confirmed final-reader retirement. Buffered publication read 17,288,445,952 bytes from storage and took 15.286 s. Runtime readiness took 51.221 s and startup through cleanup took 68.358 s. The first matched direct process also verified all 64 IDs and the same route counts, placement and final-reader retirement. Direct publication took 10.949 s, runtime readiness took 48.361 s, and startup through cleanup took 65.623 s. Core construction rose from 28.304 to 29.130 s, and fixed allocation and upload together rose from 4.069 to 4.768 s. These phases reduced the net readiness gain. Serving request time was 17.146 s direct and 17.011 s buffered. Direct fetched 17,288,704,000 bytes physically. Both arms observed 63 of 2,904 sample pages resident before publication. In reverse order, direct and buffered publication took 11.026 and 15.160 s, readiness took 46.554 and 48.394 s, and startup through cleanup took 63.887 and 65.198 s. All four processes matched the same 64 output IDs and route work. Start-of-publication samples saw 63 of 2,904 pages resident in every arm. Direct saved 4.134–4.337 s in publication and 1.311–2.735 s through cleanup. Direct serving requests took 0.135 and 0.537 s longer in the two orders. Keep direct vectors for this storage-backed profile. A batch-level census on the same bank generation 223 s after the buffered process ended found 1,279 of 1,280 publication batches fully cold and 63 pages resident in the remaining batch. The query and mapping took 63.6 ms. The initial mapping accounted for 73,728 storage bytes and the residency query accounted for zero. The media bytes absent at that snapshot equal those read by the buffered process. The snapshot does not establish cache occupancy at the later direct launch.

A private compact fallback path classifies direct-I/O capability refusals separately from identity, layout and certificate errors. It can switch to buffered reads on the same verified held file before the first transfer. After a partial first read it rereads and rechecks all eight loans. Eight deterministic Rust checks and a full engine type check passed. An injected first-read refusal exercised the buffered fallback before the first device copy in the 24 GiB / 32K serving process. It matched all 128 archived outputs with zero expert transfers during serving, confirmed the final reader, and released every tracked allocation. An injected refusal at direct open passed the same checks and exercised the other entry to buffered fallback. These probes preserve the admitted compact bank and leave automatic cache policy open.

A standalone CPU screen linked the exact direct reader, certificate checker and two-worker tests to the pinned donor libraries. Each pass read the same 432,975,872 bytes from 32 certified batches. The caller and one persistent worker checked disjoint loans only after each read returned. Both workers settled before the next read, including the rejected-certificate cases. Serial to two-worker certificate times fell from 177.787 to 94.043 ms and from 175.272 to 89.272 ms. Total read-and-check time fell from 259.964 to 181.678 ms and from 254.874 to 168.038 ms. Both same-binary 128K direct-read orders matched all 64 archived IDs, route counts, zero expert transfers and final-reader retirement. Each process read 17,288,704,000 physical bytes and certified all 1,280 batches. Both two-worker processes completed all 1,280 paired checks.

| Process order | Certificate check, serial → two workers (s) | Publication (s) | Ready (s) | Startup through cleanup (s) |
| --- | ---: | ---: | ---: | ---: |
| Serial first | 7.419 → 4.235 | 10.980 → 7.806 | 46.205 → 43.360 | 63.281 → 60.496 |
| Two workers first | 7.419 → 4.321 | 10.945 → 7.922 | 47.262 → 45.512 | 64.103 → 62.825 |

Certificate checks took 41.76–42.91% less time and publication took 27.63–28.91% less time. Readiness improved by 1.750–2.845 s and startup through cleanup by 1.278–2.784 s. The request itself took 16.961 → 17.008 s and 16.713 → 17.191 s. Keep two workers for storage-backed publication at this profile.

A separate optimized CPU comparison warmed the same 32 batches before running both arm orders within one process. Every subsequent buffered arm read zero storage bytes. Each direct arm read all 432,975,872 bytes. Buffered preparation took 201.867–202.529 ms with serial verification and 116.543–122.352 ms with two workers. Direct took 265.138–271.889 ms and 182.278–194.329 ms respectively. Buffered won with the checker held fixed and the two-worker checker won within each read policy. Keep buffered for the measured fully cached batches. A private serving candidate built with a whole-bank residency query before its first body read. It checks the held file on both sides of a read-inaccessible mapping, records residency across all 4,220,875 body pages, and measures query time and storage bytes separately. The planned warm comparison records warmup and serving setup separately within one grant. The first integrated direct control read the full bank in 6.186 s before launching. At publication, only 3,210,315 of 4,220,875 body pages were resident, or 76.06%. The direct read still fetched 17,288,802,304 physical bytes. It matched all 64 outputs and retired cleanly. The full-residency gate refused the arm, so the warm comparison stopped. A separate CPU-only grant confirmed all 4,220,875 body pages resident immediately after the same warmer. A second guarded buffered run measured the handoff in one lease. It started with 63 resident pages and found 2,514,150 resident immediately after a 6.178 s full-bank read. The missing 1,706,725 pages match the warmer's cgroup reclaim counter increase. At publication, 2,434,368 pages remained, and the body read fetched 8,648,343,552 physical bytes. It matched all 64 IDs, published in 10.317 s and retired cleanly. The recorded cache state is mixed. Both external and in-process census queries recorded zero physical reads. Keep the proven storage-backed direct path while the fully cached serving comparison remains open. A CPU-only whole-bank run stopped before timing with 4,055,824 of 4,220,875 body pages resident after one sequential warm read. The no-touch census was exact and no policy arm started. A second CPU run started with 1,282,279 resident pages and reached 3,805,014 after warming. Its 415,861 missing pages exceeded the 1 GiB refill cap, so it stopped before refill or timing. A passive census of 12 smaller eight-record windows found every page absent and ran no comparison.

A controlled CPU run warmed each initially cold window through a separate buffered reader, with 81,108,992 logical bytes across all 12 windows. Direct and buffered timed arms began with identical page bitmaps in every pair. Each arm certified all eight records per window with CRC-32 and SHA-256. This was one fixed direct-then-buffered order with four windows per residency level.

| Starting residency | Direct median read and verify | Buffered median read and verify | Direct physical reads | Buffered physical reads |
| --- | ---: | ---: | ---: | ---: |
| 25% | 5.532 ms | 8.777 ms | 54.00 MB | 41.53 MB |
| 50% | 5.596 ms | 7.902 ms | 54.00 MB | 28.03 MB |
| About 75% | 5.504 ms | 5.979 ms | 54.15 MB | 14.56 MB |

Direct finished sooner in 10 of 12 windows, while buffered read fewer storage bytes in all 12. Timing excludes the controlled warmup. Keep the verified storage-backed direct and fully cached CPU buffered choices.

A follow-up used 20 independent short-pool windows in ten blocks and balanced the two read orders, relative file offset and warming order. All blocks qualified with exact prescribed bitmaps. Both policies checked the full record strides and certificates. Direct finished sooner in nine blocks. It read 135.00 MB from storage versus 73.46 MB for buffered. The descriptive fit estimated direct read and verification savings of 3.690, 1.434 and 1.053 ms at 25%, 50% and 75% residency. Putting direct first shifted the measured difference toward buffered by 1.912 ms across those blocks. The fit has four residual degrees of freedom. Use the measured short windows to prioritize direct on storage-backed starts.

A private sparse observer sampled the contiguous publisher. It selected 16 of 1,280 natural batches and recorded no-touch residency, process storage-read deltas, and the existing read and certificate clocks. The off/on command and receipt checks passed on the CPU. The observer-off direct run matched all 64 archived IDs and retired cleanly. Publication took 7.857 s, with 2.647 s in reads and 4.253 s in certificates. Its seven sample bodies held 31 of 2,904 pages at both endpoints. The same executable with sparse observation matched the archived output, placement, dispatch counts, and clean retirement. Both runs sampled 31 of 2,904 resident pages across seven bodies at both endpoints. All 16 sparse samples qualified. The first began with 31 resident pages and the other 15 began with zero. Every sampled direct read fetched its full batch from storage. The scoped observer work totaled 1.700 ms, including 1.055 ms for the residency queries. Publication took 8.747 s with the observer, and readiness took 47.465 s versus 44.800 s with it off. The single natural run order leaves the 0.890 s publication difference unattributed.

The same build then ran sparse buffered publication under its natural cache state. It matched all 64 IDs, dispatch counts and clean retirement. Direct and buffered started with 31 of 2,904 pages resident across the seven sampled bodies. Body reads took 3.325 s direct and 6.518 s buffered. Publication took 8.747 and 11.579 s, and startup to readiness took 47.465 and 50.537 s. Process storage reads were 17,288,785,920 and 17,288,663,040 bytes. At the closing census, direct still had 31 sampled pages resident and buffered had 2,523. Of 16 sparse batches, only the first had the same resident page count in both runs. Buffered read-ahead affected the process byte deltas. Retain direct for storage-backed publication. This natural ordering leaves the matched whole-bank warm crossover open.

A whole-bank CPU control set a 24 GiB host ceiling and counted resident pages without reading their contents. Warming all 17,288,704,000 body bytes took 10.433 s and read 12,335,702,016 bytes from storage. The resident count rose from 1,282,279 to 3,805,014 of 4,220,875 pages. The remaining 415,861 pages exceeded the 1 GiB refill limit, so neither timing arm ran. A complete sequential read alone cannot establish a fully cached starting point.

A private CPU planner used the existing workspace-growth arithmetic after charging full compact residency, with zero native slots. It admitted 6,656 prefill rows at 25 GiB and 128K, leaving 28,221,632 device bytes, and 6,912 rows at 24 GiB and 32K, leaving 29,778,112 bytes. Both plans charge 37,126,144 additional pinned bytes for staging and workspace. The CPU checks covered all 32 page boundaries, explicit widths, and a one-byte-short budget. A private executable applies the compact charge before workspace growth and passed CPU launch validation for the explicit and automatic widths. On-device comparisons matched each automatic width to the same explicit partition on the long prompt and on 4,096+8 and repeated singleton controls.

| Device cap and context | Long prompt rows | Automatic and explicit rows per chunk | Sampled peak VRAM (MiB) | Minimum free VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: |
| 24 GiB / 32K | 32,612 | 6,912 | 24,370 | 7,799 |
| 25 GiB / 128K | 128,000 | 6,656 | 25,380 | 6,789 |

All eight full BF16 score-row hashes and greedy IDs matched at each profile. All four arms retired their final compact readers on the compute lane before cleanup, moved zero experts during serving, and freed all tracked device memory. VRAM measurements sample the whole card. These comparisons qualify the automatic admission and partitioning for the two private profiles.

A CUDA witness rebuilt two real records byte for byte and matched the native projection outputs. Cache-hot expert compute took 10.60–10.62 µs using native records and 17.68 µs including compact reconstruction. Reconstruction alone took 7.17–7.18 µs, including 1,576,960 bytes of device copies and 196,608 newly decoded scale bytes. The scale decoder alone took 3.84–3.86 µs. The 1,773,568-byte rebuild buffer and four-byte status are for one active record. This is a two-record operator screen.

A tile-local CUDA variant decoded the same streams to shared memory and reused native dot arithmetic. Both records reproduced the original BF16 projection digests. Malformed dictionary, restart and payload cases set an error and left the affected tile unpublished. The compact path needed no global rebuild buffer. With the same 64-block geometry, the raw-scale control took 14.59–14.61 µs and the compact tile took 17.05–17.30 µs. Native in that run took 10.51–10.62 µs. The raw and compact controls exceeded their 10% and 15% overhead limits. Keep the native path. This tile-local reconstruction arm did not test grouped serving. The full-bank device comparisons above use the separate split-plane compact path.

A private CPU reader reconstructed the layout directly from opened source and bank descriptors. All 10,240 ordered entries matched the serving plan, directory, proof and certificates, with 9,841 low-stride and 399 high-stride slots. It reconstructed seven sampled bodies byte for byte and refused incorrect source, malformed metadata, overlapping owners and replaced paths. The current bank header binds the compact plan and certificates. The original source index digest and trusted compact header digest remain external, and the reader did not repeat full-body verification. The subsequent private serving loader held both opened generations and validated every body before publication.

A private CPU proof admitted independent synthetic copies using detached whole-content approvals for both files. It refused same-length body changes outside the approved metadata, pathname replacement, candidate-supplied approvals, and a mismatched active source descriptor. The bounded real-file test reconstructed all 10,240 linked expert owners and checked four certified bodies. Applying that proof to a relocated real pair requires scanning 61,595,342,171 bytes through one reusable 1 MiB buffer before device admission. The real-file test stops before that complete scan. The timed startup experiments use the already approved local generations. A subsequent portable CPU seam authenticated all 659,456 metadata bytes against a detached approval and left the compact body reads to the existing certified publisher. Nine focused checks passed, including copied files, stale descriptors and changed bodies. The exact implementation still scans all 44.3 GB of native data before admission and needs a trusted production approval provider. A CPU screen over 96 MiB of distinct native pages projects 20.86–22.44 s for the full scan at observed fully resident rates. Its single fully nonresident sample projects 39.23 s. The measured direct publisher had improved readiness by 1.84–2.86 s. The projected scan cost exceeds that gain. The current model file did not support the read-only fs-verity query. That proof applies to the private whole-content approval design.

For product qualification, the operator selects compatible files. The converter records the source layout and expert mappings for comparison with the open model index. The engine holds both files for the run and trusts their contents. This avoids the additional full-file scan and a separate approval procedure. Structural checks cover layout compatibility. They cannot establish that arbitrary payloads came from the same checkpoint.

#### Optional expert companion

The new converter produced a 17,289,363,456-byte companion from the full native artifact. Keeping the original model requires that much additional disk space. The two pools contain 9,841 records of 1,687,552 bytes and 399 records of 1,708,032 bytes. Their 17,288,704,000 bytes plus 659,456 bytes of metadata account for the entire file.

An independent offline comparison inverted all 10,240 records and recovered both scale planes per record. All 20,480 planes, the unchanged coefficient bytes, restart counts and padding passed. This is a converter check. The loader reads the existing source index. The companion's 44,293,150,208-byte source extent matched the native header, which excludes the appended tokenizer section and footer. The original file itself is 44,305,978,715 bytes.

A separate GPU check used eight layer-zero experts split across two resized pools. It reconstructed all 1,572,864 native scale bytes and rejected an incorrect directory extent. This direct kernel check bypassed the serving launcher. The installed-runtime checks below exercise the model path.

The [revised host planner](execution.md#sizing-a-demand-filled-expert-cache) also checked both compact cases with the actual index, ample host headroom and a single 64 MiB upload ring. The ring is reused for fixed weights. Neither case reserves a duplicate expert cache in RAM. The optional prompt checkpoint is a separate allocation.

| Device cap and context | Rows | Host bytes | Device bytes left | Device bytes for a checkpoint |
| --- | ---: | ---: | ---: | ---: |
| 24 GiB at 32K | 6,912 | 1,158,928,400 | 29,954,400 | 144,162,816 |
| 25 GiB at 128K | 6,656 | 1,157,639,184 | 28,275,040 | 141,213,696 |

Neither maximum-width placement has room for that checkpoint at the stated cap. The corrected host totals include the 2 MiB directory, persistent readbacks, KV table staging and 16,793,600 bytes for extra retained buffer classes. The pinned portions are 1,121,907,720 and 1,121,989,640 bytes respectively.

**Space-time framing.** Reducing prefill by 512 rows frees 114,327,552 bytes of workspace and cuts the [single-tenant checkpoint](execution.md#single-tenant-prompt-reuse) by 5,898,240 bytes. Each 256-row reduction saves one FP8 KV and index allocation increment. A single increment leaves the checkpoint short by more than 50 MiB in both profiles. The server checks confirmed these allocations for [32K](execution.md#prompt-reuse-with-a-compact-bank) and [128K](execution.md#restoring-before-another-full-prefill-chunk) context capacities. The other two checkpoint placements are estimates.

| Compact placement with a checkpoint | Explicit prefill rows | Available device bytes | Checkpoint bytes | Bytes left |
| --- | ---: | ---: | ---: | ---: |
| 24 GiB at 32K | 6,400 | 144,281,952 | 138,264,576 | 6,017,376 |
| 24 GiB at 64K | 4,608 | 166,900,064 | 117,620,736 | 49,279,328 |
| 25 GiB at 128K | 6,144 | 142,602,592 | 135,315,456 | 7,287,136 |
| 26.25 GiB at 256K | 5,376 | 146,157,920 | 126,468,096 | 19,689,824 |

These projections use the real model index and include the 700 MiB GPU reserve and the compact directory and scratch allocations. The checkpoint uses 64,536,576 device bytes plus 11,520 per saved row at these page boundaries. At 64K the starting width was 5,120 rows. At 256K the estimated maximum was 5,888, one 256-row page above the explicit retrieval run. The 64K and 256K plans with one page removed still fall short by 10,833,568 and 40,423,072 bytes respectively. Narrowing prefill can add chunks to an uncached request.

At **24 GiB / 128K**, combining the [mapped head](#mapped-bf16-head-at-24-gib-and-128k) with a checkpoint needs a narrower cut. At `c8e165ce` the planner selected its automatic 6,400 rows before sizing the checkpoint. Only 28,815,712 device bytes remain for a 138,264,576-byte checkpoint, and checkpoint admission would reject that combination. An explicit 6,144 rows still leaves a 49,335,968-byte shortfall. In the indexed CPU check, `batching.prefill-chunk-tokens: 5888` was the widest 256-row step that fit. The 132,366,336-byte checkpoint left 10,776,928 bytes after the reserve. A 5,632-row cut left 70,889,824 bytes. A [5,905-token edited turn](execution.md#prompt-reuse-with-a-mapped-bf16-head) confirmed the 5,888-row plan on the GPU. These limits assume FP8 KV, a 12 GiB host budget and enough configured checkpoint capacity. The [single-tenant option](execution.md#single-tenant-prompt-reuse) is off by default.

#### Automatic prefill with sharing enabled

A local CPU check at `1b530d22` used the exported Qwen4 index. The planner reserved the requested checkpoint while selecting an automatic prefill width. Previously, startup could use the spare memory for prefill and then refuse the checkpoint. The checked candidate chose the widest supported cut that fit both. The model, routing choice, attention format and context stayed fixed. Numeric prefill settings still have to fit as requested.

| Expert bank and context | Device limit (bytes) | Rows with sharing off | Rows with sharing on | Device bytes free before the chosen checkpoint | Checkpoint device bytes | Bytes left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact, 32K | 25,769,803,776 | 6,912 | 6,400 | 144,281,952 | 138,264,576 | 6,017,376 |
| Compact, 128K | 26,843,545,600 | 6,656 | 6,144 | 142,602,592 | 135,315,456 | 7,287,136 |
| Compact with mapped BF16 head, 128K | 25,769,803,776 | 6,400 | 5,888 | 143,143,264 | 132,366,336 | 10,776,928 |
| Full native with host routing, 32K | 26,485,448,096 | 6,400 | 5,632 | 171,491,328 | 129,417,216 | 42,074,112 |
| Full native with device routing, 32K | 26,485,571,232 | 6,400 | 5,632 | 171,491,328 | 129,417,216 | 42,074,112 |

The checks used FP8 KV and a 4 GiB checkpoint cap with sharing enabled. The two native limits differ by the 123,136 bytes of device routing metadata. These deliberately tight limits check admission. They are independent of physical card capacity. A restored request needs a full first chunk and at least one suffix token. Optional graph replay can use the host memory left after reserving the checkpoint. A separate boundary test at `9c02c65c` kept a 4,608-row cut at the exact combined host cost and selected a smaller cut with one byte less.

**Space-time framing.** Each 256-token page removed from the first cut reduces the checkpoint by 2,949,120 bytes and also shrinks the prefill workspace. At 24 GiB / 128K, keeping 6,400 rows would leave a 109,448,864-byte deficit. Dropping two pages freed 114,327,552 bytes of workspace and reduced the checkpoint by 5,898,240 bytes. The narrower cut also shortens the reusable prefix and can add a chunk on a long prompt.

##### Restoring a prompt at the automatic width

Two RTX 5090 server tests at `9c02c65c` left prefill on `auto` and enabled sharing for one server and model lifetime. The planner chose the predicted widths for both banks. The compact run used a mapped BF16 head at 24 GiB and matched the [earlier explicit setting](execution.md#prompt-reuse-with-a-mapped-bf16-head). The native run used the 26,485,571,232-byte limit above and kept all 10,240 experts on the device. Neither plan reserved host expert slots.

| Bank and context | Cached / prompt tokens | Checkpoint device bytes | Checkpoint host bytes | Total device bytes | Total host bytes | Device bytes left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact, 128K | 5,888 / 5,905 | 132,366,336 | 64,832 | 25,759,026,848 | 2,170,709,328 | 10,776,928 |
| Full native, 32K | 5,632 / 5,649 | 129,417,216 | 43,328 | 26,443,497,120 | 1,180,757,072 | 42,074,112 |

Changing one digit in the final 17 tokens changed the answer from `2` to `3` in each run. The restored and fresh edits agreed through EOS. Live and final usage both credited the full first chunk on the restored edit. Each run recorded three captures, five lookups and two hits, totaling 11,776 tokens restored with the compact bank and 11,264 with native. The independent scope received no credit, and shutdown released all claims.

**Space-time framing.** Reserving the checkpoint while sizing prefill left only the 17-token suffix to recompute in both cases. The different answer on the unedited prompt checks that reuse preserved the edit. The compact run kept the original 12 compiled modules and added 12. All 24 remained byte-identical through the native run. These checks cover admission and response correctness. Startup times are incomparable across these cache states.

#### Installed Qwen4 runtime

A release driver used the reviewed engine at `8edaa2a3` and the verified Linux x86-64 installation. It opened the ordinary model and selected the lossless companion through `model.qwen4-compact-expert-bank`. Both settings used the BF16 head, FP8 KV, automatic prefill, a 12 GiB host limit and a 700 MiB GPU reserve. Speculation, graph capture and prompt reuse were off. The 22 GiB process limit includes file cache and other process costs outside the engine's host plan.

| Device and input + output | Bank | Rows | Kernel load (s) | Ready (s) | First token (s) | Decode (tokens/s) | Request (s) | Start to cleanup (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 GiB, 32,612 + 128 | Compact, cold catalog | 6,912 | 35.61 | 44.756 | 4.191 | 109.67 | 5.349 | 50.228 |
| 24 GiB, 32,612 + 128 | Native rollback, primed | 4,096 | 1.32 | 7.716 | 8.657 | 26.29 | 13.487 | 21.315 |
| 24 GiB, 32,612 + 128 | Compact, primed | 6,912 | 1.50 | 9.497 | 4.123 | 109.66 | 5.281 | 14.879 |
| 25 GiB, 128,000 + 64 | Compact, primed | 6,656 | 1.36 | 11.213 | 17.599 | 107.46 | 18.185 | 29.524 |
| 25 GiB, 128,000 + 64 | Native rollback, primed | 4,096 | 1.54 | 6.919 | 28.920 | 25.74 | 31.368 | 38.404 |

Readiness includes kernel compilation and loading. First token and request are timed from request submission. The compact upload of 17,288,704,000 bytes took 3.49 s before the model became ready. The runtime published all 10,240 records, matched the 128 reference IDs and transferred no additional expert records during the request. Tracked live device bytes rose from 23,273,991,704 to 23,630,528,024 as KV pages filled. The guard sampled at least 7,890 MiB free on the physical card. The process memory peak was 18,557,091,840 bytes. Shutdown confirmed the final reader, closed the memory account with no remaining claims and returned tracked device bytes to zero.

Setting the companion to `off` in the same executable restored the partial native bank, 10,126 slots and host routing. It matched all 128 IDs, loaded 10,012 records during the request (17,756,962,816 bytes) and closed with zero outstanding claims. The minimum sampled GPU free memory was 7,745 MiB. The native host plan included 1,130,689,544 pinned and 21,938,184 pageable bytes.

**Space-time framing.** A complete bank shifts transfers into startup, permits wider prompt chunks and moves routing to the device. The compact request finished 8.138 s sooner, a 60.3% reduction across those changes. Its cold kernel load took 35.61 s. The first run populated 12 installed module cache entries. Rollback reused the same directory with no new entries. Each process had its own CUDA driver cache. The cold and primed startup times reflect different cache conditions.

A later 32K compact process used the same 12 installed modules as native rollback. The module names, sizes, file identities, modification times and hashes stayed unchanged. With a 3.50 s bank upload, readiness took 1.780 s longer than native. The request saved 8.206 s (60.8%) and the full process saved 6.437 s (30.2%). All 128 IDs matched again, with no expert transfers during the request. The process peaked at 18,907,873,280 bytes without hitting its host limit. At least 7,887 MiB remained free on the GPU. The installed cache was primed in both arms. OS file cache state was uncontrolled.

At 128K the same executable uploaded the complete compact bank in 3.53 s, matched all 64 reference IDs and made zero request-time expert transfers. Tracked device use reached 24,685,715,480 bytes with at least 6,834 MiB free. The engine admitted 1,121,989,640 pinned and 35,649,544 pageable host bytes. The process group, including file cache, hit its 22 GiB limit with 211 `memory.events` max events and no out-of-memory events. Cleanup released every claim.

Native rollback at 128K matched all 64 IDs, used 10,093 slots and loaded 10,436 records during the request (18,508,955,648 bytes, 343 evictions). Its host plan counted 1,130,771,464 pinned and 21,938,184 pageable bytes. The process peaked at 5,345,673,216 bytes with no limit events and at least 6,752 MiB of GPU memory free. Shutdown released every claim.

Both 128K arms started with the same 12 installed modules. Compact took 4.294 s longer to become ready and saved 13.183 s on the request (42.0%) and 8.880 s through cleanup. This single pair compares the placements each bank can achieve at 25 GiB. It includes different chunk widths and routing paths.

A separate 64K release driver used the same engine revision and installed backend. Both processes used a 24 GiB device budget, the same 12 primed modules and automatic prefill. The native run came first. Both returned the 128 reference IDs after 63,362 prompt tokens.

| Bank | Resident experts | Rows | Kernel load (s) | Ready (s) | First token (s) | Decode (tokens/s) | Request (s) | Start to cleanup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 9,913 | 4,096 | 1.14 | 6.878 | 13.989 | 25.72 | 18.926 | 25.938 |
| Compact | 10,240 | 5,120 | 1.72 | 10.772 | 8.300 | 110.16 | 9.452 | 20.348 |

Native uploaded 10,616 records (18,828,197,888 bytes) and evicted 703. Compact uploaded the bank in 3.49 s before readiness and transferred no experts during the request. Readiness took 3.894 s longer. The request saved 9.474 s (50.1%) and startup through cleanup saved 5.590 s (21.6%). As in the other pairs, widths and routing differed. Each process ran once.

The 12 GiB host plan admitted 1,130,689,544 pinned and 21,938,184 pageable bytes for native, versus 1,121,907,720 and 27,422,728 for compact. Process peaks including file cache were 1,694,572,544 and 21,433,110,528 bytes. Neither reached the 22 GiB ceiling. The physical GPU had at least 7,770 and 7,833 MiB free respectively. Both processes confirmed retirement and released all memory claims.

#### Full native decode with a narrower prefill

The installed automatic native plan starts at 4,096 rows. A CPU replay of the same planner with the real model, FP8 KV, BF16 head and a 12 GiB host plan tried every integer width from 1 through 4,096 and the larger 256-row steps through 7,936. The largest width below requires all 10,240 native records **and** the 123,136-byte device routing table. It describes the decode route. Indexed prefill was off in these narrow native plans.

| Device limit | Context | Native slots at 4,096 | Largest native rows with device routing | Spare bytes at that width | Largest multiple of 256 | Automatic compact rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 GiB | 32K | 10,126 | 3,194 | 119,520 | 3,072 | 6,912 |
| 24 GiB | 64K | 9,913 | 1,503 | 184,736 | 1,280 | 5,120 |
| 24 GiB | 128K | 9,487 | None | — | None | Refused |
| 25 GiB | 128K | 10,093 | 2,931 | 3,232 | 2,816 | 6,656 |
| 26.25 GiB | 256K | 9,998 | 2,178 | 209,120 | 2,048 | 5,888 |

Adding one row to the largest native width left all 10,240 records in place at 32K, 64K and 256K, but lost the routing table in each case. At 25 GiB and 128K it lost an expert slot. At 24 GiB and 128K the native plan held at most 10,003 records, even at a width of one.

At 24 GiB and 128K the original compact BF16 plan mapped the head and selected staging for two fixed tensors. Startup refused the first staged PLE projection. A 4,096-row compact plan still failed at 25,027 MiB and passed at 25,028 MiB with 127,328 bytes spare. The stock INT8 head with compact storage fit at 24 GiB but has a [known output difference](#output-head-admission-boundary) on the retrieval prompt. These are admission checks, with no retry applied.

A separate CPU experiment at 24 GiB and 128K tested a different order for placing the BF16 head. The original plan had selected two PLE tensors for staging before mapping the output head. Staging was still set after the mapping and blocked startup. Placing the entire head in host memory while keeping PLE on the GPU admitted all 10,240 compact records. The embedding and head used 2,034,237,440 pinned bytes together. Automatic 6,400-row prefill cost 25,740,988,064 device bytes and 2,173,386,768 host bytes, leaving 28,815,712 device bytes and over 10 GiB of the 12 GiB host budget. Explicit 4,096 rows also fit. The planner refused 6,656 rows and the separate 24 GiB / 256K request. The [device comparison](#mapped-bf16-head-at-24-gib-and-128k) used the revised placement.

**Space-time framing.** A smaller workspace can eliminate expert traffic and host routing without changing the native artifact. It also splits a long prompt into more chunks. The [installed comparisons](#installed-qwen4-runtime) use the 4,096-row native baseline. The [256K compact measurement](#retrieval-at-256k) explicitly selected 5,632 rows. The CPU limits alone do not rank request times.

#### Mapped BF16 head at 24 GiB and 128K

Revision `c8e165ce` changed placement so that mapping the BF16 output head leaves enough device memory for both PLE projections. This policy reached `rust/next-21` at `edb59b52`. A matched pair on an RTX 5090 served the same 128,000-token retrieval prompt and all 64 archived greedy outputs with FP8 KV, a 24 GiB device cap, a 12 GiB host budget and automatic prefill. Native ran first. Both processes used the same release binary, native library and 12 primed CUDA modules. Both released all tracked allocations.

| Placement | Prefill rows | Experts on device | Ready (s) | Request to first token (s) | Decode (tokens/s) | Request (s) | Launch through cleanup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, device BF16 head | 4,096 | 9,487 slots | 7.737 | 28.637 | 25.88 | 31.072 | 38.932 |
| Compact, mapped BF16 head | 6,400 | 10,240 records | 12.451 | 16.847 | 13.79 | 21.415 | 34.024 |

The device plans charged 25,768,062,368 and 25,740,988,064 bytes, respectively. Compact includes 12,706,048 bytes beyond its base plan for addressing and execution. The host plans charged 1,152,709,648 and 2,173,386,768 bytes, including 1,130,771,464 and 2,139,108,360 pinned bytes. Process memory peaked at 5.72 and 16.94 GB including file cache, with no limit events under the 22 GiB process guard. Physical free GPU memory stayed above 7,790 MiB.

**Space-time framing.** Native transferred 29,249 expert records (51,875,090,432 bytes) during the request. Compact transferred none, but it read the mapped head over the host link. The expert counters exclude those reads. The wider prefill and full bank cut launch-to-first-output time from 36.374 to 29.298 s. Slower decode reduced the saving through cleanup to 4.908 s. This short reply measures the combined placement change. The longer continuation below tests how the slower decode affects completion.

#### When a longer answer changes the result

A second native-first pair used the same 128,000-token prompt and placements, with a limit of 512 new tokens. Both processes used one primed module set. The native continuation first reproduced the 64 archived IDs. Its remaining 448 IDs became the reference for this comparison. Both paths generated the same 512 tokens and stopped at the length limit.

| Placement at 24 GiB / 128K | Ready (s) | Request to first token (s) | Launch to first token (s) | Decode (tokens/s) | Request (s) | Launch through cleanup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, device BF16 head | 7.254 | 29.502 | 36.755 | 26.17 | 49.028 | 56.398 |
| Compact, mapped BF16 head | 13.239 | 16.540 | 29.779 | 13.46 | 54.509 | 67.900 |

Compact reached the first output **6.977 s earlier from launch**. Native first pulled ahead at output 209 and stayed ahead through output 512. Counting only time since request submission, the crossover was output 370. Native finished 5.481 s earlier on the request clock and 11.502 s earlier through cleanup. Differences use unrounded timestamps.

**Space-time framing.** Compact avoided 29,352 expert uploads totaling 52,057,767,936 bytes. It still had to read the mapped head for every output. Over outputs 1–64 and 384–512, native sustained 26.15 and 26.25 tokens/s. Compact slowed from 13.93 to 13.05. At this capacity the lossless bank favored time to first output and the shorter answer. The longer answer favored native with its head on the device. The observed crossover depends on prompt length, startup and device placement. Neither value defines a general routing threshold.

#### Narrow native prefill on the device

The first installed native control used 3,072-row prefill at 24 GiB and 32K. The 25,742,442,144-byte plan included device routing and left 27,361,632 bytes beyond reserves. Loading all 10,240 records at startup took 3.268 s. Eleven chunks covered the 32,612-token prompt. All 128 generated IDs matched. The process transferred no experts during the request and finished with zero outstanding claims.

| Profile | Bank | Rows | Ready (s) | First token after request (s) | Decode (tokens/s) | Request (s) | Launch through cleanup (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 GiB / 32K | Native | 3,072 | 10.302 | 8.200 | 120.67 | 9.253 | 19.664 |
| 24 GiB / 32K | Compact | 6,912 | 9.497 | 4.123 | 109.66 | 5.281 | 14.879 |
| 24 GiB / 64K | Native | 1,280 | 10.647 | 25.514 | 117.01 | 26.599 | 37.362 |
| 24 GiB / 64K | Compact | 5,120 | 10.772 | 8.300 | 110.16 | 9.452 | 20.348 |
| 25 GiB / 128K | Native | 2,816 | 9.672 | 32.713 | 115.80 | 33.257 | 43.045 |
| 25 GiB / 128K | Compact | 6,656 | 11.213 | 17.599 | 107.46 | 18.185 | 29.524 |

At 64K and 128K the narrower native widths split the prompts into 50 and 46 chunks, respectively. All 128 and 64 output IDs matched. Both runs kept device routing with zero request-time expert transfers and released every claim. Minimum free GPU memory was 7,724 and 6,737 MiB. The two processes used the same executable.

Comparing only the two native settings, the narrower 32K run reached the first output 456 ms earlier on the request clock. It took 2.585 s longer to start, so it first pulled ahead from launch at output 73 and stayed ahead to 128. At 64K and 128K the narrow runs trailed the 4,096-row native settings from first to last output on both clocks. These comparisons use separate starts. The observed crossing does not set a general cutoff for reply length.

**Space-time framing.** With both banks resident, native decoded faster in all three profiles. Wider compact prefill saved 4.077, 17.214 and 15.115 s to first output. At 64K the 1,280-row native request took 7.673 s longer than even the 4,096-row partial native control, despite avoiding 10,616 uploads. These are separate fresh-process observations using the same engine revision and primed module cache, with the earlier compact runs as controls. At the observed decode rates, even extending these prompts to the context limit would save less than 0.14, 1.16 and 2.07 s after first output with native. This simple estimate assumes constant decode rates and ignores early stops. The largest admissible native width is a capacity bound. This comparison chose multiples of 256 below that bound.

#### Short requests and startup

Two pairs used the installed release with a 24 GiB device limit, a 12 GiB host plan, 32K context, BF16 head and FP8 KV. Both banks processed each 512-token prompt in one chunk. Each process served coding first and then a fresh technical prompt with 84 output tokens. No prefix was reused. The 12 installed modules were primed and unchanged before and after every process. Native ran first in the 84-output pair and compact ran first in the 512-output pair. Every output ID matched the corresponding reference.

| Coding outputs | Bank | Ready (s) | First coding token from launch (s) | Coding request (s) | Coding decode (tokens/s) | Technical request (s) | Technical decode (tokens/s) | Launch through cleanup (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 84 | Native | 9.338 | 11.466 | 3.719 | 52.20 | 3.282 | 28.29 | 16.450 |
| 84 | Compact | 10.504 | 10.694 | 0.841 | 127.57 | 0.821 | 127.48 | 12.277 |
| 512 | Native | 7.732 | 9.860 | 19.118 | 30.07 | 3.496 | 26.30 | 30.462 |
| 512 | Compact | 10.155 | 10.334 | 4.174 | 127.93 | 0.836 | 123.77 | 15.269 |

After readiness, compact saved 1.939 and 1.948 s to the first coding token. Charging startup changed the result. In the shorter pair compact led from the first token and finished coding 1.711 s ahead. In the longer pair it trailed by 474 ms at the first token and 8 ms at output 42. It first led at output 43 by about 1 ms and stayed ahead, reaching 432 ms at output 84 and 12.522 s at output 512. Each length ran in one order. The readiness difference moved from 1.167 to 2.422 s, so 43 is specific to that pair.

**Space-time framing.** Loading the whole lossless bank ahead of service removed 8,284 and 784 native record transfers on the shorter sequence of requests, and 8,843 and 528 on the longer one. For the 512-output request, native decode slowed from 53.52 tokens/s between outputs 1 and 84 to 27.72 between 84 and 512. Compact held 128.66 and 127.79 tokens/s in those windows. The four processes peaked between 2.69 and 20.13 GB including file cache. None reached its 22 GiB limit, and the physical GPU retained at least 8,081 MiB free. These runs compare service with a primed module cache. They do not measure first-time kernel compilation.

One extra run narrowed native prefill from 4,096 to 3,072 rows so that all 10,240 experts fit. It used the same engine revision, prompts and primed 12-module set as the longer compact arm above, with a different measurement driver. Both produced the same 512 coding and 84 technical outputs without prefix hits or expert transfers during service.

| Fully resident bank | Ready (s) | First coding token after readiness (s) | Coding decode (tokens/s) | Coding request (s) | Launch to coding output 512 (s) | Fresh technical request (s) | Launch through cleanup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, 3,072 rows | 10.634 | 0.409 | 137.20 | 4.133 | 14.768 | 1.104 | 15.993 |
| Compact, 6,912 rows | 10.155 | 0.179 | 127.93 | 4.174 | 14.328 | 0.836 | 15.269 |

**Space-time framing.** Giving up prefill space for native records also removed the transfer cost. Starting the clock after readiness, native stayed ahead from output 438 and finished coding 40 ms sooner. Charging startup, compact led throughout, by 673 ms at output 84 and 439 ms at output 512. Technical decode ran at 115.61 and 123.77 tokens/s respectively. The 40 ms request difference is too small to rank these full banks from separate single runs.

#### Matching scores and recovering after cancellation

A separate release driver used the same installed backend and engine revision. Both banks held all 10,240 experts. Native used a 25 GiB device budget and compact used 24 GiB. Both used a BF16 head, FP8 KV and an explicit 6,912-row width. Four full chunks and 4,964 final rows covered the 32,612-token retrieval prompt.

The driver recorded each BF16 vocabulary row before masking, then supplied the reference token. Across positions 32,611 through 32,617, all 1,738,240 finite words matched bit for bit (seven rows of 248,320). Each reference ID, including the stop token, was the unique maximum of the corresponding row. The two position-tagged files had SHA-256 `2ffa55422339a4299eebc9add9dcac54f99e721386ff008880fd7a1888bae0e0`.

In the same compact runtime, a different 32,612-token prompt exercised two cancellations and a fresh retry with prefix reuse off.

| Stop point | Prompt rows completed | Output IDs | Decode rows | Result |
| --- | ---: | ---: | ---: | --- |
| First prefill chunk | 6,912 | 0 | 0 | Canceled |
| First output | 32,612 | 1 | 0 | Canceled after the reference first token |
| Fresh retry | 32,612 | 128 | 127 | Matched every archived ID |

Both processes closed with zero outstanding memory claims. The controls cover one retrieval trajectory and two specific cancellation boundaries. Only the compact process performed the extra requests.

**Space-time framing.** Holding the prompt partitions and device routing fixed isolates reconstruction of the packed scales. Checking retirement at both points tests whether a new request can reuse the workspace after the previous readers stop.

#### Retrieval at 256K

The 262,144-token geometry reserves 3,084,630,880 bytes for KV, indexer and recurrent state. At fixed 5,632-row prefill, the native full bank requires 28,956,778,144 planned device bytes and the compact bank requires 28,096,728,736. These totals include the 1 GiB runtime allowance and 700 MiB GPU reserve. The 820.21 MiB saving accounts for 12 MiB of additional compact device allocations.

At 26.25 GiB the installed compact runtime admitted the projected 28,096,728,736 bytes and placed all 10,240 experts on device. The 12 GiB host plan admitted 1,122,153,480 pinned and 30,165,000 pageable bytes. The automatic width estimate is 5,888 rows. This run explicitly selected 5,632. The smaller bank gives the runtime room for a larger prompt chunk.

The 262,112-token retrieval prompt contained the two references at positions 4,090 and 131,058. After 46 full chunks and a final 3,040 rows, the model returned “river harp, copper sail” and stopped on token 248046. All seven IDs matched the archived response. The request transferred zero experts. It reached the first token in 35.802 s and finished in 35.860 s. Six decode intervals are too short to establish sustained throughput.

The cold catalog took 37.34 s to compile and load. Readiness took 45.191 s and startup through cleanup took 81.181 s. Tracked device memory reached 26,039,592,984 bytes after generation and returned to zero. At least 5,562 MiB was free on the physical card across the samples. The process group peaked at 12,905,447,424 bytes against its 24 GiB ceiling with no limit or out-of-memory events.

A separate native rollback ran at the same 26.25 GiB limit with 4,096-row prefill, 9,998 device slots and 28,184,468,896 bytes admitted. It returned the same seven IDs. The request uploaded 10,543 experts (18,698,727,424 bytes) and evicted 545. First output took 52.212 s and the request took 52.443 s, compared with 35.802 and 35.860 s for compact. The native process loaded the primed modules in 1.28 s, became ready in 7.625 s and took 60.192 s through cleanup. Its 24 GiB process group peaked at 3,755,454,464 bytes with no limit events. At least 5,426 MiB of GPU memory remained free.

Running the same compact binary again with the installed module cache primed reproduced those seven IDs and zero expert transfers. The compact process group reached its 24 GiB ceiling including file cache with 441 limit events and no out-of-memory events. At least 5,572 MiB of GPU memory remained free.

| Bank with primed modules | Prompt rows | Kernel catalog (s) | Ready (s) | First output (s) | Request (s) | Startup through cleanup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 4,096 | 1.28 | 7.625 | 52.212 | 52.443 | 60.192 |
| Compact | 5,632 | 1.44 | 9.062 | 35.410 | 35.477 | 44.652 |

The compact process reached readiness 1.436 s later and finished 15.540 s sooner. This single comparison changes routing and prompt width together. Both drivers used the same installed engine. The native driver also projected remaining prefill time to allow early cancellation. The monitoring and the process groups’ file cache charges differed.

A narrower native control at the same 26.25 GiB cap admitted all 10,240 records, a 2,048-row workspace and the device route for 28,156,485,280 bytes including reserves. With the modules primed, the runtime was ready after 10.007 s. It completed 16 chunks after 19.446 s from launch. After 24 chunks (49,152 input tokens), the completion forecast rose from 95.492 s to 109.955 s and exceeded the preset 102 s threshold. The driver canceled without generating a token. All leases and memory claims retired by 24.567 s. This partial run establishes admission and orderly cancellation only. It contributes no 256K answer or full-request timing.

**Space-time framing.** The smaller expert records make room for both the full bank and the longer attention state. This check establishes capacity and one exact retrieval response at the stated budget.

#### Private startup and serving measurements

A private overlay connected compact preflight to the native Flash startup chain. CPU tests bound the complete 10,240-entry directory and its certificates to the opened source artifact, refused a wrong descriptor and spool, and exercised the real planner and memory account. The two constrained profiles selected 6,912 and 6,656 rows with 25,740,025,664 and 26,815,323,968 charged device bytes, respectively. The account returned to zero after release. The preflight stops before allocating or publishing expert pools. The first live control started and closed the native partial-bank model at 24 GiB and 32K with 10,126 expert slots and 4,096 prefill rows. The live compact arm bound the authorized spool, admitted and released 25,740,025,664 device bytes at 6,912 rows, and stopped before allocating expert pools. The wrong spool reached the custody check and was refused. Both refusals delivered no model, and all three processes closed with zero tracked device bytes.

A separate live Flash startup probe exercised the asynchronous compact publisher. It kept the full 24 GiB placement reservation, physically allocated 17,293,238,528 bytes for the compact resources, and confirmed 1,281 markers covering all 10,240 records and 17,288,704,000 body bytes. The final marker covered directory and proof readback and seven complete sampled records. All comparisons passed. The guarded process took 49.131 s and released all tracked device bytes. The probe published the compact bank and stopped before loading the fixed-weight arenas or delivering a model.

A follow-up live run carried the confirmed compact owner and its reservation through fixed-weight allocation, loading, padding, and n-gram table construction. At 24 GiB and 32K context, the internal model held the 17,293,238,528-byte compact allocation and the 4,633,597,440-byte fixed device arenas, selected 6,912 prefill rows, and allocated zero native expert slots. The guard completed in 48.667 s and tracked device bytes returned to zero. The harness withheld the model from serving before any compact graph reader could run. A private follow-up bound the compact bank to ordinary prefill and singleton decode across all 40 layers. CPU checks covered graph selection and bank retention when retirement cannot be confirmed.

The integrated live run served four requests at 24 GiB and 32K with the BF16 head, FP8 KV, and automatic 6,912-row prefill. The 32,612-token prompt took four 6,912-row chunks and a 4,964-row tail. The 4,104-token control used 4,096 and eight rows, and two one-token requests exercised reset. Each request matched both archived output IDs and both full BF16 score-row hashes. The run recorded 360 compact prefill layer submissions, 7,615 compact waves, 160 compact singleton submissions, and zero native fetch attempts or request-time expert transfers. It confirmed the final reader and returned tracked device bytes to baseline. The score-capture process stayed within 60.730 s, with 43.22 °C peak and 7,798 MiB minimum free.

Both fresh-process timing orders used the same private serving build, a 32,612-token prompt, and 128 archived outputs. Every arm matched all output IDs and retired its tracked device allocations. Native used 10,126 expert slots and 4,096 automatic prefill rows. Compact used no native slots and 6,912 automatic rows.

| 24 GiB / 32K, process order and arm | Readiness (s) | Time to first token (s) | Request (s) | Decode (tokens/s) | Startup through cleanup (s) | Request expert transfers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native first | 37.712 | 8.543 | 13.392 | 26.19 | 51.225 | 10,012 |
| Compact second | 51.766 | 4.054 | 5.195 | 111.36 | 57.083 | 0 |
| Compact first | 52.156 | 3.965 | 5.120 | 110.00 | 57.389 | 0 |
| Native second | 39.438 | 8.455 | 13.253 | 26.47 | 52.823 | 10,012 |

Compact shortened the request by 61.2% and 61.4%. Startup through cleanup took 5.858 and 4.566 s longer. These comparisons measure the combined effect of full compact residency and a wider automatic prefill at the same cap. The startup-inclusive compact deficit was 8.228–9.566 s at the first output and 4.585–5.857 s at output 128. Native produced 34 driver-cache files and compact produced 36. Each arm reproduced its own cache contents across process orders, with 33 byte-identical files shared between the arms. The final cache files cannot determine when compilation ran or how much it contributed to readiness.

Both two-request process orders kept their expert banks open across two full 32K prefills. Each request matched all 128 archived outputs and reported zero reused prompt tokens. Native moved 10,012 experts on its first request and zero on its second in both orders. The warm native arms each recorded 116,355 hits and decoded at 26.92–26.93 tokens/s. Compact moved zero experts on either request and decoded at 108.44–109.37 tokens/s on the warm arms. The native build still used the host-planned route.

| Process order and arm | Runtime ready (s) | First request (s) | Second request (s) | Launch through second completion (s) | Launch through cleanup (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native first | 36.655 | 13.156 | 10.550 | 60.363 | 60.485 |
| Compact second | 48.144 | 5.174 | 5.158 | 58.477 | 58.590 |
| Compact first | 50.897 | 5.282 | 5.146 | 61.327 | 61.451 |
| Native second | 37.841 | 13.331 | 10.540 | 61.713 | 61.836 |

Compact recovered startup by the second completion in both orders and saved 0.386–1.895 s through cleanup. The measurements combine residency and automatic width at the same cap and cover one repeated 32K workload.

A separate instrumented single-request pair measured startup with one monotonic clock, the same private engine build for both arms, and empty per-process CUDA caches. Both matched all 128 outputs at the same 24 GiB cap.

| Startup phase | Native (s) | Compact (s) |
| --- | ---: | ---: |
| Core construction | 29.167 | 29.218 |
| Compact publication through confirmed owner handoff | — | 21.335 |
| Fixed allocation through confirmed upload | 5.049 | 2.410 |
| Fixed upload retirement through runtime readiness | 2.996 | 2.713 |
| Total runtime readiness | 37.250 | 55.724 |

The remaining readiness time covers planning and handoffs. Compact publication includes physical allocation, file reads and certificate checks, device copies, callbacks, directory checks, and bank module binding. Publication accounted for the 18.474 s readiness increase. The remaining phases were 2.861 s faster in aggregate. Overlapping fixed allocation and upload could hide at most 2.410 s at these observed phase lengths. Startup through cleanup took 50.748 s native and 61.052 s compact in this order. Prioritize a measured publication-stage comparison. Keep native where the full bank fits.

### Fixed-record format checks

The repository has a dense EXL3 implementation and a Qwen3.8 writer. The tested CPU decoder independently reproduced 49,152 golden states and FP16 words across 3, 3.5 and 4 bits. The Qwen4 artifact table accounts for all 10,240 records, and both inspected layer-zero record CRCs matched. The current Qwen4 Flash-Next static route still requires the native layout.

| Constant record projection | Padded stride bytes | Bank MiB | Effective bits per weight | Margin at the 20 GiB projection |
|---|---:|---:|---:|---:|
| EXL3 3.5 gate/up, native down | 1,519,616 | 14,840 | 3.8646 | 329.41 MiB free |
| Native gate/up, EXL3 3.0 down | 1,581,056 | 15,440 | 4.0208 | 270.59 MiB over |

The strides include aligned plane and segment metadata and 4 KiB record padding. Additional runtime scratch is outside the projection. A CPU witness assembled two 3.5-bit gate/up records with native down at byte 928,000. It reconstructed all 4,194,304 gate/up BF16 values against the decoded trellis reference and preserved the native down bytes and scales exactly. Both records used the 1,519,616-byte stride. The scratch reader rejected 34 malformed or out-of-bounds cases. An address-only control passed 1,280 ordered top-eight calls through a shuffled 10,240-slot map. The two records and the address simulation establish a layout bound. Mixed native dispatch and planner admission still need a device check.

At 4,096 rows with eight routes, materializing both expert-specific FP16 input transforms would require 256 MiB before partial reductions. Measure actual live workspace and include transform, projection, SwiGLU and native down in the operator timing. Recheck activation calibration on the changed SwiGLU output. The available Basalt STQ packs use a separate codec.

Using the measured 4-bit gate/up payload sizes with the same native down gives a padded W64 slot of 1,650,688 bytes, up from 1,519,616 for W56. After the five fixed-weight cuts, the projected 20 GiB plan has 15,906,281,216 bytes for the bank and extra workspace. A uniform W64 bank exceeds that budget by 996,763,904 bytes. A CPU capacity replay checked the alignment and inverse mapping for both whole-layer and two-size-class layouts.

| Extra peak workspace | Maximum W64 layers | Maximum W64 experts with two size classes |
|---:|---:|---:|
| 0 MiB | 10 | 2,635 |
| 64 MiB | 8 | 2,123 |
| 128 MiB | 6 | 1,611 |
| 256 MiB | 2 | 587 |

At zero additional workspace, finer allocation admits only 75 more W64 experts than the whole-layer assignment. It also needs width-aware dispatch within a layer. Compare a uniform W56 bank with whole-layer selection at measured peak workspace and matched bytes before adding per-expert size classes. The payload measurements come from two experts and supply no whole-bank quality estimate.

A native SM120 witness used 14 selected input rows from the two encoded W56 records. Direct BF16 decoding matched on-the-fly results to materialized Split4. Fused W56 MMA matched separate gate and up MMA halves, including FP32 partials, BF16 SwiGLU, activation codes and scales, and native down output. DP4A down also matched the scalar native control. All guards passed. Cache-hot one-row timing measured 18.459–18.460 µs with materialization on each invocation, 16.409 µs with direct BF16 decoding, 16.412–16.417 µs for separate W56 halves, and 12.318–12.320 µs for fused W56. Every arm timed the activation transforms and native down. A reference using already reconstructed logical BF16 weights took 8.225–8.229 µs. It measures a different memory layout with no unpack cost. Compare matched native W4A4 and rotating addresses before inferring a serving win.

The matched native W4A4 control used both original expert records, the same inputs and the same native down planes. Its timed path included calibrated input packing, DP4A gate/up and SwiGLU, the intermediate activation pack, and DP4A down. The dedicated hot comparison was nearly even for both experts. When rotating over 84 copies, beyond the measured 96 MiB L2 even for the smaller record, W56 took 12.053 and 12.048 µs versus 12.750 and 12.858 µs for W4A4. W56 won all eight rotating comparisons. These runs establish a cache-condition-dependent operator gain on two experts. They still exclude model routing, placement, prefill tiling, and independent quality.

A two-record SM120 witness then placed expert 116's W56 record and expert 93's native W4A4 record in reversed physical slot order. Per-expert outputs matched separate launches, and the weighted BF16 combine matched independent tensor arithmetic in route order. Native down bytes and record canaries matched. Each physical slot retained the 1,773,568-byte native stride. W56 left 253,952 padding bytes per cell, so this control adds format coverage without a residency saving. The packet used 3,608,320 planned device bytes for two cells, output, descriptors and reusable scratch. W56 needed 44,544 bytes of lane scratch versus 2,816 for the native path. The guarded check completed in 2.680 s. Compact mixed banks, full-model performance and quality remain open.

#### EXL3 gate/up on two official BF16 experts

The dense quantizer encoded gate and up independently for layer-zero experts 116 and 93 at 3.5 and 4 bits. It used a shared-input Gram from positions 1–15 and retained the native NVFP4 down projection. Each 3.5-bit half emitted a 458,752-byte trellis and 5,120 bytes of scales before record assembly. At 4 bits each half used 524,288 trellis bytes with the same scale footprint. The standalone decoder reproduced the emitted BF16 weights. All four guarded encoding arms finished in 9.37–11.74 s.

| Expert and evaluation slice | Native combined relative L2 | EXL3 3.5 gate/up | EXL3 4.0 gate/up |
|---|---:|---:|---:|
| 116, 13 vendor-selected later positions | 9.28% | 9.05% | 8.13% |
| 93, sole vendor-selected position 0 | 9.38% | 8.67% | 8.31% |

All rows come from one conversation. Expert 93's evaluation position precedes calibration, which uses the same prefix. These are weight-only projections with fixed captured inputs and a native down control. The encoder time measures offline conversion. The following packet tests cover routed execution on the sampled experts. The full-bank capacity check uses the measured padded stride.

A later guarded SM120 run exercised the full eight-way packets from the city-tool prompt at position 17 and multilingual prose at position 30. For each policy, raw BF16 expert outputs matched independent launches and the weighted BF16 combine matched in the captured route order. Both prompts used six untouched native records. The packet charge was 14,188,544 bytes with all native, 13,680,640 with two W56 records, and 13,811,712 with either single W64 upgrade.

| Prompt and residency | Native median µs | Both W56 | W64 on expert 116 | W64 on expert 93 |
|---|---:|---:|---:|---:|
| City-tool, hot | 117.99 | 118.85 | 118.97 | 118.98 |
| City-tool, rotating | 136.98 | 136.46 | 136.91 | 136.93 |
| Multilingual prose, hot | 118.83 | 119.29 | 119.45 | 119.58 |
| Multilingual prose, rotating | 138.17 | 137.44 | 137.09 | 137.49 |

The mixed medians were within 1% of native. For the two changed experts, pooled route-weighted relative L2 against official BF16 was 12.873% for native, 10.674% for both W56, 10.579% for the expert 116 W64 upgrade, and 10.662% for the expert 93 upgrade. Multilingual prose favored upgrading expert 93. Keep native experts. The samples do not establish model quality.

**Space-time framing.** At the measured 1,650,688-byte stride, 10,240 W64 gate/up records with native down require 16,903,045,120 bytes. That exceeds the [20 GiB budget](#the-20-gib-test-case) by 3,089.52 MiB with BF16 linears or 950.59 MiB even with the five proposed cuts. The packet timings cannot overcome this capacity limit. A full conversion and a serving benchmark at this placement would require a different format.

### What the trace says about mixed dispatch

Rank experts independently within each layer on the first 192 decode steps by count, breaking ties by numeric ID. Freeze the ranking, then score the last 192 steps. Each half comes from the same conversation. An assignment pays a second format path when both formats appear in a layer-step.

| Native experts per layer | Native fraction of later demands | Layer-steps using both formats |
|---:|---:|---:|
| 26 | 56.04% | 92.38% |
| 64 | 83.65% | 64.10% |
| 128 | 95.57% | 27.10% |
| 144 | 96.51% | 22.72% |
| 160 | 97.19% | 19.01% |

The [partial-bank replay](execution.md#partial-bank-coverage) uses the same ranking for a different decision. At 128 fixed experts per layer, 95.57% of individual requests hit the subset, yet every held-out token needed at least one expert outside it. A mixed format can still serve both groups on device if they fit. Measure dispatch cost separately from host traffic.

This is a locality diagnostic and an optimistic same-session test. A static checkpoint has to work across users and languages. Use counts for execution cost, then measure error from real swaps. [Routing-only allocation](https://arxiv.org/abs/2610.20826) failed to consistently beat uniform allocation on a related Qwen MoE. A rare specialist can still be important.

### Matched two-expert format allocation

Two frozen layer-zero EXL3 gate/up records (3.5-bit W56 and 4-bit W64) and their official BF16 weights were compared with native down fixed. Two calibration conversations gave 87 routed contributions. Two held-out conversations gave 57, including four decode contributions. Calibration chose expert 116 for the one W64 upgrade. At the same projected 3,170,304-byte two-record charge, its held-out pooled relative L2 was 7.451% versus 7.757% for upgrading expert 93 instead. Separate uniform W56 used 3,039,232 bytes and scored 7.776%. Errors include the original BF16 route weight for each contribution. The CPU screen uses weight-only comparison with BF16 arithmetic boundaries. Expert 116 contributes 46 of the 57 held-out observations. Two later packet fixtures use distinct city-tool and multilingual prefill inputs at positions 17 and 30. Each packet preserves all eight route coefficients and the original order. Both one-W64 allocations use 13,811,712 bytes of records per packet, compared with 13,680,640 for two W56 substitutions and 14,188,544 for all native. The staged device comparison checks ordered combine and full routed timing, with no change to the 20 GiB whole-bank projection. A native W64 operator trial then consumed the same 57 held-out operands, checked fused and separate gate/up and native down within each format, and measured error against the original BF16 reference. Pooled route-weighted relative L2 was 10.579% for upgrading expert 116, 10.662% for upgrading 93, 10.674% for uniform W56, and 12.873% for native W4A4. The city-tool subset favored 116 at 10.536% versus 10.725%. The multilingual subset favored 93 at 10.588% versus 10.628%. These native paths use their respective activation arithmetic. In a timing arm with the same two records and matched operator boundaries, W64 took 10.63–10.68 µs with hot addresses and 12.31–12.40 µs with addresses rotating beyond L2. Native took 10.59–10.81 and 12.69–12.83 µs respectively. W56 took 10.49–10.50 and 12.09–12.19 µs. W64 passed the operator gates in both conditions for both experts. Additional layers, down-format controls and compact residency remain open.

For the complementary orientation, a CPU control prepared the input Gram matrices for native gate/up with W48 down. It used each expert's own BF16-boundary SwiGLU on the same 87 calibration contributions and held out all 57 evaluation contributions. The projected record is 1,581,056 bytes, 61,440 bytes above W56 gate/up with native down, or 600 MiB more for 10,240 experts before additional overhead. Two guarded runs encoded the E93 and E116 down weights. Independent CPU reconstruction checked both payloads, source fingerprints and unchanged native gate/up bytes. On 57 held-out routed contributions, pooled CPU relative L2 versus official BF16 was 8.487% for native, 7.776% for W56 gate/up with native down and 7.319% for native gate/up with W48 down. The city-tool slice favored W48 down, 6.934% versus 7.829% for W56 gate/up. Multilingual prose favored W56 gate/up, 7.714% versus 7.739%. This compares dequantized weights through CPU BF16 boundaries. The next control measures native W48 down arithmetic and timing.

The device activation control then ran the 57 original held-out contributions. Native gate/up matched through BF16 SwiGLU, and the W48 trellis halves matched full down execution through FP32 split partials and final BF16. One archived eight-pick route with one W48, one W56 and six native experts matched independent weighted contributions and the ordered combine. Against official BF16 weights, pooled route-weighted relative L2 was 12.873% native, 10.674% W56 gate/up and 9.618% W48 down. The W48 native operator scored lower than W56 on both held-out domains in this sample. The separate CPU weight-only replay used different activation arithmetic. With actual prepass, projection and epilogue included, W48 took 9.93–9.98 µs hot and 12.56–12.66 µs at rotating addresses. Native took 10.71–10.83 and 12.81–12.83 µs. W56 took 10.40–10.58 and 12.12–12.25 µs. The same two experts passed the prespecified gates in both conditions. The fixed diagnostic arena excludes route dispatch and serving overhead.

An exact join of the W48 and W64 device receipts checked matching operands, route coefficients, BF16 reference energy, and native and W56 output digests on all 57 contributions. The 3,170,304-byte comparison budget allows these assignments:

| Format on experts 93 and 116 | Record bytes | Pooled relative L2 | City-tool | Multilingual prose |
|---|---:|---:|---:|---:|
| W56 and W56 | 3,039,232 | 10.674% | 10.729% | 10.610% |
| W56 and W48 | 3,100,672 | 9.578% | 9.406% | 9.773% |
| W48 and W56 | 3,100,672 | 10.709% | 10.719% | 10.699% |
| W48 and W48 | 3,162,112 | 9.618% | 9.394% | 9.870% |
| W56 and W64 | 3,170,304 | 10.579% | 10.536% | 10.628% |
| W64 and W56 | 3,170,304 | 10.662% | 10.725% | 10.588% |

W48 for expert 116 and W56 for 93 used 69,632 fewer bytes than the W64 upgrade and had lower pooled and per-domain error in these receipts. Expert 116 contributed 46 of the 57 observations. This calculation adds per-contribution errors and preserves the original activation arithmetic. One guarded run used the city-tool and multilingual routes to check both W48 choices against W56, W64 and native, with the same six native neighbors. Every expert contribution matched its archived output digest, and all five policies matched the independently weighted BF16 combine. The W48-for-116 packet charged 13,742,080 record bytes against 13,811,712 for the W64-for-116 packet. The guarded timing run included all eight projections, weighting and combine.

| Held-out route and locality | Native µs | Both W56 | W64 for 116 | W48 for 116 | Both W48 |
|---|---:|---:|---:|---:|---:|
| City-tool, hot | 117.52 | 118.03 | 118.38 | 117.46 | 116.32 |
| City-tool, rotating | 137.53 | 136.76 | 136.78 | 137.17 | 136.61 |
| Multilingual prose, hot | 118.45 | 118.51 | 117.27 | 116.65 | 117.34 |
| Multilingual prose, rotating | 137.66 | 136.18 | 135.34 | 136.25 | 137.58 |

The W48 packet medians remained within 1.6% of native. The single W48 upgrade beat W64 in both hot cases and took longer in both rotating cases. Keep it as a byte and quality candidate. Serving admission and request latency remain open.

At the 20 GiB projection, a W56 baseline leaves 345,413,376 bytes for larger records, addressing and extra workspace after the proposed fixed-weight cuts. Upgrading a record to W48 adds 61,440 bytes, versus 131,072 for W64. A uniform W48 stride exceeds the budget. With two size classes and 16 new directory bytes per expert, the same budget allows 5,619 W48 upgrades with no extra workspace, 3,434 with 128 MiB, or 1,250 with 256 MiB. For matched-byte screening, 32 W48 upgrades have the same incremental record bytes as 15 W64 upgrades. These are sizing bounds. The current loader needs typed layout support and a held-out allocation study before these candidates can qualify for serving.

A separate CPU geometry and packet-ownership control charged 406,198,016 bytes for a 256-cell layer split evenly between W56 and W64, versus 422,975,232 bytes with a common W64 stride. The 16 MiB difference includes the same 399,104-byte auxiliary allocation in both arms. Both accepted at the exact byte threshold and refused one byte below it. A sparse witness verified the offsets of two actual records and their unchanged native down planes. It refused full-layer publication because the other 254 cells were unpopulated. These are incremental layout and ownership checks. A follow-up mapped all 256 layer-zero cells from the original native EDRL plus the two real W56/W64 exceptions. It checked every original CRC, each selected record's digest and the two original down planes. The three-class layout charged 454,055,680 bytes versus 454,432,512 with a common native stride, saving 368 KiB for these two exceptions. A real archived top-eight pick with both exceptions bound all eight keys and coefficients in original order. The CPU control refused missing cells and one-byte-short budgets. The guarded device witness loaded all 256 records in the typed layer, verified their selected hashes, and used the archived eight-pick route. Every selected expert's output matched its separate record launch, and the device weight and combine path matched independent ordered BF16 accumulation. The guard took 2.869 s. A separate CPU admission witness validated the EDRL descriptors and offsets for all 10,240 native keys and mapped the 10,238 native sources alongside the two verified substitutes. It emitted a complete relative-offset directory with inverse owners and format tags. The one-packet charge was 18,161,490,944 bytes, 366,336 bytes below the uniform native plan after metadata. A modeled 5,120 W56 plus 5,120 W64 split projected 1,840 MiB of expert-bank saving. Its missing encoded payloads refused publication. Misaligned extents, malformed descriptors, missing payloads and budgets one byte short also refused without partial output. The existing native allocator and static bank still assume one stride. A separate one-layer CUDA directory proof waited for record copies before uploading each directory. It gated consumers on directory upload completion and waited for readers before retirement. All 256 device readbacks matched in each of the native, padded mixed, typed mixed, and native rollback generations. Typed and padded outputs matched bitwise on the archived eight-expert route. The two native generations reproduced the original outputs. Explicit typed charge was 454,064,704 bytes including directory and diagnostics, compared with 454,441,536 bytes for the padded mixed layout. The observed allocator allocation was 455,091,712 bytes in both arms, and tracked live device bytes returned to zero. This check covers one layer. Deeper-layer bodies, full-bank publication and mixed-format serving remain open.

A separate deeper-layer cohort joined archived technical calibration routes and held-out coding routes after the prompts diverged. It fixed one full-attention layer and one linear-attention layer, then used calibration ranks to select two experts per layer. Native EDRL data for all four records matched the pinned NVIDIA checkpoint's 36 code, block-scale and global-scale spans. The 48 calibration and 32 held-out route coordinates retain the original ordered expert IDs. Two W56 gate/up records and two W48 down records would cost 6,201,344 bytes at the existing format widths, with one of each type per layer. Eight pinned original BF16 tensor ranges from the two official shards supplied 25,165,824 payload bytes. The local copies matched their recorded range sizes and digests. A sealed Flash tap driver links for both archived trajectories. The guarded technical run matched all 385 archived output IDs and captured all 48 selected BF16 mixed inputs and router coefficients. Verification checked expert membership against the canonical order in the historical trace while retaining the actual router order in the new capture. The guarded coding run also matched all 512 archived outputs and supplied its 32 held-out mixed inputs and route coefficients in the exact archived expert order. An independent verifier regenerated both capture receipts. The Gram build uses the technical inputs and the scorer reserves coding for the holdout. The actual calibration bundles encoded all four experts in W56 gate/up and W48 down. The scorer independently rebuilt all packed weights, bound each case to its frozen operand and actual BF16 route coefficient, and used the original BF16 weights as reference. Calibration chose the two W48 cells using only the technical conversation. The coding holdout had 32 contributions, eight per expert.

| Four-record allocation | Bytes | Coding relative L2 error |
| --- | ---: | ---: |
| Calibration-selected mix | 6,201,344 | 15.736% |
| Equal-byte swapped mix | 6,201,344 | 14.402% |
| Uniform W56 gate/up | 6,078,464 | 13.299% |
| Native | 7,094,272 | 12.145% |

Uniform W56 also beat all six tested two-W48 mixes on this holdout. The uniform W48 projection proxy produced 16.515% relative error at layer 7 and 16.725% at layer 24. Retain native experts. These comparisons apply to the sampled CPU weight-only path with BF16 boundaries and one held-out conversation. A broader serving-quality claim would require independent trajectories and actual device activation arithmetic. The selected coordinates do not measure error or speed.

### Combined gate/up and down records

A CPU screen combined the existing W56 gate and up planes with the W48 down plane in each expert. The packed gate and up tiles interleave in the original K-tile order. Down begins at byte 928,000. The last control ends at byte 1,326,340 before 4 KiB record alignment. Each of the six records fits the [20 GiB stride limit](#the-20-gib-test-case) with 64 MiB of hypothetical workspace.

Each row below pools the squared errors of routed expert contributions relative to their BF16 reference energy, then takes the square root. The two groups use their own frozen inputs. The screen uses CPU weight-only projections with BF16 boundaries.

| Held-out contributions | Native | W56 gate/up only | W48 down only | Both | Both with refitted down |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer 0, city tool and multilingual prose, 57 contributions | 8.487% | 7.776% | 7.319% | 6.571% | 6.478% |
| Layers 7 and 24, coding, 32 contributions | 12.145% | 13.299% | 16.679% | 17.337% | 17.286% |

Expert 116 supplied 46 of 57 layer-zero contributions. Its error fell from 8.472% native to 6.454% combined. Expert 93 went from 9.099% to 10.416%. All four deeper records lost to W56 gate/up alone. The down projections in that comparison used calibration activations from a different gate and up path.

A second pass refit the six W48 down projections on the actual W56 SwiGLU activations from the calibration split. It used 87 calibration contributions in layer zero and 12 per expert in the deeper layers. All 89 held-out inputs, routing weights, reference energies and earlier scores stayed fixed. The refit reduced error for each expert, but only expert 116 beat native at 6.365%. Expert 93 reached 10.228%. The four deeper experts ranged from 15.500% to 17.796%, each worse than W56 alone. Keep native experts. Refitting down alone does too little to justify a full conversion at this stride. The screen measures local arithmetic and leaves full-model quality and runtime admission untested.

### Published GSQ expert allocations

Six of the eight [GSQ-RCO allocations](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/tensor-allocation) fit **only if each layer can use its own stride**. The 20 GiB / 32K plan retains BF16 linears and head, host-mapped embedding, 4,096-row prefill, FP8 KV, the routing table and reserve. It leaves 13,663,444,736 bytes for expert records and any additional allocations. These estimates use the 40 text layers with 256 experts each. The released MTP block, n-gram file and other non-expert tensors are outside the replacement.

The calculation uses each projection's actual block type from the allocation and the [GGML block sizes](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/gguf-py/gguf/constants.py). Every plane already occupies a multiple of 4 KiB. The margin is before a layer directory, any new workspace and conversion costs. The fixed-stride column instead charges every record at the largest size in that release.

| Allocation | Bank with one stride per layer (bytes) | Margin (MiB) | Fixed-stride margin (MiB) | Released error | Same-format control error |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2_S | 10,078,912,512 | 3,418.476 | −169.524 | 32.851% | 43.123% |
| Q3_K_XXS | 10,548,674,560 | 2,970.476 | −169.524 | 33.692% | 47.056% |
| Q2_K_XL | 11,081,351,168 | 2,462.476 | −169.524 | 27.006% | 37.837% |
| IQ3_XXS | 12,108,955,648 | 1,482.476 | −169.524 | 16.232% | 28.025% |
| Q3_K | 12,635,340,800 | 980.476 | −4,409.524 | 20.464% | 26.307% |
| IQ3_S | 13,119,782,912 | 518.476 | −169.524 | 16.232% | 28.025% |
| Q3_K_XL | 14,793,310,208 | −1,077.524 | −3,289.524 | — | — |
| Q4_K_S | 16,944,988,160 | −3,129.524 | −4,249.524 | — | — |

The six feasible first-shard headers each had 911 tensor descriptors. Names, types, shapes and byte ranges were checked before reading 72 individual projection slices. The CPU replay used the same 32 coding contributions as the [combined trellis test](#combined-gateup-and-down-records), eight each from layer 7 experts 153 and 227 and layer 24 experts 125 and 198. Error is the square root of summed squared error in route-weighted contributions divided by summed original BF16 energy. All controls used the same BF16 arithmetic boundaries.

The same-format controls encoded each original BF16 projection with the [GGML reference encoder](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/ggml/src/ggml-quants.c) at exactly the released type and size. IQ2_XS and IQ2_XXS used uniform importance weights. Other controls omitted importance weights. The release advantage over these controls includes the effects of calibration and fitting. With Q3_K at layer 7, putting the larger plane on down gave 35.227% error under the reference encoder, versus 40.440% on gate or 38.006% on up at the same bytes. At layer 24 the released IQ3_S records scored 16.463% against 18.742% for released Q3_K at the same 1,351,680 bytes per record.

**Space-time framing.** Layer-specific strides save 1,652 MiB of padding for IQ3_XXS. A 32-byte descriptor for each layer would fit in one 4 KiB allocation. Loading these records still requires support for their actual formats and access patterns. On the four sampled experts the two IQ3 releases were byte-identical across all 12 projections. Both beat the 1,327,104-byte refit trellis control (17.286%) and trailed the 1,773,568-byte native control (12.145%) on every expert. The smaller IQ3_XXS bank leaves 964 MiB more room than IQ3_S, but the two allocations differ on 22 of 40 layers, none in this sample. This pilot establishes neither whole-model quality nor serving speed.

#### IQ3 layers with different formats

The first four records could not distinguish the two best IQ3 releases. A second screen froze three experts from the 22 layers where the published formats differ. Selection used route frequency on 384 development steps. A separate technical conversation diverged from that input at token index 479 and from the earlier coding input at index 16. The comparison uses only the 511 singleton decode inputs following the 512-token prompt. Independence here refers to local selection and previous evaluation. Upstream calibration data overlap is unknown.

An instrumented RTX 5090 run reproduced all 512 archived natural outputs with a BF16 head and FP8 KV. Each of 1,533 observed layer and position pairs retained its 2,048-word BF16 input, eight ordered expert IDs and eight BF16 routing coefficients. The chosen experts ran 795 times across 447 positions. A CPU replay used the same operands for all weights. The native column decodes the native weight values and does not include the serving kernel's activation quantization.

| Changed planes | Layer / expert | Contributions | IQ3_XXS bytes | IQ3_S bytes | Native error | IQ3_XXS error | IQ3_S error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate and up | 6 / 61 | 315 | 1,122,304 | 1,351,680 | 11.629% | 24.393% | 17.336% |
| Down | 35 / 58 | 367 | 1,236,992 | 1,302,528 | 13.276% | 27.978% | 22.228% |
| All three | 10 / 6 | 113 | 1,073,152 | 1,351,680 | 11.592% | 27.721% | 17.669% |
| Pooled | Three records | 795 | — | — | 13.204% | 27.835% | 22.026% |

The two releases had byte-identical down weights at layer 6 and byte-identical gate and up weights at layer 35. Starting with the layer 10 IQ3_XXS record, replacing only gate and up with IQ3_S reduced the error to 21.815%. Replacing only down reduced it to 24.568%. Replacing all three reached 17.669%. IQ3_S had lower squared output error than IQ3_XXS on every selected contribution. Layer 35 accounted for 95.36% of the reference energy, so its result dominates the pooled relative L2.

**Space-time framing.** The smaller release saves 964 MiB across all 40 layers at a clear cost on these three records. Preserve IQ3_S as the stronger local quality control where its 518.476 MiB of unused capacity covers any new overhead. Neither release fits a common maximum stride. The comparison measures weight error on one conversation and leaves the model's downstream behavior and device cost unmeasured.

### Mixed bank capacity at 20 GiB

The 5,120 W56 and 5,120 W64 split keeps native down projections. Its projected 16,231,956,480 bytes save 1,840 MiB relative to native, yet exceed the [BF16 budget](#the-20-gib-test-case) by 2,449.52 MiB before directory changes or scratch. Even with all five proposed fixed-weight cuts the shortfall is 310.59 MiB. Encoding the entire split cannot qualify it for this placement.

A smaller baseline would have to change both projections. Extrapolating the six [combined records](#combined-gateup-and-down-records) to all 10,240 keys uses 13,589,544,960 bytes. Keep the existing 123,136-byte address table in the plan and add the measured 10,240 format bytes and 256 bytes of bounds. That leaves 73,889,280 bytes for larger records and any new buffers. Each column below spends that allowance on one kind of exception.

| Extra workspace | Maximum native exceptions | Maximum W56 gate/up with native down | Maximum W64 gate/up with native down |
| ---: | ---: | ---: | ---: |
| 0 MiB | 165 | 383 | 228 |
| 64 MiB | 15 | 35 | 20 |
| 128 MiB | Base bank exceeds cap | Base bank exceeds cap | Base bank exceeds cap |

Each upgrade costs 446,464, 192,512 or 323,584 bytes, respectively. With 64 MiB of additional workspace the native exceptions could cover at most 0.15% of keys. These upper bounds assume that the directory can represent the combined format and exclude any additional pool rounding or simultaneous staging. Five of the six sampled combined records lost to native after refitting down. Those records were selected for coverage and cannot estimate how many exceptions the full model would require. Keep native experts for serving.

#### Which demands fit the exceptions?

The 20 GiB cap limits exceptions across the entire model. Rank all 10,240 layer and expert combinations together by frequency in the first 192 steps of the 3,964-token trace. Break ties by layer and then expert ID. Freeze that list for the remaining 192 steps (61,440 demands) and for a separate 512-token coding prompt with 83 single-token decode steps (26,560 demands). The [per-layer control](#what-the-trace-says-about-mixed-dispatch) reproduced all five previous coverage and mixed-dispatch rates.

| New workspace | Exception format | Keys | Later demands covered | Later layer-steps mixed | Coding demands covered | Coding layer-steps mixed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 64 MiB | Native | 15 | 3.42% | 25.53% | 1.69% | 13.10% |
| 64 MiB | W64 gate/up, native down | 20 | 4.55% | 31.33% | 2.40% | 17.17% |
| 64 MiB | W56 gate/up, native down | 35 | 6.70% | 41.17% | 3.62% | 25.06% |
| None | Native | 165 | 19.17% | 68.72% | 10.22% | 50.57% |
| None | W64 gate/up, native down | 228 | 22.92% | 74.31% | 12.14% | 55.27% |
| None | W56 gate/up, native down | 383 | 31.54% | 84.54% | 16.79% | 65.60% |

**Space-time framing.** With 64 MiB reserved, the 15 native exceptions span 14 layers. They handle 2,104 later demands in 1,961 mixed packets and 448 coding demands in 435 mixed packets. No eight-expert packet uses these exceptions alone. Even choosing the best 15 independently after seeing every demand could cover only 3.98% and 3.42%, respectively. Just three of the coding prompt's most frequent 15 keys appear in the frozen set.

Wider exceptions can preserve selected contributions, but frequency alone cannot establish quality. The counts assume the baseline's routes, ignore extra staging and charge no time for split packets. The six-record baseline already missed its quality test. These data give no basis for changing the native format.

## Split prefill check

The 33-token control and a 17+16 split produced identical hidden outputs across all 40 layers and identical prompt and forced-continuation logits. With the same input, placement and workspace, 16+16+1 changed the greedy prompt choice. The first 32 rows still matched. At the singleton tail the embedding, pre-block stream and first GDN input agreed. The first measured divergence was the layer-zero QKV projection. GDN output differed in 40 of 2,048 values and the following MoE input in 607 of 2,048. The n-gram embedding runs before zero-based layer one. The earlier layer-zero trace label incorrectly suggested PLE had already run.

A first recurrence experiment was refused for missing chunk workspace. The corrected rows-mode experiment restored the greedy choice while leaving 4,747 of 8,192 layer-zero tail values different. The full prompt and continuation logits both failed equality. Prompt KL against unsplit remained 0.67756. Reject the recurrence-only change.

Using the tensor-core projection path for the singleton's layer-zero QKV, Z and output restored that prompt layer and both convolution frontiers bitwise. The first remaining prompt difference moved to layer one, with 3,322 changed BF16 values. Prompt KL fell from 0.79750 to 0.28794 but greedy selection still differed from unsplit.

With layer zero corrected, the layer-one stream immediately after the n-gram embedding matched. The first recorded difference was one BF16 value at the GDN input, followed by 120 changed QKV values and 21 changed Z values. The following scratch controls kept the 33-token input, FP8 KV and 16 + 16 + 1 prompt partition fixed. KL is from the unsplit prompt to the candidate.

| BF16 projection arithmetic matched to contiguous prefill | First differing prompt layer at the tail | Prompt KL | Greedy prompt choice |
|---|---:|---:|---|
| Layer zero only | 1 | 0.28794 | Changed |
| Also layer-one attention hyperconnection mixing | 1 | 0.62774 | Changed |
| Also layer-one GDN QKV, Z and output | 2 | 1.31443 | Changed |
| All eligible singleton prompt projections across the model | None | 0 | Matched |

Matching the hyperconnection projections restored the GDN input, leaving 14 changed QKV values and one changed Z value. Correcting those projections and the layer-one output restored every recorded layer-one prompt value but increased prompt KL. Fixing more early layers did not predict end-to-end agreement.

The model-wide diagnostic switched 522 of 642 recorded BF16 projections at the singleton prompt position and none on the forced decode step. All 40 recorded prompt layer outputs and the raw prompt logits matched bitwise. The forced next step still ranked the same token first, yet 149 layer-zero values and 245,094 logit entries differed. KL was 0.00015637.

**The remaining difference crossed the prompt boundary in the recurrent state.** With scalar recurrence on the final prompt row, 197,710 of 524,288 values differed in the layer-zero FP32 recurrent matrix, with relative L2 error 8.08 × 10⁻⁸. The convolution history and the next step's recurrence inputs matched. One BF16 recurrence output value changed before gated normalization.

The successful scratch control kept the matched BF16 projection paths and used the C8 recurrence kernel for the aligned singleton prompt in all 30 GDN layers. Each ran C8 on 16, 16 and one prompt row, then scalar recurrence on the forced decode row. The layer-zero recurrent matrix, convolution history, all 40 layer outputs at all 34 positions and both 248,320-entry score vectors matched unsplit bitwise.

The local implementation at `4a288f9d` repeated the split and unsplit comparison on the normal request path with instrumentation, FP8 KV, a 20 GiB plan, a 2,048-row workspace and no prefix reuse. All recorded layers and both raw logit vectors matched. Disabling the selector in the test harness reproduced the mismatch, with 247,024 differing prompt logits and KL 0.79750. This establishes exact agreement on one short fixture. The clean binary also matched both archived eight-token continuations at 7,937 and 8,193 prompt tokens, under both chunk schedules with FP8 KV and with NVFP4 KV, the default at the time of that test. The first placement checker recognized only the FP8 startup text. A separate offline audit validated the NVFP4 reservations, fills, IDs and teardown against its archive. These longer runs establish emitted-ID agreement only.

### Full-vocabulary reference checks

A fresh RTX 5090 control used the same [NVIDIA NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) with three execution paths. The two vendor paths recompute each complete prefix. One uses the BF16 attention readout. The other emulates the packed FP8 QSA readout, including its reduction order. Native uses an incremental FP8 KV cache, a BF16 head, a 20 GiB device limit and a 2,048-row prefill workspace. Each score row includes all 248,320 entries before any mask forces the next token.

The prompt asks for 17 times 23 with reasoning off. The forced IDs 16 and 22 spell the opening digits of “17”. This tests scores at common prefixes. It does not test a final arithmetic answer.

| Prefix | BF16 readout winner | Packed readout winner | Native winner | BF16 → packed KL | BF16 → native KL | Packed → native KL |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 33 prompt tokens | 550 (`##`) | 16 (`1`) | 16 (`1`) | 1.241901 | 0.639223 | 0.703844 |
| Same prompt plus ID 16 | 22 (`7`) | 22 (`7`) | 22 (`7`) | 0.000061 | 0.000076 | 0.000136 |

All KL values are in nats, with the left distribution as reference. At the prompt, packed and native assign similar probability to the winner (49.3% and 47.8%). Their probabilities for `#` are 3.15% and 28.97%. After forcing `1`, all three assign more than 99.96% to `7`. The lower KL on that step reflects a concentrated distribution and does not establish general agreement.

The two packed vendor rows and both native rows individually reproduced their respective archives bit for bit. A second native pass also repeated both rows exactly. Forcing `#` instead left the prompt unchanged and changed 247,622 of the next row’s BF16 words. Recomputing all 34 tokens on native changed 245,419 words relative to incremental decode, with incremental-to-recomputed KL of 0.000026. Packed vendor to recomputed native gave 0.000260. Neither comparison explains the much larger difference on the initial 33-token prompt.

**Space-time framing.** Recomputing the full prefix avoids incremental cache ownership but changes the operation shapes. Separating that choice from the attention readout and the checkpoint makes it possible to test each source of drift. Both BF16 and packed readouts here still use quantized weights. The [original BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) requires its own reference.

#### Three new forced continuations

Three authored conversations fixed both the user messages and teacher continuations before capturing any candidate scores. The 41 next-token positions include each final stop token. The earlier arithmetic check is excluded. The native and NVIDIA reference runs used identical input IDs, a common tokenizer and reasoning disabled. At step *i*, the model consumes the prompt and the first *i* teacher tokens, then scores the next teacher token. It never sees that token in its input. Results pool positions, giving longer replies more weight.

| Reference → candidate, both using NVFP4 weights | Same top token | Mean KL | Median KL | p95 KL | p99 KL | Maximum KL | Mean change in teacher NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vendor BF16 readout → vendor packed | 38/41 | 0.09339 | 0.00647 | 0.32173 | 1.13919 | 1.51062 | +0.04724 |
| Vendor packed → native | 36/41 | 0.09552 | 0.02654 | 0.27568 | 0.87707 | 1.26165 | +0.00839 |
| Vendor BF16 readout → native | 37/41 | 0.14308 | 0.03843 | 0.32892 | 1.78169 | 2.38119 | +0.05563 |

KL and negative log likelihood (NLL) use natural logs over all 248,320 scores. Positive NLL change means the candidate assigned less probability to the teacher on average in log space. Percentiles interpolate between ordered observations. The teacher is a fixed continuation, one of many possible responses. With three conversations, these are diagnostic measurements.

| Vendor packed → native | Prompt tokens | Same top token | Mean KL | Maximum KL | Mean change in teacher NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thermal expansion | 46 | 10/13 | 0.06279 | 0.30020 | −0.24622 |
| Spanish prose | 43 | 16/18 | 0.16201 | 1.26165 | +0.06898 |
| Compact JSON | 44 | 10/10 | 0.01838 | 0.17524 | +0.23030 |

On the first JSON step all three paths favored a Markdown fence. The requested JSON opening `{"` had probabilities of 43.78%, 0.669% and 0.091% under the vendor BF16 readout, vendor packed and native paths. The ten matching top choices on this forced trajectory cannot establish schema compliance. On the third Spanish step, packed and native both preferred “pública”. The probability of “presta” was 36.45% on packed, while native placed it outside the top three.

**Space-time framing.** Each vendor evaluation rebuilt the entire prefix. Native added one token to existing state. The packed-to-native comparison includes both the execution schedule and the implementation of attention and recurrent updates. A shared top choice can hide substantial probability changes. Use the full score rows alongside natural generation when evaluating a new configuration.

<details>
<summary>Exact prompts, forced continuations and token IDs</summary>

Each request has one user message. The [Qwen4 tokenizer](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) used `reasoning_effort="off"` and `add_generation_prompt=true`. The prompt IDs below include the system and assistant markers. Feed these IDs directly without another chat template.

| Case | User message | Forced text |
| --- | --- | --- |
| Arithmetic check | What is 17 times 23? | `17` |
| Thermal expansion | A brass rod expands when warmed. What happens to its density if its mass stays fixed? Answer in one sentence. | `Its density decreases because the same mass occupies a larger volume.` |
| Spanish prose | En una frase breve, explica por qué una biblioteca pública puede prestar el mismo libro a muchas personas. | `Una biblioteca puede prestar el mismo libro por turnos, cuando cada lector lo devuelve.` |
| Compact JSON | Return only compact JSON with keys "ok" and "count" for a successful scan of seven records. | `{"ok":true,"count":7}` |

The first case stops after two digits. The other three include the final message terminator (ID 248046) as a target. For target index *i*, take the score vector at zero-based input position `len(prompt) + i - 1`, before feeding that target. For top-token agreement, break ties by smaller token ID.

```json
[
  {
    "case": "canary",
    "prompt": [248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,3710,369,220,16,22,2942,220,17,18,30,248046,198,248045,74455,198,248068,248069],
    "targets": [16,22]
  },
  {
    "case": "mechanical",
    "prompt": [248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,32,34844,19964,50110,948,78911,13,3437,8311,310,1141,16940,413,1141,2973,25710,8097,30,21134,303,799,11316,13,248046,198,248045,74455,198,248068,248069],
    "targets": [34925,16940,40664,1521,279,1788,2973,73165,264,7875,7867,13,248046]
  },
  {
    "case": "spanish",
    "prompt": [248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,1642,4931,87222,94059,11,175934,4018,40883,4931,193133,84918,20047,200912,637,34704,49293,264,61314,30391,13,248046,198,248045,74455,198,248068,248069],
    "targets": [61930,193133,20047,200912,637,34704,49293,4018,2404,428,11,25505,18292,210276,750,92263,13,248046]
  },
  {
    "case": "json",
    "prompt": [248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,5423,1132,16338,4566,440,6679,328,547,1,321,328,1767,1,364,264,6635,8307,314,7840,7189,13,248046,198,248045,74455,198,248068,248069],
    "targets": [4754,547,763,1802,1288,1767,763,22,92,248046]
  }
]
```

</details>

#### Recomputing each native prefix

One more RTX 5090 run rebuilt each of the 41 native prefixes as a fresh prompt. The requests consumed 2,088 tokens in total. All three first score rows matched the original native captures bit for bit, as expected before any continuation. The first offline reducer had treated raw BF16 words as integer scores. A corrected reducer widened them to FP32 before arithmetic and compared the raw words directly for equality. Direct byte checks and independent recomputation confirmed the corrected result using the same device captures.

| Reference → candidate | Same top token | Mean KL | Maximum KL | Mean change in teacher NLL |
| --- | ---: | ---: | ---: | ---: |
| Vendor packed → native recomputed | 37/41 | 0.09751 | 1.22671 | +0.02189 |
| Native recomputed → native incremental | 38/41 | 0.03544 | 0.25430 | −0.01350 |
| Vendor packed → native incremental | 36/41 | 0.09552 | 1.26165 | +0.00839 |

**Space-time framing.** Rebuilding the prefix changes matrix shapes and uses prefill arithmetic throughout. At zero-based Spanish position 44, packed-to-native KL stayed at 1.22671 nats with recomputation, compared with 1.26165 for incremental decode. Native recomputed-to-incremental KL there was 0.04346. At position 52 that last comparison peaked at 0.25430, with token 25 leading after recomputation and 11 leading with incremental decode. Incremental execution changes the result on some prefixes. It cannot account for most of the cross-engine gap at position 44. The comparisons use the same quantized checkpoint throughout.

The vendor BF16 readout with the same NVFP4 weights gave 0.97831 nats against native recomputation at Spanish position 44. All four paths ranked “pública” first. Its probability ranged from 46.81% on packed vendor to 80.22% on full native. Shifting the vendor and native comparison by a position in either direction raised KL above 8.8 nats. The difference cannot be assigned to individual operations by subtracting KL values.

A separate route trace on the 33-token arithmetic control shows how an attention change can affect later work. Switching only the vendor readout between BF16 and packed FP8 preserved all selected expert sets in layers 0–2. The first QSA layer, layer 3, changed the set at three of 33 positions. Across all 40 layers, 789 of 1,320 sets differed. Appending one forced token under the same packed policy preserved every original ordered expert ID and routing coefficient. The Spanish runs did not record equivalent per-layer routes. These controls cannot identify the first differing operator on that input.

#### Which weights differ between the checkpoints?

The [original BF16 model](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) and [NVIDIA export](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22) differ in two parts of the text model. An offline check verified all 33 original shards and four NVIDIA shards against their respective SHA-256 inventories. The tokenizer files and text configurations matched. The comparison excludes vision and multi-token prediction, which were inactive in these requests.

| Text weights and buffers | Original bytes | NVIDIA bytes | Observation |
| --- | ---: | ---: | --- |
| Common tensors | 5,650,704,920 | 5,650,704,920 | All 894 matched byte for byte, including the embedding, output head, shared experts and routers |
| Routed experts | 64,424,509,440 | 18,119,639,040 | Packed BF16 projections versus separate NVFP4 projections and scales |
| PLE n-gram tables | 40,960,917,504 | 20,480,458,756 | 128 BF16 shards versus 128 E4M3 shards and one FP32 scale |

The four longest input histories contain 205 tokens in total, ending just before the last target in each case. All 3,280 ordered n-gram lookups matched across checkpoints. After deduplication, all 2,120 rows differed in at least one element. The NVIDIA reference multiplies by 0.005126953125 in FP32 and rounds to BF16. Of the 271,360 values, 253,811 differed from the originals. The root mean square error was 0.006582, or 2.643% of the original root mean square magnitude. The largest absolute error was 0.0390625. These statistics give each distinct row equal weight.

**Space-time framing.** Only 542,720 bytes of original n-gram values were needed for these prefixes. Holding the row addresses fixed permits a direct check of table precision with the same expert operators. A comparison between the two released checkpoints alone also changes the routed experts and their arithmetic.

#### Arithmetic check with original BF16 weights

The original checkpoint ran one decoder layer at a time on the same RTX 5090. Both settings recomputed each complete prefix with the [same Transformers revision](https://github.com/huggingface/transformers/tree/f49b28caecaa62d8ada68f639d06aad8b2aea7b6) and PyTorch 2.15.0. One setting used eager BF16 attention. The packed setting emulated FP8 K/V in all ten QSA readouts, including rounding the globally normalized probabilities. It kept the original BF16 weights. Native used incremental FP8 KV with the NVIDIA export and a BF16 head.

| Weights and execution | Probability of `1` at the prompt | Top token | KL at prompt | KL after forcing `1` |
| --- | ---: | --- | ---: | ---: |
| Original, eager BF16 | 67.29% | `1` | 0 | 0 |
| Original, packed | 63.74% | `1` | 0.062756 | 0.000014 |
| NVIDIA, BF16 readout | 6.86% | `##` | 1.779034 | 0.000058 |
| NVIDIA, packed | 49.34% | `1` | 0.158583 | 0.000101 |
| Native | 47.77% | `1` | 0.525582 | 0.000029 |

A separate CPU control fed identical synthetic BF16 inputs to the two packed reference implementations. At all 20 distinct prefix lengths across the four fixtures (33, 34 and 43–60), packed K/V bytes, expanded FP16 values, FP16 probabilities and BF16 output bits matched. Changing one V input changed both its encoding and the output at every length. This checks the two emulators on those inputs. The serving kernels use a different online reduction.

Each KL uses the original eager BF16 distribution as reference. After forcing `1`, every path assigned at least 99.96% to `7`. On the first step, packing the attention readout changed the NVIDIA winner but kept the original winner. This illustrates why a BF16 readout of the NVIDIA checkpoint cannot stand in for a BF16 model.

To check the n-gram contribution, a separate run kept NVIDIA's routed expert weights, activation quantization and execution path. It supplied only the corresponding original BF16 n-gram rows at the same addresses. With the BF16 readout, the probability of `1` rose from 6.86% to 11.87% and `##` remained first. With packed attention it rose from 49.34% to 63.13% and `1` remained first. The original model with packed attention assigned 63.74% to `1`. Despite the close probabilities for that token, KL over the full vocabulary from the packed original model to the substituted path was 0.40567 nats, up from 0.17625 with NVIDIA's own table.

**Space-time framing.** Layer streaming allowed one full pass to score both attention settings. The reference recomputed the exact causal histories without padding, generation or reuse of KV state. Its runtime includes streaming the weights from storage and is unsuitable as a serving speed comparison.

#### Full BF16 comparison across three conversations

Native agreed with the original BF16 model on **38 of the 41 next-token choices**. The disagreements were the first token of the mechanics response (`Since` versus `When`), the first token of the Spanish response (`Por` versus `Una`) and the verb at Spanish offset 15 (`devuelve` versus `termina`). The earlier two arithmetic positions are excluded throughout. Native and original BF16 chose the same opening token on just one of three prompts (mean KL 0.30190 nats). After at least one forced token they agreed on 37 of 38 positions (mean KL 0.06049).

| Reference → candidate | Same top token | Mean KL | Median KL | p95 KL | p99 KL | Maximum KL | Mean change in teacher NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original BF16 → original packed | 39/41 | 0.02774 | 0.00719 | 0.11695 | 0.22567 | 0.25706 | −0.00389 |
| Original BF16 → NVIDIA BF16 readout | 38/41 | 0.08682 | 0.01457 | 0.38416 | 0.44948 | 0.46209 | −0.00137 |
| Original packed → NVIDIA packed | 37/41 | 0.05006 | 0.00943 | 0.14839 | 0.42835 | 0.47630 | +0.04976 |
| Original BF16 → NVIDIA packed | 39/41 | 0.04400 | 0.00835 | 0.16077 | 0.48197 | 0.65927 | +0.04587 |
| Original packed → native | 38/41 | 0.07485 | 0.01184 | 0.33444 | 0.48373 | 0.57318 | +0.05815 |
| Original BF16 → native | 38/41 | 0.07816 | 0.01629 | 0.31600 | 0.47313 | 0.52664 | +0.05426 |

All five paths scored the [same frozen positions](#three-new-forced-continuations) over the full vocabulary. KL is directional and the rows cannot be added. Both native and original BF16 picked the teacher token on 30 of 41 steps. Mean teacher NLL was 1.47508 nats on the original and 1.52934 on native.

| Original BF16 → native | Same top token | Mean KL | Maximum KL | Mean change in teacher NLL |
| --- | ---: | ---: | ---: | ---: |
| Thermal expansion | 12/13 | 0.04944 | 0.31600 | −0.16475 |
| Spanish prose | 16/18 | 0.13079 | 0.52664 | +0.04051 |
| Compact JSON | 10/10 | 0.02075 | 0.14369 | +0.36372 |

The first JSON token alone changed teacher NLL by +3.35052 nats. Both models favored a Markdown fence, but the probability of the requested opening `{"` fell from 2.596% to 0.091%. Omitting that position as a sensitivity check changes the pooled NLL difference from +0.05426 to −0.02815. The primary result keeps all 41 positions. Three short examples cannot establish a general quality ranking or successful free-running JSON.

**Space-time framing.** Each original-model pass streamed one layer at a time and evaluated up to four independent prefixes in both modes before discarding the layer. This reused weights without changing the sequence shape or carrying state between prefixes. The 14 processes took 38.1–44.1 seconds each and recorded 960.2 GB of aggregate reads on the source device. Their 22 GiB process groups reached the memory limit with file cache, without out-of-memory events. The scorer checked each input prefix and the exact bytes of each vocabulary row. Independent FP64 reductions over all 860 directed comparisons differed by at most 1.31 × 10⁻¹⁰ nats due to summation order.

#### Changing only the n-gram rows

Restoring the [original n-gram values](#which-weights-differ-between-the-checkpoints) on the NVIDIA path increased mean divergence from the original model in both attention modes. The effect on the supplied continuations depended on the readout. With packed attention their mean negative log likelihood fell. With eager BF16 attention it rose.

Each row compares distributions at the same 41 forced positions. The arithmetic check stays separate. **Substituted** uses the NVIDIA expert weights, activation quantization and operators, with the original BF16 values at exactly the consumed n-gram addresses. NVIDIA uses its own tables. Original uses the full Qwen checkpoint. The attention setting stays fixed within each row.

| Attention | Reference → candidate | Same top token | Mean KL | Maximum KL | Mean change in teacher NLL |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager BF16 | NVIDIA → substituted | 36/41 | 0.12374 | 0.79790 | +0.05380 |
| Eager BF16 | Original → NVIDIA | 38/41 | 0.08682 | 0.46209 | −0.00137 |
| Eager BF16 | Original → substituted | 35/41 | 0.13638 | 1.16706 | +0.05243 |
| Packed | NVIDIA → substituted | 38/41 | 0.08861 | 0.47017 | −0.12346 |
| Packed | Original → NVIDIA | 37/41 | 0.05006 | 0.47630 | +0.04976 |
| Packed | Original → substituted | 36/41 | 0.11330 | 0.68179 | −0.07370 |

The substitution brought 20 of 41 distributions closer to the original in forward KL with eager attention and 13 of 41 with packed attention. In each setting one changed winner returned to the original choice. Four others moved away with eager attention and two with packed attention. The original-to-substituted comparison still changes expert weights, activation arithmetic and operators together. KL values are in nats and cannot be summed to assign shares of the total difference.

The JSON opener illustrates the difference between following the teacher and matching the original. With eager attention, the probability of `{"` rose from 43.78% to 73.10% on substitution, displacing the Markdown fence. The original model assigned it 2.60%. With packed attention it rose from 0.67% to 18.24%, and the fence stayed first. At Spanish offset two, the eager paths all favored `pública`, yet the teacher token `puede` fell from 15.74% to 0.51% on substitution.

**Space-time framing.** The four fixtures used 2,120 distinct rows. The test supplied only those original values and checked the ordered lookups at each position. Replaying unchanged values at the arithmetic prompt and final Spanish position reproduced all four baseline score vectors byte for byte. The two substitutions produced 86 full-vocabulary vectors across the 43 positions. These short forced prefixes provide no evidence of a general quality gain that would justify doubling the table footprint.

##### How the rest of the model changes the table effect

With Qwen’s original expert weights and eager BF16 attention, substituting the NVIDIA n-gram values preserved **all 41 top choices**. The teacher still lost probability on average. On the NVIDIA expert path, making the same table change moved five top choices and increased the teacher’s average log probability.

The comparison below always starts with Qwen’s original BF16 table and ends with NVIDIA’s E4M3 values scaled and rounded to BF16. Each row keeps the routed expert weights, activation arithmetic, operators and attention setting fixed. The NVIDIA rows reverse the table change in the preceding experiment. Their forward KL was recomputed with the original table as reference.

| Attention | Expert path | Same top token | Mean KL (nats) | Mean teacher NLL change (nats) | Without the first JSON position |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager BF16 | Qwen BF16 | 41/41 | 0.02019 | +0.07727 | +0.02042 |
| Eager BF16 | NVIDIA NVFP4 | 36/41 | 0.11157 | −0.05380 | −0.06796 |
| Packed FP8 | Qwen BF16 | 38/41 | 0.02544 | +0.16619 | +0.10168 |
| Packed FP8 | NVIDIA NVFP4 | 38/41 | 0.11047 | +0.12346 | +0.04392 |

The last column keeps 40 positions as a sensitivity check. On the eager Qwen path, the teacher’s JSON opener went from 2.596% to 0.247% probability while the Markdown fence stayed first. With packed attention both paths changed three choices, but only the opening mechanics position changed on both. There the original packed Qwen model tied IDs 4,350 and 12,189. The scorer chooses the smaller ID on ties. Crediting any shared maximum raises packed Qwen agreement to 39/41.

Subtracting the table’s NLL effect on the Qwen path from its effect on the NVIDIA path gives −0.13107 nats with eager attention and −0.04273 with packed attention. The two effects had opposite signs on 16 of 41 eager positions and 17 of 41 packed positions. This comparison includes the interactions with expert weights, activation quantization and execution together. It cannot isolate a single operator. These three conversations provide no general quality ranking.

**Space-time framing.** The 11 passes reused each streamed layer across both attention settings and both sets of lookup values. All 86 unchanged full-vocabulary rows matched the earlier Qwen captures bit for bit, including two arithmetic positions per setting. All 86 substituted rows changed. Independent reductions over every pair agreed within 1.46 × 10⁻¹⁰ nats. The test changes only the values supplied at the 2,120 consumed addresses. It does not measure a serving speedup.

<details>
<summary>Reproducing the nine score comparisons</summary>

Use the [frozen prompt and teacher IDs](#three-new-forced-continuations) in arithmetic, mechanics, Spanish and JSON order. Append each score row in target order, with vocabulary IDs increasing from 0 to 248,319. Hash only the little-endian BF16 words. Each SHA-256 covers 43 rows and 21,355,520 bytes. The teacher counts and means below exclude the two arithmetic positions.

| Expert path | N-gram table | Attention | Teacher first | Mean teacher NLL (nats) | Score SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| Qwen BF16 | Qwen | Eager BF16 | 30/41 | 1.47508 | `fd38422498968f4d6415f0e9e6255ba94ebf21532298bedbe0c656e173f740b2` |
| Qwen BF16 | Qwen | Packed | 29/41 | 1.47119 | `96c15c805a97465f4ea2a9463790a92799e1e890c8203dd493950f8e38625572` |
| Qwen BF16 | NVIDIA | Eager BF16 | 30/41 | 1.55235 | `4bdcdf9492ef3ed48a77e8830f7b94d28d769e3889a22bb8c9b85bc5279b235f` |
| Qwen BF16 | NVIDIA | Packed | 30/41 | 1.63738 | `6d5d6f643e2c18c1297680aeaffc0c10a4aab70fb37c1cf1dca4ec3dba7d6839` |
| NVIDIA NVFP4 | Qwen | Eager BF16 | 29/41 | 1.52751 | `524f0ef48c0db45f14343ac80e4dae1f4061644d4687774b2f3299427314b422` |
| NVIDIA NVFP4 | Qwen | Packed | 30/41 | 1.39749 | `c578cfe5fffbe1101c2d5405ebe471db7cc81514ef8f551923c8544c24151c4d` |
| NVIDIA NVFP4 | NVIDIA | Eager BF16 | 30/41 | 1.47371 | `e106326701c3e179858147ae51e5224dfe155eb73e86f5263c31a10ffa7eb883` |
| NVIDIA NVFP4 | NVIDIA | Packed | 29/41 | 1.52095 | `399cb2b358c27935b30af463df8d40b13aea24058023944912d14006b5a6a0ea` |
| Euhedral NVFP4 | NVIDIA | Native incremental FP8 KV | 30/41 | 1.52934 | `88b5605f89dc4e3cf35cd493d892dfe4ab170b1063884cc322de3f2b9e10a3f4` |

</details>

### Wide prompt boundaries

The [7,936-row candidate](execution.md#adaptive-prefill-results) borrowed a 256-row page to split 7,937 tokens into 7,680 + 257. It preserved the original singleton for 8,193 tokens as 7,936 + 256 + 1. Both eight-token continuations matched the corresponding 4,096-row controls with FP8 KV and with the then-default NVFP4 KV. The current package defaults to FP8 KV. FP8 used preloaded banks. NVFP4 loaded 9,518 records during the first request and nine during the second at both widths.

The 16,384-row prototype on `60292d33` preserved the 16,385-token continuation but diverged on generated token seven for 16,401 prompt tokens. The failing split was 16,384 + 17 against a 7,936 + 7,936 + 529 control. Timing stopped at this failure. On `56cc69bd`, borrowing a page changed the split to 16,128 + 273. Both eight-token continuations then matched, including the 16,384 + 1 case.

The wider-prompt checks measured greedy output IDs. Verify raw logits, retained state and the next decode step across partitions before using these cases to establish precision equivalence.

### NF4 host PLE screen

A separate exact-storage screen sampled 128 MiB across all 128 FP8 n-gram shards. Each sampled 4 KiB block round-tripped to the original bytes. Dense level-one compression saved 16.61% including a compact index, projecting about 15.91 GiB from the 19.07 GiB table. This exceeds the 12 GiB host cap before charging other allocations. Only 16.85% of the densely packed sampled blocks stayed within one 4 KiB page, averaging 1.832 pages per independent lookup. The encoded blocks ranged from 3,367 to 3,651 bytes, so sector-aligned placement kept one block per page and added index space. This is a layout footprint screen. The existing row-aligned FP8 file remains the serving path. A separate 32 MiB screen used 4-, 8- and 16-row independently decodable groups and required each encoded group to fit in one 4 KiB page. Even though the compressed payload was smaller, all three page-aligned layouts used the same 8,192 data pages as raw and added 64–256 KiB of offsets. Keep the row-aligned file.

The promoted lookup was reconstructed for the archived 32,612-token prompt and the 127 output IDs that are fed back. It made 523,824 record requests spanning 284,522 distinct IDs. The CPU quantization screen compared 3,072 exact scaled FP8 records sampled across all 128 shards and three reuse strata. Positive controls covered n-gram EOS and signed wrapping, decode values and nibble packing.

| NF4 group size | Packed bytes per record | Projected table GiB | Frequency-weighted relative RMSE |
|---:|---:|---:|---:|
| 32 | 72 | 10.73 | 8.78% |
| 64 | 68 | 10.13 | 9.25% |
| 128 | 66 | 9.84 | 9.57% |

The FP8 control is 128 bytes per record and 19.07 GiB. Group32 reduced distinct 4 KiB pages by 0.84% on this fixture while preserving the request count. A page-aligned layout that prevents straddling reduced the distinct-page count by 2.18%, using 10.90 GiB. Group128 crossed the pinned pool boundary at 7,936 prompt rows, from eight 2 MiB loans to eight 1 MiB loans. Padding records to 16-byte alignment would erase that crossing.

The planner models a pinned table only when the full expert store fits in host RAM. Group32 lowers that projected resident threshold to about 28.62 GiB before runtime workspace, from 36.96 GiB with FP8. The Flash-Next loader used in that capacity study refused both an eagerly resident host expert bank and the pinned n-gram table. The later [18 GiB host cache](execution.md#demand-filled-banks-at-16-and-18-gib) fills expert slots on demand. It leaves the n-gram table on disk. At 12 GiB both stores use the artifact, with the same projected device slot count after conversion. A linear upload model would save about 1.10 ms from the prior 2.517 ms trace, before expansion and record quality are considered. This CPU test measures record distortion and projected bytes, with model quality and serving cost still open.

## Calibration and search order

1. Pin BF16, NVIDIA, tokenizer, chat template and draft revisions. Keep prompt IDs fixed. Compare BF16 reference, matched FP8-KV reference, current served target, and candidate on identical teacher-forced prefixes. Resolve unexplained reference drift before interpreting small changes.
2. Build real input statistics for code, agent tool calls, reasoning on and off, prose and multilingual uses. Track coverage by layer, expert, gate/up versus down and routed weight. Oversample sparse experts for fitting, then evaluate at natural frequencies. Compare [MoEQuant](https://arxiv.org/abs/2505.03804) with [FEED](https://arxiv.org/abs/2612.29854) for starved experts.
3. Preserve the deployable scale constraints. Compare least-squares, activation-weighted scales, GPTQ error feedback and [CHALICE](https://arxiv.org/abs/2612.04850) or [H-Scale](https://arxiv.org/abs/2608.28113). Basalt reports KL 0.1029 to 0.0966 with the same IQ4_NL table after adding error feedback. That is a better isolation than comparing two different table formats. Refit down on actual quantized intermediates. Avoid double quantization from NVFP4.
4. Use [Q-Strata](https://arxiv.org/abs/2608.30564) to prune dominated within-layer choices, then the Dense [RCO](https://arxiv.org/abs/2605.00649) approach to search whole-model assignments. Start with 40 gate/up and 40 down decisions, keep fused roles together and add per-expert exceptions only if they beat the uniform-size control. Reassemble and execute shortlisted assignments to expose interactions. Save the search state with source, device, cost-table and reference identities.
5. Retain separate Pareto frontiers for fully resident latency, constrained capacity and long context. Always include the unchanged target, equal-size uniform and shuffled controls. On held-out conversations compare mean and tail KL, paired NLL, top-1, termination, tasks and actual wall time. Never spend the held-out release set on search.

### Fixed-code scale refit

The official BF16 release at [Qwen revision `c93e56b8`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) supplied 12 MiB of expert weights for layer-zero experts 93 and 116 through validated byte ranges. A 16 KiB unquantized normalization tensor matched the NVIDIA source byte for byte. The anchor supports shared lineage. The exact Qwen revision used to produce NVIDIA's quantized export is unspecified here.

A one-thread CPU screen held NVIDIA's signed FP4 codes and FP32 globals fixed. It minimized squared weight error over each 16-value block and selected the closest legal nonnegative E4M3 scale. The candidate changed **zero of 393,216 scales**. Outputs used FP32 matmul with BF16 projection and SwiGLU boundaries, with activation quantization disabled. Across the 33 real archived input rows, combined expert relative L2 against the official BF16 weights was 9.22% for expert 116 and 12.27% for expert 93. On the respective vendor-selected rows it was 8.79% across 22 and 9.38% for the single position. Both scale assignments produced the same results. This single-prompt screen rejects the fixed-code weight-only scale refit for the two sampled experts. Code refitting, activation-aware fitting, error feedback, and held-out rare-route evaluation were the next controls.


#### Fixed-scale code refit

On the same two triplets, nearest legal E2M1 rounded to different nibbles for 265,945 of 6,291,456 weights and reproduced every decoded value. The weighted control held the block scales and global multipliers fixed. It fit positions 1–15 of the archived prompt with one coordinate sweep over 16-value blocks, using the activation Gram matrix and a ridge of 10% of its mean diagonal. Both experts improved on all 15 fit rows. The combined output error increased on the vendor-selected positions outside the fit.

| Expert | Vendor-selected evaluation | Original combined relative L2 | Weighted fit |
|---|---|---:|---:|
| 116 | 13 positions from 16–32 | 9.28% | 11.18% |
| 93 | Position 0 only | 9.38% | 9.77% |

For expert 116, fixed-input down error rose from 7.30% to 9.54%, while gate and up errors fell. These samples share one conversation. Later rows include the fit prefix, and the rare position 0 precedes the fit rows. This rejects the tested full-triplet fit on this split. A separate K16 error-feedback screen held E4M3 scales and the native down projection fixed. It used the same shared-input rows 1–15 and two predeclared ridge levels, 0.1 and 1.0 of the mean Gram diagonal. Both settings reduced calibration-row error. On the 13 later vendor-selected rows for expert 116, combined error moved from 9.28% to 9.43% and 9.21% respectively. On expert 93's sole vendor-selected row it moved from 9.38% to 9.09% and 9.45%. The different preferred settings and dependent sample leave the gain unqualified. Independent prompt coverage and fitting down separately remain open.

A subsequent coverage audit checked the exact captured token prefixes. All four conversations share their first 16 prefill positions. At each shared position the captured route coefficients and any captured activations matched across conversations. Excluding all 64 common-prefix entries left 4,101 independent route rows. With the existing requirement for at least 16 calibration and eight held-out samples, represented in both conversations of each split, available prefill candidates fell from 20 to six. Fourteen candidates could meet the count gate if more routed operands were captured. Expert 93 had no independent calibration occurrence in the short Rust conversation, and expert 116 retained 16 calibration and 26 held-out prefill operands. No expert met the decode gate. A deterministic route replay selected 45 additional prefill operands from the longer calibration conversation to bring the eight remaining eligible experts to the count gate. The staged recapture retains 211 longer-prompt positions as exact comparisons and stays within the existing 256-row capture limit. Its verifier requires all four original route traces, 412 identical overlapping activations, and unchanged held-out data before combining the 45 new rows with the original calibration capture. The CPU mock checked the combined order and rejected route corruption, changed overlap, and missing samples. The guarded device capture completed in 42.033 s and added all 45 planned rows. All 412 overlapping activations matched exactly. Independent prefill qualification reached 14 experts. No expert qualified for decode.

An expert 116 refit selected ridge 0.1 using the 16 prefix-disjoint calibration operands and then scored 28 prefix-disjoint held-out operands. In the approximate CPU W4A4 replay, route-weighted relative L2 moved from 13.613% for the original NVIDIA codes to 13.387% for this refit. The earlier frozen refit scored 12.874% on the same rows. Both city-tool and multilingual pooled error improved over the original codes with the independent refit. The two decode operands are too few for a separate conclusion. The supplemental refit raised expert 116's independent calibration set to 19 and scored 12.960% on the same 28 held-out contributions. The frozen prior fit remained better at 12.874%. These are approximate CPU W4A4 projections.

Four additional experts used bounded original BF16 and matching NVFP4 slices from the verified checkpoint. On 38 held-out prefill contributions, pooled CPU error moved from 13.542% to 13.176%. City-tool improved from 13.146% to 12.434% across 14 contributions. Multilingual prose worsened from 14.645% to 15.146% across 24. Both lower-exposure experts regressed, 21.682%→21.818% for expert 72 and 14.429%→14.965% for expert 100. Experts 22 and 159 improved in this sample.

A guarded native W4A4 trial reproduced the exact refit gate/up codes for experts 22 and 159 and kept their native scale and down bytes unchanged. On the same 17 held-out contributions, pooled route-weighted error fell from 13.218% to 12.565%. Error fell from 13.364% to 12.227% for expert 22 and from 13.107% to 12.811% for expert 159. Expert 22 improved in both sampled domains. Expert 159's three multilingual rows regressed from 16.067% to 16.175%. Both arms passed the repeated native projection and retirement checks. Keep native codes in serving. Expert 22 is the candidate for wider independent evaluation.

A CPU test through the checked artifact reader replaced only that expert’s layer-zero gate/up codes and its session directory checksum. The original directory rejected the replacement bytes, and dropping the override restored the original record and checksum. Independent city and Spanish prompts exposed the expert six times and four times respectively, including one Spanish decode use. The real asynchronous reader admitted the private replacement in one 1,773,568-byte record read. The ordinary startup and stock rollback restored the original record, forced route trace, logits and greedy outputs exactly. Two held-out prompts were each repeated under a second cache condition. The city/tool reply kept all nine tokens and mean forced-token NLL fell from 0.01009 to 0.00265 nats. The Spanish prose reply changed its ninth token in both repeats, and mean forced-token NLL rose from 0.13293 to 0.31588 nats, with maximum conditional KL of 0.62010 nats. All 36 compared score rows changed under the replacement. Retain the native E22 codes. The local expert error improvement did not carry through to both serving prompts.

A separate archive audit examined 80 measured deeper-layer operands from technical and coding runs. The technical history shared 3,972 input tokens with a previous calibration conversation. Excluding common-prefix positions left 45 technical operands and 32 coding operands, all at layers 7 and 24. Three experts met the raw 16 calibration and eight held-out operand counts. Each had only one conversation per side and failed the frozen two-per-side gate. Layer zero had route IDs but no complete new gate/up operands. The strict new-conversation split had one held-out conversation and no calibration conversations. No expert qualified for a fresh rare-decode fit on that archive.

### Can near misses improve a lightly sampled expert?

A CPU reconstruction matched all 451 ordered top-eight routes and all 3,608 BF16 coefficient words in the archive. Lower ranks are estimates. Expert 93 had 57 and zero selected prefill rows in the two calibration conversations, then one and six in the evaluation pair. It failed the two-conversation and eight-evaluation-row requirements. Expert 100 had 15 and one in calibration and one and 12 in evaluation. It qualified before subsampling. The same 13 evaluation rows had already scored a previous refit, so this comparison is exploratory.

Every refit kept the original block and global scales, native down projection and 0.1 damping. A four-row subset contained three technical inputs and one coding input. Both expanded subsets added six technical and two coding inputs where the router had skipped expert 100. One took estimated ranks 9–16, including two ties at rank nine. The random control excluded those ranks and matched conversation, prefill phase and squared input RMS quartile. Neither set of added inputs counted toward coverage.

| Gate and up codes | Pooled error | City tool, 1 row | Multilingual prose, 12 rows | Worst row |
| --- | ---: | ---: | ---: | ---: |
| Native | 14.429% | 18.197% | 14.401% | 20.130% |
| Four selected | 15.379% | 16.112% | 15.374% | 21.161% |
| All 16 selected | 14.965% | 15.753% | 14.959% | 20.627% |
| Four plus eight near the cutoff | 14.738% | 16.419% | 14.726% | 20.546% |
| Four plus eight matched random inputs | 14.915% | 16.053% | 14.907% | 19.213% |

Error is route-weighted relative L2 against BF16 in an approximate CPU W4A4 replay. The worst row uses unweighted relative L2. The CPU reciprocal and SiLU can round differently from the device.

**Space-time framing.** Reusing mixed inputs from nearby router ranks adds calibration work while keeping the served record layout and down projection fixed. The near-cutoff fit reduced pooled error by 0.640 percentage points versus four rows alone and 0.177 points versus random additions. It still trailed the original codes by 0.309 points. The random control had the lowest worst-row error. Retain the native codes. This sample supplies no evidence about independent decode quality.

### Independent decode coverage

Four standalone requests each produced 512 ordinary greedy tokens, giving 511 decode inputs after the initial prefill. The 2,044 layer-zero rows contain 16,352 ordered expert selections. The calibration prompts covered a Java LRU cache and CPU instructions. The held-out prompts covered a Python sales report and a lighthouse story. The prompts, split and six experts with reference weights were frozen before collection. No prompt positions or speculative proposals contributed.

| Layer-zero expert | Calibration A | Calibration B | Held-out A | Held-out B | Eligible for capture |
| ---: | ---: | ---: | ---: | ---: | --- |
| 22 | 6 | 17 | 22 | 32 | Yes |
| 72 | 33 | 10 | 31 | 3 | Yes |
| 93 | 3 | 1 | 4 | 1 | No |
| 100 | 1 | 2 | 0 | 1 | No |
| 116 | 25 | 23 | 48 | 10 | Yes |
| 159 | 13 | 30 | 1 | 67 | Yes |

The screen requires at least one selection in every conversation, 16 across calibration and eight across held-out requests. Of 256 experts, 132 met the count threshold. Only four of the six prespecified experts qualified. Their 371 contributions occupy 316 distinct request positions. Expert 159 received 67 of its 68 held-out selections from one conversation, so pooled scores need a per-conversation breakdown. The fit uses fresh mixed-input captures at the selected positions, with full output replay and checks against every ordered route ID and BF16 coefficient.

Grouping all 256 experts by their **calibration** counts shows how much the routing mix changed. Each split has 8,176 selections from two conversations. Counts give each of the eight picks per position equal weight.

| Selections per expert in calibration | Experts | Calibration selections | Held-out selections | Share of held-out selections |
| --- | ---: | ---: | ---: | ---: |
| 0 | 18 | 0 | 108 | 1.32% |
| 1–3 | 24 | 39 | 401 | 4.90% |
| 4–15 | 52 | 526 | 1,371 | 16.77% |
| 16 or more | 162 | 7,611 | 6,296 | 77.01% |

The 94 experts below the calibration threshold accounted for 565 picks during calibration and 1,880 on the holdout. Expert 239 went from one calibration selection to 123 held-out selections, 119 of them in the lighthouse story. Six experts absent during calibration appeared on the holdout. Applying all eligibility requirements leaves 132 experts covering 5,438 of 8,176 held-out selections. The four prespecified experts eligible for capture cover only 214 of those 8,176. A gain on the four would establish a local effect. It could not establish a gain for the long tail or the model as a whole. These counts measure route frequency and exclude the sizes of routing coefficients and projection errors.

#### Four-expert calibration freeze

The two calibration captures replayed all 1,024 outputs and 1,022 complete layer-zero routes. They provided 132 distinct BF16 inputs for 157 contributions. The 23, 43, 48 and 43 contributions came from experts 22, 72, 116 and 159 respectively. Only gate and up codes could change. The native scales, global multipliers and down projections stayed fixed. Each candidate used legal 16-value block error feedback with the official BF16 weights as the reference.

Calibration selected damping 0.1, 0.1, 1.0 and 0.1 in that expert order. The four pairs of code files were frozen before the two held-out operand captures. Concatenating gate then up for each expert in order gives 4,194,304 bytes with SHA-256 `e38a080744c66b651c999590b6684e12db58e15d20cbab766fbc50914e5493b9`. The holdout uses 95 and 89 distinct input positions. Calibration alone cannot establish a quality gain.

An optional scale-only control stopped on expert 72. In up-projection row 238, block 78, moving the E4M3 scale code from 102 to 103 lowered squared error by 2.58 × 10⁻¹¹ with unrounded products. After forming the actual FP32 weights it **raised** error by 7.87 × 10⁻¹². Exact sums confirmed the sign change. The scale-only control for this expert remains excluded. The fixed-scale fit used the original scale.

#### Four-expert held-out replay

The sales report and lighthouse story each reproduced all 512 reference IDs and 511 ordered route rows before scoring. Their 95 and 89 selected positions contributed 102 and 112 expert visits respectively. The visits used the [frozen codes](#four-expert-calibration-freeze) without any further fitting. Each cell reports the original and refitted expert’s route-weighted relative L2 error against BF16, in percent. Smaller is better.

| Expert | Visits, sales / story | Weight-only, pooled | CPU W4A4, pooled | CPU W4A4, sales | CPU W4A4, story |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 22 | 22 / 32 | 8.002 → 7.653 | 12.121 → 11.735 | 16.392 → 16.499 | 12.040 → 11.643 |
| 72 | 31 / 3 | 12.548 → 12.389 | 18.974 → 19.028 | 18.959 → 18.982 | 19.229 → 19.796 |
| 116 | 48 / 10 | 8.601 → 8.274 | 13.064 → 12.809 | 12.998 → 12.686 | 13.489 → 13.590 |
| 159 | 1 / 67 | 8.361 → 8.069 | 12.102 → 11.767 | 13.314 → 12.629 | 12.062 → 11.739 |

All four pooled weight-only comparisons improved. Quantizing activations reversed the result for expert 72 on both prompts. Experts 22 and 116 each regressed on one prompt. Only 159 improved on both, with just one sales visit. The CPU approximation uses reciprocal and SiLU arithmetic that can round differently on the GPU. The matched natural IDs validate the captured inputs. The refitted codes were scored offline.

**Space-time framing.** The fixed-size refit keeps each record and its access pattern unchanged. Activation rounding can change the value of a code adjustment after the gate and up projections are combined. The four experts covered 214 of 8,176 held-out selections, so the local errors give limited information about the full model.

#### CUDA replay of the frozen four-expert fit

The existing DP4A kernels ran the same 214 held-out contributions after 13 reference checks. Both arms used the same packed inputs at every position. Only the gate and up codes changed. The original scales and down projection stayed fixed. The table gives route-weighted relative L2 error against BF16 as percentages, original → refitted.

| Layer-zero expert | Sales report | Lighthouse story | Both prompts |
| ---: | ---: | ---: | ---: |
| 22 | 16.350 → 16.628 | 11.956 → 11.648 | 12.038 → 11.743 |
| 72 | 18.987 → 19.051 | 19.243 → 19.776 | 19.001 → 19.092 |
| 116 | 13.032 → 12.663 | 13.507 → 13.645 | 13.096 → 12.797 |
| 159 | 13.176 → 12.631 | 12.001 → 11.818 | 12.038 → 11.843 |

Pooling the contributions separately reduced error from 12.233% to 11.998%. To account for simultaneous visits, a second calculation multiplied each output by its captured routing coefficient and summed the four experts’ contributions at each position in FP64. The same operation on BF16 reference outputs supplied the denominator. This includes cross terms between the chosen experts. It excludes the other selected experts, the shared path and downstream layers.

| Partial sum | Positions | Lower error | Higher error | Relative L2 before → after |
| --- | ---: | ---: | ---: | ---: |
| Sales report | 95 | 59 | 36 | 13.432% → 13.092% |
| Lighthouse story | 89 | 62 | 27 | 11.341% → 11.127% |
| Both prompts | 184 | 121 | 63 | 11.628% → 11.395% |

**Space-time framing.** The refit requires no extra record traffic. Both partial sums improved even after removing the single most favorable position in each prompt. The directions for individual experts matched the CPU replay. Expert 72 regressed twice and 159 had only one sales visit. Keep the native codes for serving. These two prompts do not establish a model-level quality gain.

#### How much weight did the less frequent experts carry?

Each row combines eight expert outputs. Summing their recorded BF16 routing coefficients gives a different view of exposure. For each split below, the percentage is the sum for the 94 experts with fewer than 16 calibration picks divided by the sum for all experts. The group is fixed from the calibration counts.

| Split | Decode rows | Rows using the group | Rows where its share exceeded half | Share of all routing coefficients |
| --- | ---: | ---: | ---: | ---: |
| Calibration, both prompts | 1,022 | 411 | 6 | 5.17% |
| Held-out sales report | 511 | 436 | 103 | 29.48% |
| Held-out lighthouse story | 511 | 390 | 19 | 12.76% |
| Held-out, both prompts | 1,022 | 826 | 122 | 21.12% |

The four experts eligible for the fit contributed 2.57% of the held-out coefficient sum. They appeared at 184 distinct held-out positions and exceeded half of the weight on four. A coefficient measures the multiplier on an expert's output. Its effect on the combined error also depends on the size and direction of that output's error.

### Earlier route captures and activation-weighted fits

An independent 4K decode trace recorded 3,072 layer-zero picks across 384 positions. Of 256 experts, 201 appeared and 46 were picked one to three times. Expert 93 had no picks and expert 116 had four. The trace has route IDs without input activations or routing coefficients. The refit capture plan allocated up to 457 mixed rows across two calibration and two held-out conversations, with a route census across the complete prompts and decode windows. Qualifying rare decode experts still requires more prefix-disjoint operands.

The live capture matched the four archived continuations under host routing and copied 4,165 layer-zero route rows and 457 mixed BF16 input rows. Each route includes its native BF16 coefficients. The two calibration prompts provide six naturally selected sampled rows for expert 93 and 27 for expert 116. The separate held-out prompts provide 11 and 46. The guarded run took 43.275 s and returned to its starting device allocation count. The held-out pilot required at least 16 calibration operands. Expert 93 had six and was left unfitted. Expert 116 qualified on 27 pooled operands. Its route-weighted calibration error was 8.398% with the original codes, 7.950% with 0.1 damping and 8.149% with 1.0. The 0.1 variant was frozen before held-out scoring. It changed only legal gate/up E2M1 codes and retained the original block scales, global scales and NVFP4 down weights.

Across the two held-out conversations, route-weighted final relative L2 fell from 8.472% to 7.975% over 46 rows, with 8.502% to 7.960% on 27 city-tool rows and 8.436% to 7.993% on 19 multilingual rows. Unweighted pooled error fell from 8.934% to 8.423%. Fixed-scale nearest-code and fixed-code scale controls both reproduced the original numerical errors. The CPU reference used FP32 matmuls with BF16 projection and SwiGLU boundaries and disabled activation quantization. Only two held-out rows were decode. The subsequent CUDA check exercised native W4A4 arithmetic on these operands. A separate [four-expert test](#cuda-replay-of-the-frozen-four-expert-fit) covered less frequent routes. Neither comparison measures whole-model quality.

A follow-up CPU replay kept the same frozen fit and paired the original and fitted gate/up codes with activation quantization and the original down weights. Route-weighted error was 12.784% against the official BF16 control for the original codes and 12.166% for the fit. Both held-out conversations improved at the pooled level. The worst multilingual row rose from 20.167% to 20.409%. In the 13 archived native diagnostics, five rows matched every recorded field. The other eight diverged at activation packing, where the CPU uses a rounded reciprocal in place of the device's approximate instruction. The CPU also uses its own exponential for SwiGLU. The native CUDA follow-up matched all 13 archived checkpoints before scoring the same 46 held-out operands with DP4A. Both arms used identical native input packs. The fused gate/up matched separately materialized DP4A projections and the native down matched the scalar check on each arm's packed intermediate. Route-weighted output error fell from 12.846% to 12.142% pooled, from 12.826% to 12.070% on city-tool rows, and from 12.870% to 12.226% on multilingual rows. The worst multilingual row worsened from 20.169% to 20.461%. The two decode rows remain too sparse for a separate conclusion. CPU and device matched every recorded field on eight held-out rows in each arm. The guarded operator run took 3.299 s. This establishes the refit's effect on the sampled expert outputs under native arithmetic. This one-expert result does not establish full-model quality or transfer to rare experts. The existing route capture identified 58 naturally routed expert 93 positions in the 4K calibration conversation, including the five with saved inputs. The recapture keeps the same four requests and copy count, adds the other 53 positions and excludes all held-out input from fitting. Its verifier requires every route hash and all 404 overlapping inputs to match the previous receipt byte for byte. The held-out inputs remain the same 11 observations in two conversations. The recapture accepted all four exact routes and all 404 overlapping input rows in 41.504 s. Expert 93's calibration-only choice was 0.1 damping, with error 10.848% to 9.648% on 59 rows, 58 from the 4K conversation. On the same 11 held-out inputs the weight-only output error moved from 9.099% to 9.024%. City-tool improved from 9.452% to 8.859% over two rows. Multilingual regressed from 8.988% to 9.074% over nine rows, and its two decode rows went from 9.117% to 9.626%. These CPU results favor retaining the original expert 93 codes on this evidence.
