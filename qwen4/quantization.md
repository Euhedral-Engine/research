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

INT8 had lower QKV and Z error on this request. E4M3FN had the lower output error, by 0.027 percentage points. The independent projection screen holds GDN state and output activation fixed. Testing the changed projections through the recurrence requires a separate comparison.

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

The isolated shared down and GDN Z wide runs passed the same integer checks. Their timings include activation packing, integer GEMM and the BF16 epilogue for one projection.

| Projection and rows | Tuned BF16 µs | W8A8 µs | W8A8 scratch bytes before 8 MiB library workspace |
|---|---:|---:|---:|
| Shared down, 4,096 | 61.572 | 45.132 | 35,667,968 |
| Shared down, 7,936 | 113.784 | 100.060 | 69,106,688 |
| GDN Z, 4,096 | 447.006 | 166.159 | 75,513,856 |
| GDN Z, 7,936 | 1,730.726 | 361.211 | 146,308,096 |

At 7,936 rows the GDN Z operator saved more time than either shared-expert arm and used more workspace. Its native recurrent state still needs a drift and held-out sequence test. Treat these runs as operator controls with fixed inputs.

#### GDN Z through the readout

A CPU replay recomputed the verified integer Z checkpoint and carried the resulting BF16 projection through the actual sigmoid, RMS weights and BF16 output projection, using captured layer-zero recurrence output. Z feeds the gated readout. With QKV, A and B fixed, the layer’s recurrence and FIR history are independent of Z. Changed readout can affect later layers and future steps.

Across 33 prefill rows, pooled relative L2 was 1.294% at Z and 0.512% after the output projection against paired BF16. The last prefill row measured 0.717%. Two low-norm rows measured 4.64% and 4.42% with absolute L2 deltas of 0.00301 and 0.00280. The BF16 replay and native output differed by 0.013% pooled. One forced decode row measured 0.556% against paired BF16, as a sensitivity check for the arithmetic. Preserve BF16 singleton execution.

A native layer-zero comparison reproduced the archived BF16 control and exact W8A8 integer checkpoints. With identical QKV, A and B, convolution, FIR history, recurrent output and FP32 recurrent state agreed bit for bit. The gated and final projection errors against paired BF16 were 0.512% and 0.513% across the 33 prefill rows. The final projection differed from the independent CPU replay by 0.015%. A 16-row prefill and the singleton after the 33-row span used BF16 and matched exactly. This is a fixed-operand layer comparison.

A guarded serving pilot enabled INT8 Z at layer zero only for the 33-row prompt and kept BF16 for the singleton. Both arms used FP8 KV and all 10,240 experts with no expert transfers. Both BF16 score rows matched the sealed reference bytes. The pilot recorded one eligible INT8 launch and the same two forced IDs, 16 and 22. The top token also agreed. Independent recomputation from the raw logits measured 0.824250 nats of BF16-to-INT8 KL at the final prompt row against a 0.02-nat gate. Token 2 probability fell from 28.975% to 0.775%. The next forced row measured 0.000067 nats. Keep BF16 for Z. The cause of the prompt disparity and quality across longer contexts remain open.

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

Each result compares its own BF16 projection replay. Value changes had the largest effect on this output. INT8 reduced prefill error for every tested group. The forced value row favored E4M3FN. This is one short attention capture with one split and every causal key visible. Selected attention and broader retrieval quality remain open.

A native O-only operator compared the promoted BF16 projection, W8A16 with full weight reconstruction, and W8A8 with activation packing and output scales included. The integer codes, accumulators and BF16 results matched their checkpoints. The wide sizes repeated the 33 prefill rows for timing.

| Rows | BF16 median µs | W8A16 median µs | W8A8 median µs |
|---:|---:|---:|---:|
| 1 | 11.47 | 24.93 | 12.43 |
| 33 | 59.80 | 63.41 | 12.72 |
| 4,096 | 482.58 | 488.72 | 132.56 |
| 7,936 | 1,931.67 | 1,941.08 | 274.39 |

The W8A8 operator raised relative L2 versus BF16 from 2.35% to 3.33% on the prefill rows and from 2.05% to 3.41% on the forced row compared with weight-only INT8. A 7,936-row W8A8 pass used 97,549,312 scratch bytes plus an 8 MiB BLAS workspace. A single-layer serving witness has passed CPU dispatch and scoring controls. It substitutes layer-three O on ordinary 32–4,096-row prefill when the span uses full attention. It retains BF16 O for selecting spans, skinny prefill and decode, and keeps FP8 KV in both arms. The scratch witness reserves 335,568,896 extra device bytes including the vendor reserve. The guarded comparisons cover archived short scoring, exact bypass and seven teacher-forced scores on a two-needle prompt derivative. Live admission and quality remain open.

The staged 32K comparison uses fifteen 2,048-row spans and a 1,892-row tail in both arms. Only the first span exercises W8A8. Both retrieval needles appear in later spans. The guarded natural greedy pair admitted all 10,240 experts with FP8 KV and matched seven output IDs and the stop reason across both arms. The trial took 58.349 s including load, with 7,651 MiB free at minimum. A separate teacher-forced pair captured all 248,320 logits at each of seven positions. Both arms ranked the archived token first at every position and shared four of five top choices on each row. Maximum BF16-to-W8A8 KL was 0.002081 nats over all seven rows and 0.001156 nats over the six decode rows. The forced trial completed in 59.866 s including load and left at least 7,655 MiB free. These checks cover one retrieval fixture and the one changed span. The normal 4,096- and 7,936-row partitions of this fixture use the existing BF16 projection, so the operator timing does not establish a request speedup.

A separate layer-three pilot exercised the FP8 selected-attention output. At a 7,936-row width, W8A8 replaced O on four full spans containing both retrieval needles. The 868-row tail and decode kept BF16. The same-runtime natural pair matched all seven output IDs and the stop reason. The separate teacher-forced pair kept top-1 on all seven rows, with maximum BF16-to-W8A8 KL of 0.000920 nats and mean forced-token NLL change of −0.000125 nats across the six decode rows. Both pairs kept all 10,240 experts and FP8 KV with zero expert transfers. They completed under 54 seconds including load. This is one retrieval fixture. The 4,096-row comparison replaced seven full spans and bypassed its 3,940-row tail. The natural IDs and stop matched again. All seven teacher top-1 tokens matched and maximum BF16-to-W8A8 KL was 0.002725 nats. The preset quality gate still failed because one row retained only two of five top scores, below the required three. Both models assigned the shared top token more than 99.9996% probability on that row. The three displaced BF16 top-five alternatives had 0.00000072 combined probability. Keep the width-specific failure in the record. It limits this pilot even though that rank change had little probability mass. Both widths share one fixture. Broader quality and serving timing remain open.

### Output-head admission boundary

The 248,320 × 2,048 output head is 1,017,118,720 bytes in BF16. A planar row-8 representation with a separate FP32 scale for each output row takes 509,552,640 bytes before any new scratch. Both planes are already 256-byte multiples.

At 32K with a fixed 4,096-row prefill workspace, applying this delta to the promoted planner receipt projects that the full expert bank and static route would need at least 24,283.88 MiB. The same projection with the original head needs 24,767.93 MiB. A 24 GiB cap is between those boundaries. At 7,936 rows the projections are 25,101.61 and 25,585.66 MiB respectively. These byte-model thresholds include the existing static-route charge and fixed placement. Actual admission will depend on the new native head and workspace.

A guarded 4K capture retained eight exact head inputs and native logits. The streamed CPU BF16 replay preserved each row's top-1, top-5 and top-32 membership with at most 0.0026% relative logit error. Both row-scaled formats preserved all eight top-1 outputs and every top-5 member. E4M3FN retained 253 of 256 top-32 members and INT8 retained 254. Centered relative logit L2 ranged from 2.61–3.32% for E4M3FN and 0.95–1.06% for INT8. The largest greedy margin change was 0.125 for both. At the smallest native margin, softmax KL was 0.000460 for E4M3FN and 0.001059 for INT8. This fixed-operand test covers one prompt and seven forced continuation positions. In a separate guarded CUDA operator run, the original head matched all eight captured BF16 logit rows bit for bit. The INT8 path passed the fixed-input CPU checkpoint and top-1 and top-5 checks. Its median per-row kernel time was **307.21 µs** versus **609.58 µs** for BF16, including in-register dequantization. The INT8 weights and scales charged 510,601,216 bytes in the scratch allocator, compared with 1,017,118,720 bytes for BF16. The operator measured eight successive one-row graph nodes with separate weight buffers. The CPU planner accepted an alternate typed sidecar accounting at 32K and 24 GiB. BF16 yielded 10,126 expert slots and host routing. INT8 yielded 10,240 slots and qualified device routing, with 306,436,544 bytes of base slack before the route charge. At 64K and 24 GiB both plans had a partial bank. At 128K and 25 GiB the alternate head crossed from 10,093 slots to a full bank. The tested piece map requested exactly 509,552,640 sidecar bytes and zero original head bytes. The guarded 24 GiB serving pair reproduced that crossing. BF16 loaded 10,126 slots and made 10,012 expert transfers during the 32K request. INT8 loaded all 10,240 slots, qualified for device routing and made zero expert transfers. Both matched all 128 archived output IDs. TTFT moved from 8.042 to 3.840 s and decode from 26.23 to 120.31 tokens/s. The fixed arena fell from 4,633,597,440 to 4,126,031,360 bytes. Startup rose from 37.375 to 38.743 s. This measurement combines head compression, full admission and the change in routing. Request time was 12.883 versus 4.895 s. At 25 GiB both head formats admitted all 10,240 experts, used device routing and made zero expert transfers. In that paired 32K run, decode moved from 119.64 to 126.91 tokens/s and the request from 4.900 to 4.818 s. Both arms matched all 128 archived IDs, and all four grants passed the startup-inclusive timeout and teardown checks. A separate quality replay produced identical natural token IDs for three independently authored short cases. On 24 teacher-forced positions all top-1 tokens matched and the largest softmax KL against BF16 was 0.0001622. Both heads passed the Spanish prose check. Both returned a correct Rust expression outside the scorer's accepted forms. Both fenced the requested raw JSON, failing its wire-format check.

At 27 GiB both heads returned the same seven archived IDs on the 262,112-token retrieval prompt, with zero expert transfers. The INT8 head allowed the automatic chunk width to grow from 5,632 to 7,936 rows. TTFT fell from 32.426 to 27.681 s and startup-inclusive time fell from 73.811 to 68.386 s. This comparison includes the change in prefill width.

A separate BF16 reload restored the 1,017,118,720-byte BF16 head, uploaded zero INT8 head bytes, reproduced all three original short continuations and finish reasons, and retired all tracked device memory. Missing, wrong-length, forbidden-code and wrong-digest sidecars each failed CPU validation before CUDA. These controls qualify the tested fixtures and alternate-head rollback path. A separate opt-in loader validates the typed sidecar against the original BF16 source descriptor before admission and rechecks the actual upload bytes in 256 KiB pieces. Its CPU build and three integrity controls passed. The actual artifact and sidecar reproduced all 48 previous planner cases. At 32K and 24 GiB it admitted 10,126 BF16 slots or 10,240 with INT8. At 25 GiB each arm admitted 10,240. The opt-in INT8 plan scheduled 509,552,640 sidecar bytes and zero bytes of original head upload. Ordinary startup keeps the BF16 head and provides rollback. A separate guarded device pair exercised the authenticated loader at 32K and 24 GiB with FP8 KV and 4,096-row capacity. Both arms matched all 128 archived IDs. BF16 admitted 10,126 slots and issued 10,012 expert transfers, while INT8 admitted all 10,240 slots and issued zero. Steady decode moved from 26.56 to 71.67 tokens/s, TTFT from 9.721 to 3.928 s, and process startup from 56.627 to 49.254 s. The INT8 arm uploaded exactly 509,552,640 authenticated head bytes and zero BF16 head bytes. This pair crosses an expert placement boundary. A separate ordinary startup in the same typed build restored the full BF16 head upload, 10,126 slots, host routing and all 10,012 transfers. It matched all 128 IDs and retired all tracked device allocations. The rollback measured 28.26 decode tokens/s. A combined build with the optional shared gate/up pack verified 24 actual EDRL planner/account cases using both pinned packs and a modeled 11-lane geometry. At 32K and 27 GiB all four combinations retained every expert slot. This is CPU plan evidence. Allocations, kernel dispatch and combined model quality still need device checks.

The authenticated typed loader's first 4K serving pair used the same binary, a fixed 4,096-row prefill workspace and a 27 GiB engine budget. Both runs stayed fully resident with FP8 KV, zero expert movement and all 128 archived IDs. The INT8 arm uploaded 509,552,640 companion bytes and zero original head bytes. The BF16 control uploaded the original 1,017,118,720-byte head. Decode was 132.78 and 139.66 tokens/s respectively. Request time was 1.433 and 1.413 s. These timings are one order. A Rust exporter streamed the exact BF16 source head and reproduced the verified 509,552,640-byte companion byte for byte. Its focused controls refused invalid source rows, CRC mismatch and destination collisions. The full export and comparison used 0.49 GiB of CPU memory. The product quantization command reproduced the same bytes with a 0.52 GiB peak. A separate Linux smoke used the normal YAML field and engine startup at the same 24 GiB placement boundary. The INT8 run matched all 128 IDs with zero expert transfers and 117.29 decode tokens/s. Setting the companion to off and restarting restored the 10,126-slot BF16 layout, all 128 IDs and 10,012 transfers at 26.88 tokens/s. After switching companion reads to the native asynchronous file opener, the combined Linux build repeated both results. INT8 measured 118.13 decode tokens/s with zero expert transfers. Turning the setting off brought back 10,012 transfers and measured 26.40 tokens/s. Both runs reproduced all 128 IDs. A native Windows device run remains open.

At 128K, a matched pair at revision c8b05cfb used the same 26 GiB cap, FP8 KV, 31 prefill chunks of 4,096 plus the 1,024-row tail, 10,240 resident slots, and zero expert transfers. The only configuration change was the optional INT8 head companion. BF16 matched all 64 archived output IDs. INT8 first changed output 59 from 1,754 to 799, and the final five IDs differed as well. Keep BF16 as the 128K quality control. At 26 GiB both heads already fit the full bank and measured 116.51 and 116.68 decode tokens/s respectively in these single runs.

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

This leaves 2,150.47 MiB to recover from experts. The corrected **14.814 GiB expert budget is 3.9504 effective bits per weight** before incremental scratch, draft or alignment changes. Even raw 4.0-bit records exceed this by 190.47 MiB. Basalt's reported 15.15 GiB bank exceeds it by about 344 MiB. At nominal 3.5-bit gate/up and 4.5-bit down, the expert payload takes 14,720 MiB, leaving about 450 MiB for additional data and overhead. Verify the largest actual record before spending that margin.

Native draft residency requires a fresh budget. Even the optional 31-tensor BF16 inventory is 1,717,249,536 bytes before its workspace. The 32K draft sizing experiment charged 1,994,422,808 device bytes in total for the draft path. With the same 20 GiB cap, admitting it first reduced target slots from 7,704 to 6,580. Retaining 7,704 slots required a 23,467,587,672-byte cap in that plan. This is a sizing result. A live draft must also preserve the placement used to measure the target. A 20 GiB cap is a test condition on a larger card. The 16 GiB case must be planned separately.

Keep the host BF16 gather as the control. A resident 8-bit embedding would consume another 485.95 MiB before buffers. Treat the mapped FP8 n-gram table independently. [NInfer's PLE-only ablation](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer) makes NF4 worth trying for host space, with under 0.1% relative PPL movement on its own corpus. It buys no expert slots while the table stays on the host. In the [grouped 32K trace](execution.md#grouped-prefill-results), the copies took 2.607 ms of 4,462.272 ms. Even halving copy time alone would save at most 0.03% of that interval. After [parallel read issuance](execution.md#parallel-read-issuance), exposed wait fell from 551.737 to 91.098 ms while copies still took 2.517 ms. Keep parallel issuance fixed in future format tests and measure host space separately from request speed.

### Lossless scale packing

In a layer-three sample of eight real routed experts, gate/up used 34–44 scale codes per matrix and down used 30–38. None fit a 16-entry exact dictionary without escapes. Byte histograms averaged about 3.85 bits per scale, and independent compression retained roughly 56% of each plane on average. This is one layer and a storage screen. Even halving the full 1,920 MiB of scale bytes would recover only 960 MiB before alignment and metadata. That leaves roughly 1,190 MiB of the projected gap after the five fixed-weight changes above. Revisit [lossless packing with escapes](https://arxiv.org/abs/2612.19178) only with evidence of a placement benefit.

### The largest record controls admission

Euhedral's measured planner sizes every slot to the largest expert record. Mixing a single full-size record with smaller ones can erase the entire device saving. Host staging also uses the largest aligned record. Validate the final allocation against actual slot counts, staging buffers, pinned memory, transient peaks, scales and verifier scratch.

Recomputing the 20 GiB projection from the qualified partial-bank receipt preserves the 4,096-row workspace and its existing slack. The five matrix changes save 2,242,836,480 bytes under the stated scaling layout. After charging the 123,136-byte static device table, the maximum record is **1,552,384 bytes padded to the converter's 4 KiB record boundary**. A candidate with 917,504 raw gate/up bytes and 589,828 native down bytes can place at most **44,800 bytes of companion data before the 256-byte-aligned down projection**. Adding one more byte there raises the padded stride by 4 KiB and the full bank by 40 MiB. With no extra gate/up metadata, the padded bank leaves about 409 MiB after static charges. Growing the workspace to 7,936 rows would cost another 857,456,640 bytes.

These are projected bounds. The current static route still requires native record size, offsets, and layout. A full-shaped serializer control must account for the actual trellis scales, codebooks, transforms and restart fields before the planner can qualify mixed-record admission.

| Candidate | Nominal expert bits before overhead | Why run it |
|---|---:|---|
| All records at 4.0 trellis | 4.000 | Uniform shape minimizes dispatch and allocator changes. Time actual expert prefill before calibrating the full model. |
| Fused gate/up 3.5 trellis and down NVFP4 in every expert | 3.833 | Two-thirds of weights are gate/up. Preserve one native down kernel and a constant record size. Recalibrate its input on the new SwiGLU output. |
| Gate/up NVFP4 and down 3.0 trellis | 4.000 | Keeps native gate/up and activation reuse. Down may be sensitive. Swap families in a quality screen first. |
| Half native, half 3.5 trellis per layer | 4.000 | Needs compact addressing or pools. Test against uniform 4.0 and a shuffled assignment at identical total bytes. |
| GSQ scalar mixture across layers | budget matched | Alternative where trellis expansion is expensive. Charge actual padded records and convert from BF16. |

NVFP4 is counted at 4.5 including group scales here. A 3.5-bit trellis label does not include all companion data. These are format proposals. The current Qwen4 importer enforces the pinned NVIDIA recipe. Use an experimental conversion and explicit metadata for changed layouts. Do not reinterpret a validated NVIDIA record.

### Exact expert-scale dictionary screen

A bounded round-trip used three deterministic sampled experts in each of 40 layers. All 120 full-record CRCs and both scale planes per record passed. A 15-entry per-plane dictionary uses one reserved nibble for raw literal escapes. The stream includes a restart offset for each 1,024-scale tile, enabling independent exact decoding. After 256-byte plane alignment the retained scale bytes ranged from 52.73% to 60.81%, with a median of 53.78%. Projected total record strides at 4 KiB alignment ranged from 1,683,456 to 1,699,840 bytes.

Sizing every slot to the largest sampled record projected 720 MiB saved. The full-bank scan read the two raw scale planes of every expert and reproduced all 120 original size receipts and their exact scale digest. The largest projected stride was 1,708,032 bytes, versus 1,699,840 in the sample. At that uniform stride the full bank would save 640 MiB. At each layer's maximum it would save 758 MiB, and individually padded records would save 865.68 MiB before extra addressing. These counts include the dictionaries, restart indexes, literal escapes and padding. The corrected 20 GiB plan still needs about 2,150 MiB after the fixed-weight cuts. At 24 GiB and fixed 4,096-row prefill, the actual BF16-head planner receipts give a narrower target. After accounting for every missing native slot and the current device route charge, the 640 MiB uniform saving leaves an arithmetic budget of 448.07 MiB for new workspace at 32K and 88.07 MiB at 64K. At 128K the resulting bank remains 631.93 MiB over. The matched INT8-head planner reduces fixed residency by 507,566,080 bytes. At 64K it still admits 10,199 native slots, and a uniform packed bank would then leave 572.12 MiB for new work. At 128K the same head admits 9,774 native slots. A uniform packed bank remains 147.88 MiB over, a per-layer packed bank remains 29.88 MiB over, and individually padded records would leave 77.81 MiB before new addressing and workspace. Grouping the recorded sizes into two fixed-stride pools gives 9,841 records at 1,687,552 bytes and 399 at 1,708,032 bytes. After charging an additional 16-byte address entry per expert and the existing static route, two pools would leave 44.17 MiB. Three pools would leave 71.91 MiB. A CPU directory check mapped all 10,240 source records into two pools and resolved all 122,880 ordered demands from an archived 4K decode trace. The second pool supplied 4,672 demands, and 2,559 of 15,360 layer steps touched both pools. The check rejected a missing source, a one-byte-short budget, a truncated directory, an owner swap and a truncated 64-bit offset. One archived eight-expert prefill packet placed seven records in the smaller pool and one in the larger pool. All eight source CRCs and reconstructed native bytes matched. The packet test refused invalid owners and classes, misalignment, short extents and a corrupt restart. The guarded RTX 5090 comparison then reconstructed the same seven small-pool records and one large-pool record on the GPU. It matched the native record bytes, per-expert projections and ordered BF16 combine. The eight-record packet used 13,521,024 bytes including its directory, plus 1,773,572 bytes of rebuild scratch, and the correctness grant completed in 3.489 s. These are capacity estimates at a 24 GiB cap and fixed 4,096-row prefill. A compact bank needs typed addressing and unpacking. Actual admission and complete-request timing remain unmeasured.

A CPU startup proof checked all 10,240 real directory descriptors against the two pool extents. Its ledger charged 17,288,704,000 bytes for the pools, 163,840 for the directory, and 3,481,600 for one native and one compact host buffer. It refused either budget one byte short. Seven real encoded payloads retired and the proof refused directory publication because 10,233 payloads were missing. A separate simulation with complete record retirement waited for the directory marker before publication. The controls checked that corrupt or duplicate inputs, cancellation, and failed records returned both claims after outstanding work retired. A second CPU harness ran the current population callback bodies with a typed test map and synthetic transfers. The final record marker gated the directory copy, and the table marker gated delivery. Confirmed failures released the claims. A missing retirement kept the corresponding claims held. Only seven packed payloads were materialized and separately verified against source bytes. The current static loader requires a single native stride. A Rust spool writer validated the complete 10,240-cell geometry and wrote seven cross-layer sample cells. All seven matched the independently encoded records byte for byte. The verifier refused that sample as a complete bank. The proposed complete file is 17,289,363,456 bytes including its header, directory and record certificates. Only the sample was written. In a device charge model with 2 MiB allocation rounding, eight native reconstruction loans leave 23,197,888 bytes at the 24 GiB, 128K INT8-head and FP8-KV boundary. Sixteen leave 8,517,824 bytes, and 24 exceed the budget by 6,162,240 bytes. These are model charges. A private CPU owner reconstructed eight real mixed-pool cells and matched the native records byte for byte. Deterministic completions kept each loan until gate/up and down retired. They verified refusal of a ninth live loan, reuse with stale-handle rejection, cancellation, lost-marker drain and native rollback. An eight-cell CUDA witness then exercised the actual gate/up and down readers. It held the down stream while gate/up retired, refused a ninth loan and early rollback, and allowed reuse only after the last reader retired. All native, compact and rollback outputs matched exactly, and all tracked allocations retired. The diagnostic observed 28,300,800 allocator-live bytes for the compact arm and 14,776,832 for the native control. The compact arm held both its source cells and eight reconstructed native slots. The complete startup still needs the typed loader and all encoded payloads.

A CPU preflight scheduled all 10,240 real descriptors in 1,280 eight-record upload windows and rejected the incomplete spool before allocation. At 24 GiB and 128K with the INT8 head, FP8 KV and 4,096-row prefill, the stock planner admits 9,774 native expert slots. The existing resident prefill kernel requires 256 valid native addresses in each layer and one fixed-stride arena. A reconstruction path needs to bind the active slots one wave at a time and retain each through its down projection. One archived 3,964-row layer used 242 experts across 31 such waves. The CPU replay preserved each pair's storage location, its MMA or scalar tile class, and the final combine order. This qualifies dispatch geometry. With every wave full, the modeled 128K bound is 1.134 TB of compact reads and reconstruction writes before projection. A split code and scale view would write at most 64.4 GB of reconstructed scales at that same bound. Its device exactness and runtime cost still require measurement.

The private prefill wave kernel compiled for SM120a. A layer-only input generator reused 12 verified compact cells and encoded the missing 230 cells from their exact EDRL source offsets. An independent CPU check verified all 242 records against their native bytes. The complete layer subset occupies 408,674,304 bytes. The device test also needs the complete 3,964-row BF16 input, of which the archive retained 301 rows. The guarded capture matched all 301 known rows, matched the recorded route spans, and supplied all 3,964 BF16 input rows. It completed in 39.453 seconds with at least 7,819 MiB free. The guarded layer comparison processed all 31 waves and 31,712 token-expert pairs using eight native reconstruction loans. Native, compact, and native rollback matched both raw pair and final BF16 hashes. The packed arm also refused a stale lane, and all arms left zero tracked device allocations at exit. The 4.972-second guard covers this layer diagnostic. Full-bank admission and serving performance remain open.

A separate split-plane prefill probe stages unchanged compact codes and global scales beside 196,608 bytes of decoded E4M3 scales per expert. CPU checks bound three verified compact records to 53 archived operands spanning scalar execution, paired MMA and an MMA tail. The eight scale loans require 1,572,864 bytes in the layout model, compared with 14,188,544 bytes for eight native-stride loans. Each direct record removes 1,576,960 bytes of unchanged reconstruction copies in each direction, keeps the two scale-decode launches, and adds a checked binding launch. The guarded native, split-plane, and native rollback runs matched the activated BF16 intermediates and raw down output on all 53 sampled operands. Wrong owner, short cell, and failed decode were refused, and the downstream retirement released all tracked allocations. The guard completed in 1.532 seconds for the three-expert fixture. The full-layer timing then replayed the same 31 waves with six interleaved CUDA graph samples per arm. The 3,964 BF16 rows exercised 242 experts and 31,712 pair outputs. Every replay matched the raw projection and final ordered combine digests. Both source banks were already resident. The bracket covers wave preparation, binding, gate/up, down quantization and down projection. Common input quantization, ordered combine, upload and hashes ran outside the bracket.

| Record access | Median full-layer graph (ms) | Copy or decode in separately instrumented waves (ms) |
|---|---:|---:|
| Native contiguous | 2.640 | 0.021 |
| Reconstruct native records | 5.048 | 2.489 |
| Use split code and decoded scale planes | 3.837 | 1.308 |

Split planes avoided 381,624,320 bytes of unchanged reconstruction copies across the waves and still decoded 47,579,136 bytes of scales. Eight scale loans occupy 1,572,864 bytes versus 14,188,544 bytes of native reconstruction loans before view metadata. Split planes reduced operator time by 24% versus full reconstruction and took 45% longer than native. The timed operator holds both banks and both loan sets. Keep native where it fits. A separate serving trial must verify an actual admission gain and measure the full request at that boundary.

A CPU replay of the current integration planner ran 38 cap points with the 128K context, FP8 KV and fixed 4,096-row prefill. At 24 GiB, the stock planner admitted 9,774 native expert slots with the INT8 head and 9,488 with BF16. The full native static plan with the INT8 head first admitted at 26,595,952,448 bytes, or 25,364 MiB rounded up. One byte below that threshold fit all 10,240 slots and failed the static route charge.

The compact ledger independently verified all 10,240 descriptors. It keeps the stock overhead and route charge, then accounts for two compact pools, directory and scale lengths, wave metadata, the live checked view, and eight loans. Under 2 MiB allocation rounding, the INT8-head split-plane model starts at 24,536 MiB with 40.12 MiB left at 24 GiB. Full reconstruction starts at 24,548 MiB and leaves 28.12 MiB at 24 GiB. The BF16-head split-plane model is still 443.93 MiB short at that cap. The stock decisions come from the planner. The compact figures are modeled from the known geometry and measured loan size. Use 24 GiB with the INT8 head for a future comparison against the ordinary fallback after the serving owner is available.

The full compact bank contains all 10,240 lossless records in 17,289,363,456 bytes, including header, directory and per-cell certificates. The bounded writer validated and decoded every record before publication. A separate read of the published file checked the original EDRL byte for byte and sealed the whole-file digest. A private CPU startup adapter exercised the current publication callbacks and checked both physical pools, the one-byte-short device and host bounds, and the final body and table retirement gates. Seven bodies came from real certified records in the mock copy backend. The other complete-publication callbacks were synthetic. The rollback exercise returned all compact claims before the native fallback claimed resources. A guarded CUDA witness then staged seven real packed records across both physical pools. It published the directory after copy retirement and resolved and read back all seven complete bodies. A separate cancellation case retired its accepted copy, released all compact resources, and reproduced the original native fallback record. A separate full-bank run retired all 10,240 body copies and published the typed directory on the GPU. It matched seven complete body readbacks across both pools and returned the device and pinned allocation counters to zero. The 17,288,704,000 bytes of body payload took 17.889 s to read, verify and copy. The full guard took 18.209 s. The device request charged 17,293,238,528 bytes, and the allocator reported a free-memory reduction of 17,295,212,544 bytes. This qualifies standalone publication. The 24 GiB serving plan still needs the combined model, state and operator workspace admitted in the same runtime.

The 24 GiB native fallback reached the expected 9,774 slots with the INT8 head, FP8 KV, and fixed 4,096-row prefill. It completed the 128,000 + 64 request under a 68.077 s guard and retired all tracked resources. It moved 16,060 expert records totaling 28,483,502,080 bytes with zero transfer failures. The first 58 outputs matched the archived continuation. Output 59 changed from ID 1,754 to 799, and the verifier refused parity. Preserve that result as a fallback quality observation. The resident follow-up keeps the head, input, and chunk geometry fixed and gives the native route enough memory for all 10,240 slots. Its first scratch run stopped before inference on a private GDN recording assertion inherited from a benchmark overlay. The clean rerun used an independently byte-checked export of the unmodified integration source. At 26 GiB it kept all 10,240 native expert slots with zero expert movement, a 16.850 s request and 116.68 decode tokens/s. It reproduced all 64 IDs from the earlier 24 GiB run, including the first change at output 59. That mismatch occurs with full residency too. The matched BF16 head control held the 26 GiB placement, FP8 KV and every request quantum fixed. This arm completed in 16.452 s with 116.51 decode tokens/s under a 56.211 s guard and reproduced the entire archived continuation. The INT8 comparator provides the same-head baseline for compact residency tests. Its archived quality failure still applies.

A private one-row decode operator held the layer-zero route fixed at eight experts from a held-out multilingual capture. On a single stream with rotating expert weights, native and split-plane graph medians were 27.137 and 37.356 µs per route. Split planes added 10.219 µs, including two scale reconstructions and checked binding. Both activation packs, rounded SwiGLU, raw and weighted down rows, and the final ordered BF16 combine matched. The separate unpack diagnostic took 8.032 µs. Keep native at full residency. These are operator costs at the tested layer and route. A subsequent guarded two-pool consumer used the actual publisher directory and the original physical offsets with bounded pool prefixes. It matched native pair outputs and ordered combine across 31 prefill waves and both singleton DP4A and scalar modes. It passed eight refusal and 41 event retirement checks with zero tracked allocation delta. The full directory and small physical prefixes qualify the consumer ABI. The Flash runtime still needs to own the typed publication and use the consumer in a regular request.

A CUDA witness rebuilt two real records byte for byte and matched the native projection outputs. Cache-hot expert compute took 10.60–10.62 µs using native records and 17.68 µs including compact reconstruction. Reconstruction alone took 7.17–7.18 µs, including 1,576,960 bytes of device copies and 196,608 newly decoded scale bytes. The scale decoder alone took 3.84–3.86 µs. The 1,773,568-byte rebuild buffer and four-byte status are for one active record. This is a two-record operator screen.

A tile-local CUDA variant decoded the same streams to shared memory and reused native dot arithmetic. Both records reproduced the original BF16 projection digests. Malformed dictionary, restart and payload cases set an error and left the affected tile unpublished. The compact path needed no global rebuild buffer. With the same 64-block geometry, the raw-scale control took 14.59–14.61 µs and the compact tile took 17.05–17.30 µs. Native in that run took 10.51–10.62 µs. The raw and compact controls exceeded their 10% and 15% overhead limits. Keep the native path. A grouped multi-expert geometry and actual compact-bank admission remain untested.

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

All rows come from one conversation. Expert 93's evaluation position precedes calibration, which uses the same prefix. These are weight-only projections with fixed captured inputs and a native down control. The encoder time measures offline conversion. Routed native execution, device admission and independent quality remain open.

A later guarded SM120 run exercised the full eight-way packets from the city-tool prompt at position 17 and multilingual prose at position 30. For each policy, raw BF16 expert outputs matched independent launches and the weighted BF16 combine matched in the captured route order. Both prompts used six untouched native records. The packet charge was 14,188,544 bytes with all native, 13,680,640 with two W56 records, and 13,811,712 with either single W64 upgrade.

| Prompt and residency | Native median µs | Both W56 | W64 on expert 116 | W64 on expert 93 |
|---|---:|---:|---:|---:|
| City-tool, hot | 117.99 | 118.85 | 118.97 | 118.98 |
| City-tool, rotating | 136.98 | 136.46 | 136.91 | 136.93 |
| Multilingual prose, hot | 118.83 | 119.29 | 119.45 | 119.58 |
| Multilingual prose, rotating | 138.17 | 137.44 | 137.09 | 137.49 |

The mixed medians were within 1% of native. For the two changed experts, pooled route-weighted relative L2 against official BF16 was 12.873% for native, 10.674% for both W56, 10.579% for the expert 116 W64 upgrade, and 10.662% for the expert 93 upgrade. Multilingual prose favored upgrading expert 93. The serving path keeps native experts while full-bank planner admission and broader quality remain open.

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

For the complementary orientation, a CPU control prepared the input Gram matrices for native gate/up with W48 down. It used each expert's own BF16-boundary SwiGLU on the same 87 calibration contributions and held out all 57 evaluation contributions. The projected record is 1,581,056 bytes, 61,440 bytes above W56 gate/up with native down, or 600 MiB more for 10,240 experts before additional overhead. Two guarded runs encoded the E93 and E116 down weights. Independent CPU reconstruction checked both payloads, source fingerprints and unchanged native gate/up bytes. On 57 held-out routed contributions, pooled CPU relative L2 versus official BF16 was 8.487% for native, 7.776% for W56 gate/up with native down and 7.319% for native gate/up with W48 down. The city-tool slice favored W48 down, 6.934% versus 7.829% for W56 gate/up. Multilingual prose favored W56 gate/up, 7.714% versus 7.739%. This compares dequantized weights through CPU BF16 boundaries. Native W48 down arithmetic and timing remain open.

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

The local implementation at `4a288f9d` repeated the split and unsplit comparison on the normal request path with instrumentation, FP8 KV, a 20 GiB plan, a 2,048-row workspace and no prefix reuse. All recorded layers and both raw logit vectors matched. Disabling the selector in the test harness reproduced the mismatch, with 247,024 differing prompt logits and KL 0.79750. This establishes exact agreement on one short fixture. The clean binary also matched both archived eight-token continuations at 7,937 and 8,193 prompt tokens, under both chunk schedules and both FP8 and default NVFP4 KV. The first placement checker recognized only the FP8 startup text. A separate offline audit validated the NVFP4 reservations, fills, IDs and teardown against its archive. These longer runs establish emitted-ID agreement only.

The matched FP8-QSA vendor reference and native continuation agreed on the top three after forcing the same token, with vendor-to-native KL 0.000136. The vendor reference recomputed all 34 rows. This comparison leaves incremental parity and live rollback open, even with the separate 256K retrieval success.

### Wide prompt boundaries

The [7,936-row candidate](execution.md#adaptive-prefill-results) borrowed a 256-row page to split 7,937 tokens into 7,680 + 257. It preserved the original singleton for 8,193 tokens as 7,936 + 256 + 1. For each KV format, FP8 and default NVFP4, both eight-token continuations matched the corresponding 4,096-row controls. FP8 used preloaded banks. NVFP4 loaded 9,518 records during the first request and nine during the second at both widths.

The 16,384-row prototype on `60292d33` preserved the 16,385-token continuation but diverged on generated token seven for 16,401 prompt tokens. The failing split was 16,384 + 17 against a 7,936 + 7,936 + 529 control. Timing stopped at this failure. On `56cc69bd`, borrowing a page changed the split to 16,128 + 273. Both eight-token continuations then matched, including the 16,384 + 1 case.

The wider-prompt checks measured greedy output IDs. Verify raw logits, retained state and the next decode step across partitions before using these cases to establish precision equivalence.

### NF4 host PLE screen

The promoted lookup was reconstructed for the archived 32,612-token prompt and the 127 output IDs that are fed back. It made 523,824 record requests spanning 284,522 distinct IDs. The CPU quantization screen compared 3,072 exact scaled FP8 records sampled across all 128 shards and three reuse strata. Positive controls covered n-gram EOS and signed wrapping, decode values and nibble packing.

| NF4 group size | Packed bytes per record | Projected table GiB | Frequency-weighted relative RMSE |
|---:|---:|---:|---:|
| 32 | 72 | 10.73 | 8.78% |
| 64 | 68 | 10.13 | 9.25% |
| 128 | 66 | 9.84 | 9.57% |

The FP8 control is 128 bytes per record and 19.07 GiB. Group32 reduced distinct 4 KiB pages by 0.84% on this fixture while preserving the request count. A page-aligned layout that prevents straddling reduced the distinct-page count by 2.18%, using 10.90 GiB. Group128 crossed the pinned pool boundary at 7,936 prompt rows, from eight 2 MiB loans to eight 1 MiB loans. Padding records to 16-byte alignment would erase that crossing.

The planner models a pinned table only when the full expert store fits in host RAM. Group32 lowers that projected resident threshold to about 28.62 GiB before runtime workspace, from 36.96 GiB with FP8. The promoted Flash-Next loader refuses both fully host-resident experts and the pinned-table plan. At 12 GiB both stores use the artifact, with the same projected device slot count after conversion. A linear upload model would save about 1.10 ms from the prior 2.517 ms trace, before expansion and record quality are considered. This CPU test measures record distortion and projected bytes, with model quality and serving cost still open.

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

An independent 4K decode trace recorded 3,072 layer-zero picks across 384 positions. Of 256 experts, 201 appeared and 46 were picked one to three times. Expert 93 had no picks and expert 116 had four. The trace has route IDs without input activations or routing coefficients. The refit still needs paired captures on disjoint conversations. The frozen capture plan allocates up to 457 mixed rows across two calibration and two held-out conversations, with a route census across the complete prompts and decode windows.

The live capture matched the four archived continuations under host routing and copied 4,165 layer-zero route rows and 457 mixed BF16 input rows. Each route includes its native BF16 coefficients. The two calibration prompts provide six naturally selected sampled rows for expert 93 and 27 for expert 116. The separate held-out prompts provide 11 and 46. The guarded run took 43.275 s and returned to its starting device allocation count. The held-out pilot required at least 16 calibration operands. Expert 93 had six and was left unfitted. Expert 116 qualified on 27 pooled operands. Its route-weighted calibration error was 8.398% with the original codes, 7.950% with 0.1 damping and 8.149% with 1.0. The 0.1 variant was frozen before held-out scoring. It changed only legal gate/up E2M1 codes and retained the original block scales, global scales and NVFP4 down weights.

Across the two held-out conversations, route-weighted final relative L2 fell from 8.472% to 7.975% over 46 rows, with 8.502% to 7.960% on 27 city-tool rows and 8.436% to 7.993% on 19 multilingual rows. Unweighted pooled error fell from 8.934% to 8.423%. Fixed-scale nearest-code and fixed-code scale controls both reproduced the original numerical errors. The CPU reference used FP32 matmuls with BF16 projection and SwiGLU boundaries and disabled activation quantization. Only two held-out rows were decode. Testing native W4A4 arithmetic, rare experts and model quality remains open.

A follow-up CPU replay kept the same frozen fit and paired the original and fitted gate/up codes with activation quantization and the original down weights. Route-weighted error was 12.784% against the official BF16 control for the original codes and 12.166% for the fit. Both held-out conversations improved at the pooled level. The worst multilingual row rose from 20.167% to 20.409%. In the 13 archived native diagnostics, five rows matched every recorded field. The other eight diverged at activation packing, where the CPU uses a rounded reciprocal in place of the device's approximate instruction. The CPU also uses its own exponential for SwiGLU. The native CUDA follow-up matched all 13 archived checkpoints before scoring the same 46 held-out operands with DP4A. Both arms used identical native input packs. The fused gate/up matched separately materialized DP4A projections and the native down matched the scalar check on each arm's packed intermediate. Route-weighted output error fell from 12.846% to 12.142% pooled, from 12.826% to 12.070% on city-tool rows, and from 12.870% to 12.226% on multilingual rows. The worst multilingual row worsened from 20.169% to 20.461%. The two decode rows remain too sparse for a separate conclusion. CPU and device matched every recorded field on eight held-out rows in each arm. The guarded operator run took 3.299 s. This establishes the refit's effect on the sampled expert outputs under native arithmetic. Full-model quality and transfer to rare experts remain open. The existing route capture identified 58 naturally routed expert 93 positions in the 4K calibration conversation, including the five with saved inputs. The recapture keeps the same four requests and copy count, adds the other 53 positions and excludes all held-out input from fitting. Its verifier requires every route hash and all 404 overlapping inputs to match the previous receipt byte for byte. The held-out inputs remain the same 11 observations in two conversations. The recapture accepted all four exact routes and all 404 overlapping input rows in 41.504 s. Expert 93's calibration-only choice was 0.1 damping, with error 10.848% to 9.648% on 59 rows, 58 from the 4K conversation. On the same 11 held-out inputs the weight-only output error moved from 9.099% to 9.024%. City-tool improved from 9.452% to 8.859% over two rows. Multilingual regressed from 8.988% to 9.074% over nine rows, and its two decode rows went from 9.117% to 9.626%. These CPU results favor retaining the original expert 93 codes on this evidence.
