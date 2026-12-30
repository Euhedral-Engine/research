# Qwen4 execution on one RTX 5090

[Ranked experiments](README.md) · [Mixed precision](quantization.md) · [Papers](papers.md)

## What the current measurements establish

The [official architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B) has 40 layers, 30 Gated DeltaNet (GDN) blocks, 10 sparse-attention (QSA) blocks, 256 routed experts per layer, eight selected and one shared. Hidden width is 2,048 and each routed intermediate is 512. The [NVIDIA release](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) is already mixed. Routed weights and activations are NVFP4, the n-gram table is FP8, and fixed floating-point weights are BF16. Older Flash-Next measurements use different dimensions and routing counts.

| Local observation | Interpretation |
|---|---|
| Same 32,612-token input, 128 generated IDs, 4,096-row chunks. Raising the cap from 20 to 25 GiB moved 7,704 slots to 10,240. Cold TTFT fell from 15.265 to 9.524 s, repeat from 13.223 to 6.796 s. Repeat expert reads went from 35,178 to zero. | Residence nearly halved repeat latency. Repeat decode moved only from 26.25 to 27.46 tokens/s in one pair. This does not establish a robust decode win. |
| 128K TTFT was 28.861 s at 26 GiB versus 72.609 s archived. At 27 GiB the 262,112-token check reached first token in 57.381 s, 90.950 s including startup and guard work. | Both retrieved phrases passed after accounting for terminal EOS. One retrieval prompt provides limited quality evidence. Different contexts and model-cache states prevent a clean cross-length speed comparison. |
| Grouped, keyed 4K decode had 13,834 fully resident layer routes out of 15,360, with 6.44 ms/token idle overlapping resident route confirmation. A marker-only change moved time elsewhere. | Eliminate the host decision on the steady path. Do not count the entire overlap as recoverable latency. |
| Joined BF16 draft worker, 512+512, 33.75 tokens/s and 16.54 s versus a saved ordinary 30.22 and 18.27 s. Idle co-resident worker control measured 28.36 and 19.39 s. | A real one-workload win with 512 matching IDs. Re-test after changing placement and routing. The separate worker result does not establish native serving throughput. |

The 6.845 s traced repeat prefill at full residence supersedes the earlier 1.067 s RAM-cached trace for prioritization. A **5% throughput increase needs about 326 ms saved** in this fixed window. The table shows the speedup needed if only one category changes. Overlap and queue timing can move.

| Exclusive category | ms | Share | Required category speedup |
|---|---:|---:|---:|
| GPU idle | 1,384.84 | 20.23% | eliminate 23.5% of idle |
| Expert tensor-core projections | 1,342.26 | 19.61% | 1.32× |
| BF16 dense projections | 1,325.87 | 19.37% | 1.33× |
| Expert activation and combine | 1,290.45 | 18.85% | 1.34× |
| GDN and FIR | 497.57 | 7.27% | 2.90× |
| Scalar expert projections | 381.73 | 5.58% | 6.84× |
| QSA and indexing | 312.35 | 4.56% | impossible alone here |

A 2× gain over the **entire** dense category with everything else held fixed would yield about 10.7% more prefill tokens/s. The head's median 0.6124 ms at roughly 30 tokens/s represents only 1.84% of the decode period. The 970 MiB matrix is worth compressing primarily for placement. Direct idle immediately before n-gram uploads was 0.041 ms warm and 162.52 ms cold. The [later grouped trace](execution.md#grouped-prefill-results) exposed a longer wait before submission. Recheck the host path on that build.

## Execution probes that can preserve outputs

### Startup module cache

The Linux x86-64 Flash loader in `f25c4765` reuses compiled CUDA modules across launches of a manifested installation. A change in sources, headers, compiler, options or GPU target selects fresh entries. On a cache miss or an unusable entry, the loader compiles the module. This is separate from the prebuilt images used in device tests.

The earlier scratch overlay on `9c89682c` reused compiled CUDA modules across two processes on the same SM120 GPU. Both used the same package, 3,964 + 128 workload, FP8 KV and fully published expert bank. File operations were traced and the CUDA driver cache was disabled in both arms. The catalog time is included in the readiness times.

| Module cache | Catalog s | Model ready s | Runtime ready s | TTFT s | Decode tokens/s | Request s |
|---|---:|---:|---:|---:|---:|---:|
| Empty | 65.066 | 73.357 | 77.868 | 5.147 | 35.42 | 8.732 |
| Reused | 0.843 | 11.057 | 15.646 | 5.285 | 35.87 | 8.825 |

The first verifier expected a log entry before logging was initialized. The corrected check derived the cache namespace from the package manifest and verified ten misses and atomic installs on the original cold run. The warm process read all ten entries without changing their bytes. Symbol resolution, placement, generated IDs and shutdown accounting matched.

This traced comparison saved 62.223 s to runtime readiness with driver caching disabled. It measures a cold compile against a warm application cache. Normal restarts have a different baseline.

**Normal driver caching.** On `cb2ec62d`, starting with both caches empty and application caching disabled took 42.574 s to runtime readiness. The next process populated all ten application entries in 8.485 s using a primed driver cache. Each untraced comparison process below started with a separate copy of the same 34-entry NVIDIA driver cache. All used the same 3,964 + 128 fixture and reproduced the archived greedy IDs with zero measured expert transfers.

| Pair and application cache | Catalog s | Model ready s | Runtime ready s | TTFT s | Decode tokens/s | Request s |
|---|---:|---:|---:|---:|---:|---:|
| First, reused | 0.450 | 7.351 | 7.569 | 0.599 | 103.01 | 1.832 |
| First, disabled | 0.750 | 8.824 | 9.084 | 0.853 | 108.51 | 2.023 |
| Reverse, disabled | 0.700 | 6.539 | 6.655 | 0.543 | 108.33 | 1.715 |
| Reverse, reused | 0.220 | 6.500 | 6.720 | 0.587 | 90.76 | 1.986 |

The catalog loaded 300 and 480 ms faster with application caching. Runtime readiness improved by 1.515 s in the first pair and took 65 ms longer in reverse. A separate traced warm start opened all ten entries read-only with identical file hashes. Keep the measured catalog improvement separate from whole-startup claims. Repeat with cold and primed driver caches, isolating initialization outside catalog loading. The application cache merged with the resident decode changes. The source tree at `1a942ab2` matches the measured revision.

The saved timestamps also separate bank publication and the model-to-runtime handoff. In the reverse order, reuse saved 86.735 ms in bank publication, while the other model initialization took 527.670 ms longer and the final handoff took 104.092 ms longer. The model initialization residual includes time on both sides of catalog loading. The catalog duration was logged to 10 ms, with no start or finish timestamp on the driver's clock. A matched repeat can stamp those two catalog boundaries and existing publication markers without adding CUDA calls.

A recorder using a single startup clock completed both orders with the original 34-entry driver seed and the same exact 4K fixture. Without the application cache, the driver cache grew to 56 entries and catalog work took 29.970 and 30.069 s. With the application cache, catalog work took 0.221 and 0.286 s and the driver cache grew to 36 entries. Runtime readiness savings were 33.349 and 31.610 s. Publication differed by 22 and 12 ms, in opposite directions. The large gains apply to the supplied seed, which left the instrumented driver's compilation uncached. A repeat with identical copies of the resulting 56-entry seed also recompiled in the application-disabled arms. Both added the same 22 payload filenames and 19,496,128 bytes, versus the same two payloads and 2,054,368 bytes with application reuse. Catalog time moved from 29.984 to 0.222 s and from 36.813 to 0.211 s. Runtime readiness improved from 39.210 to 9.029 s and from 45.774 to 8.491 s. Bank publication changed by less than 12 ms in either pair. These runs again measure avoided compilation. The 22 new keys differed from the previous wrapper's added keys while all 22 payload hashes matched as a multiset. Both orders agreed within each wrapper, including across distinct private cache and temporary paths.

A confirmation used the resulting 78-entry seed and kept both processes in the precise working directory that produced it. Both arms reproduced the 128-token 4K continuation, moved no expert records during the request and retained all 76 binary driver cache entries (64,907,200 bytes) byte for byte. The metadata timestamp advanced in each process. With the application cache disabled and reused respectively, catalog load took 0.828 and 0.216 s, and runtime readiness took 6.631 and 6.105 s. Bank publication remained at approximately 3.299 s. This single pair adds a 0.612 s catalog saving and a 0.526 s readiness saving under primed conditions. The earlier two primed orders still bound the observed variation in total readiness.

### Expert bank startup reads

A scratch driver on `01ffc174` varied the number of concurrent file reads while populating all 10,240 experts (18.16 GB). Each run started with warm application and driver caches, retained all ten application cache entries and matched the 3,964 + 128 continuation with no measured expert transfers. Publication ends when the bank is available. Startup also includes the rest of model initialization. Savings use unrounded times.

| Concurrent reads | First arm | Publication s | Saved s | Startup s |
|---|---:|---:|---:|---:|
| 8 → 16 | 8 | 3.363 → 3.015 | 0.347 | 9.404 → 8.083 |
| 8 → 16 | 16 | 3.317 → 2.996 | 0.321 | 8.475 → 8.258 |
| 16 → 32 | 16 | 3.004 → 2.852 | 0.152 | 10.513 → 7.958 |
| 16 → 32 | 32 | 3.003 → 2.858 | 0.145 | 7.797 → 8.351 |

The historical warm resident configuration favored 16 reads for bank publication. Both orders saved over 0.32 s during publication with the existing 28,377,088 pinned staging bytes and 1,792 extra bookkeeping bytes. Moving to 32 saved another 0.145–0.152 s in that stage, doubled pinned staging and slowed startup in reverse order. The current startup planner passes `memory.weight-streaming.concurrent-reads` into the bank publication window. Both eight and 16 use the 16-slot staging floor on this eight-expert route. The same setting also affects live file-backed reads, so keep the general default at eight.

The startup pairs seeded the application and CUDA driver caches. The publisher prefers direct I/O for aligned ranges and can retry a refused direct read through the buffered handle. The original receipts lack direct completion and retry counts, and the storage controller cache state was unmeasured. The current-build comparator passed CPU controls for completed direct and buffered bytes, retried reads, and CRC completion. Each arm preserves and checks its continuation and actual I/O counts. An arm with buffered retries can still validate publication and output, while the direct-only timing comparison requires all four arms to complete directly.

The follow-up at `c8b05cfb` ran 8, 16, 16, then 8 in separate processes with matching application and CUDA driver cache seeds. Each arm completed and CRC-checked all 10,240 expert reads, totaling 18,161,336,320 direct bytes with zero buffered completions. All four reproduced the archived continuation, kept the full bank, and retired cleanly.

| First arm | Publication at 8 → 16 (s) | Runtime ready at 8 → 16 (s) |
| --- | ---: | ---: |
| 8 | 3.522 → 3.045 | 10.419 → 11.180 |
| 16 | 3.373 → 3.244 | 12.070 → 12.218 |

The 16-read window saved 0.128–0.477 s in publication and added 0.148–0.761 s to runtime readiness. It used the same pinned staging and 1,792 more admitted host bytes. Keep eight as the general default. Direct completion establishes the observed I/O mode, while physical storage cache state remains unmeasured.

### Native bank checksums and runtime readiness

**Space-time framing.** The loader can skip a CPU checksum pass over 18.16 GB after reading the native expert records. The full bank becomes available once the transfers and route-table work finish. This changes the integrity guarantee. The operator selects the model. The candidate keeps the file guards, layout, length and completion checks, but a change to payload bytes that preserves the layout and length can go undetected at startup. The Qwen4 MoE converter verifies the source digests. A separate offline verifier can check stored record CRCs. Startup requires no offline approval. This comparison covers full native startup only.

The paired test used four fresh processes on the RTX 5090. The control at `9c02c65c` checked all 10,240 record CRCs. The local candidate at `a5ae5e83` checked none. Both used eight concurrent reads, 16 pinned slots (28,377,088 bytes), a 7,936-row prefill limit and FP8 KV. Admission was identical at 26,828,553,888 device bytes and 1,193,053,968 host bytes. The earlier read-window experiment used a different build and memory plan.

| Order | CRC | Bank publication (s) | Runtime ready (s) | Catalog (s) |
| --- | --- | ---: | ---: | ---: |
| 1 | On | 3.216607 | 8.008511 | 0.23 |
| 2 | Off | 3.099034 | 8.143390 | 0.24 |
| 3 | Off | 3.050846 | 8.572425 | 0.23 |
| 4 | On | 3.338310 | 8.726243 | 0.24 |

Skipping CRCs shortened publication by 118 ms in the first pair and 287 ms in reverse order. Runtime readiness took 135 ms longer in the first pair and 154 ms less in the second. The bank became available sooner in both orders. There was no consistent end-to-end startup win.

Every process completed 18,161,336,320 bytes in 10,240 direct reads with zero buffered completions or retries. After a three-token warmup, the same 3,964-token prompt reproduced all 128 archived IDs with zero expert transfers. All four processes started with the same ten application modules and 34 driver binaries. Each retained the original payloads and added two driver files with the same contents as two binaries already present. These observations leave driver cache hits and physical storage cache state unknown.

The first setup stopped at an outdated memory check. Two pilot runs then exposed the extra driver filenames. The new protocol fixed both allowed payloads by size and SHA-256 before the four fresh runs and required the original files to remain unchanged apart from driver bookkeeping. The table excludes those setup and pilot attempts.

### Pack once before top-k consumers

The converter checks gate/up bit equality and per-layer input scale identity across all experts. The current layer gathers the mixed BF16 row by token, packs it, projects gate/up with SwiGLU, packs down, projects down and applies the route weight. A repeated token's first pack is a function only of its mixed row and this layer's gate/up input scale. Down inputs depend on the expert.

1. Issue the existing deterministic quantizer on distinct mixed rows when available. It can run independently of top-k planning. Preserve the BF16 rounding boundary, reciprocal details, FP8 scales, FP4 pair order and code-plane alignment.
2. Compare direct token indexing in gate/up against compacting already-packed rows and a fused per-span gather/pack. Index both code and scale planes. In the indexed variant the scale base follows the total source row count, while output bounds still follow the expert's routed row count. Watch the second half-tile and masked last rows.
3. Retain packed storage until every consumer retires, including cancellation and rejected speculative prefixes. Keep expert leases, reduction order, down packing and the fallback path unchanged. Avoid a new wait for the host plan before producing the packed rows.
4. For 4,096 rows the first pack falls from 32,768 logical packs to 4,096. At 1,024 code plus 128 scale bytes per row that is 36 to 4.5 MiB of payload. The pair-sized BF16 gather region is another 128 MiB at this shape. Planner savings depend on scratch sharing and the maximum live stage. The eight expert reads remain.
5. Compare against the recorded 75,715 gathers and 151,430 quantize launches. Their 468.21 and 561.44 ms totals can overlap and the latter includes down. Require identical packed bytes, routing, weighted outputs and final IDs over repeated and permuted row indices, partial tiles, one-row and two-row verification. Measure unprofiled TTFT after the operator passes.

### Shared packing results

In four operator cases on the scratch build, direct packing from the original BF16 row and shared indexed packing matched the existing gather path through ordered combination for all 2,120 routed pairs. Only the first row came from a real layer-three sample. The larger cases exercised deterministic variants and partial tiles. All 14 malformed cases were refused. Reversing the reduction changed 1,228 of 2,048 BF16 outputs. The diagnostic readbacks preclude a timing comparison between these operator variants.

The timed test used the original gather and the shared indexed variant on a single warmed bank. It ran gather, indexed, indexed, gather in one process with a 25 GiB GPU cap, FP8 KV, mapped PLE and 10,240 resident experts. Each request consumed 32,612 prompt tokens in eight chunks with zero prefix reuse. All four produced the same 128 IDs and 116,355 expert hits with no expert transfers. The indexed path ran 320 shared packs, one per layer per chunk, reusing up to 4.5 MiB of existing gather storage.

| First arm in pair | Gather prefill tokens/s | Indexed prefill tokens/s | Throughput gain | Gather request s | Indexed request s |
|---|---:|---:|---:|---:|---:|
| Gather | 4,313.40 | 5,289.70 | 22.634% | 12.658 | 11.379 |
| Indexed | 4,736.53 | 5,328.81 | 12.505% | 11.959 | 11.055 |

All 16 paired chunks improved. Use the smaller gain for planning because the initial gather arm was slower than its repeat. The measurement includes scheduling and launch changes. Ordinary decode was unchanged by design and varied in both directions. Shared indexed packing landed in `ef3ab118` and is present in the promoted default. The current resident graph packs alongside routing and the indexed consumers wait on that pack. Indexed prefill requires the eligible geometry and both indexed kernels. Other shapes keep their existing paths. The direct per-pair packing alternative has operator parity only.

### BF16 row tiles

Keep the 64-row tile. An isolated SM120 operator compared 64 and 128 rows on BF16-rounded synthetic inputs and weights. All 39 output comparisons matched bitwise, including checks for unwritten output and tail overwrites. The comparator detected a flipped bit. An initial launcher selected an interpreter without Torch and stopped before CUDA initialization. The corrected run used four interleaved CUDA event batches per tile, each averaging 12 launches.

| Input × output width at 7,936 rows | Median 64-row ms | Median 128-row ms | Time change |
|---|---:|---:|---:|
| 2,048 × 8,192 | 2.4018 | 3.3559 | +39.72% |
| 2,048 × 4,096 | 1.7390 | 2.1129 | +21.50% |
| 4,096 × 2,048 | 1.9332 | 2.1524 | +11.34% |

The largest projection slowed at all four tested lengths. At 3,964 rows the smaller two took 4.29% and 5.60% less time. At 4,096 rows the 2,048 × 4,096 projection took 7.07% less. Those isolated wins do not justify a global change. No serving throughput was measured.

### Keep the resident route on device

Bind a stable table only after every addressed record is published and protected against replacement. Capacity for 10,240 does not prove that every entry is loaded. Use the ordinary miss path before readiness. Compare with a control holding the identical bank and leases. Record D2H count, CPU enqueue gaps, device idle, whole-step GPU time, and cleanup after cancellation. The local layer-three test found that reversing reduction changed 1,228 of 2,048 BF16 results. Keep the original accumulation order.

[MonoMoE](https://arxiv.org/abs/2609.04244) suggests mapping a few tokens onto the fine N dimension and distributing work across weight tiles. [DA-MoE](https://arxiv.org/abs/2607.23099) suggests picking tile families from the actual routing histogram. Start with one-row and two-row groups, then the observed prefill distribution. Benchmark scalar, skinny and tensor-core cutovers including padding. [GC-MoE on SM120](https://arxiv.org/abs/2611.16219) is a warp-level implementation reference for consumer Blackwell. Its FP8×FP4 arithmetic is a separate numerical candidate. Once pointers and dependencies are stable, measure graph replay over route through combine. Capturing only the old stable fragments left a small opportunity.

### Device routing results

December 26, 2026. A scratch driver on the `e0485f20` archive used a 25 GiB device budget, 32K context capacity, FP8 KV, 4,096-row prefill chunks, mapped PLE and one sequence. Both arms in each pair shared the same fully published 10,240-record bank. Only ordinary single-row decode changed. Each process measured startup separately, including the one-time cost to publish the bank.

| Prompt + output | First arm | Host tokens/s | Device tokens/s | Host request s | Device request s | Bank publication s |
|---|---|---:|---:|---:|---:|---:|
| 512 + 512 | Host | 25.52 | 74.20 | 20.390 | 7.276 | 2.816 |
| 512 + 512 | Device | 26.50 | 73.87 | 19.678 | 7.291 | 2.832 |
| 3,964 + 128 | Device | 25.05 | 99.30 | 5.892 | 2.129 | 2.830 |

All generated IDs matched the archived controls. Neither arm transferred or evicted experts during measurement. All three trials refused incomplete publication, exercised cancellation and forced status failure, then released the leases and returned tracked device bytes to zero. The experiment removed 760 graph nodes per row together with intermediate callbacks, planning, readbacks and cache requests. The paired result measures their combined effect.

The 99.30 tokens/s result spans only 127 decode intervals. Later segments of the longer trials varied from 59.7 to 86.2 tokens/s. Prefill followed its original path. Check production startup, partial-bank fallback, cancellation, shutdown and 32K, 64K and 128K rates before extrapolating. Reprofile the head because its earlier 0.6124 ms would occupy about 4.5% of a 74 tokens/s step if unchanged.

The longer scratch trials slowed inside the active graph. In the host-first trial the device arm's first and last windows averaged 9.96 and 16.72 ms from admission to retirement. The reverse order showed 9.78 and 13.59 ms. Gaps between quanta stayed below 0.07 ms on average in each window. These timestamps include both GPU work and scheduling. Profile both before choosing another capture boundary.

The first integrated startup test on local build `ba9b71db` published all 10,240 records and reproduced the 512 reference IDs with zero expert traffic during the request. Decode reached 101.85 tokens/s, TTFT was 0.387 s and the request took 5.404 s. Startup took 37.922 s separately, including 27.12 s of module compilation and 3.393 s of bank publication. All leases retired and tracked memory returned to baseline. This 512+512 run was a single device arm. The subsequent comparisons use the combined build below.

### Matched production results

Revision `392752c2` combined static routing with shared prefill packing. Both changes landed on the integration branch at `5a8b4ae9`, with device routing opt-in. Both arms used the same engine and native code, FP8 KV, 4,096-row chunks, mapped n-grams and a 12 GiB host cap. The device cap was 25 GiB for 4K and 32K, then 26 GiB. The host control settled the full expert bank before warmup. The device arm published it during startup. All pairs matched prompt, generated IDs, positions and placement. There were zero measured expert transfers and no retained device allocations at shutdown.

| Prompt + output | Host → device decode tokens/s | Speedup | Host → device TTFT s | Host → device request s | Request time saved |
|---|---:|---:|---:|---:|---:|
| 3,964 + 128 | 26.87 → 108.51 | 4.04× | 0.824 → 0.929 | 5.551 → 2.100 | 62.2% |
| 32,612 + 128 | 26.92 → 72.82 | 2.71× | 6.208 → 6.980 | 10.927 → 8.724 | 20.2% |
| 63,362 + 128 | 26.32 → 92.66 | 3.52× | 12.918 → 13.175 | 17.744 → 14.545 | 18.0% |
| 128,000 + 64 | 26.80 → 95.66 | 3.57× | 26.154 → 26.221 | 28.505 → 26.879 | 5.7% |

Each row is one matched pair with startup excluded. The original host harness refused a measurement after only 10,239 of 10,240 transfers had retired. The 32K–128K host trials used a corrected harness that waits for the cache owner to observe completion. Both paths used shared packing, so this comparison cannot attribute any prefill improvement to it. TTFT increased in all four pairs. Repeat the 32K comparison in both orders to investigate the 0.772 s TTFT increase and lower decode rate before selecting a default.

For a short tool response, the relevant quantity is how many decode intervals repay the extra TTFT. Divide the TTFT increase by the difference in reciprocal decode rates. The 32K pair needs roughly 33 intervals after the first token at its measured average rates. Test 16-, 32- and 64-token replies on this prompt in both orders before assuming shorter tool turns benefit.

At 20 GiB the 4K fallback used host routing with 7,704 slots and demand fills. It matched all 128 IDs at 2.424 s TTFT and 23.54 decode tokens/s. Cancellation after 486 expert hits produced zero tokens and a fresh request matched the expected warmup. Keep partial-residency results separate from the fully populated comparisons.

### Using spare memory for prefill

The 26 GiB device arm spent 0.659 s of its 26.879 s request on the 63 decode intervals after the first token. Even eliminating all of them would save only 2.45%. Raising request throughput by 5% requires saving 1.280 s. Start with prefill for this long-input, short-output workload.

A second run on `392752c2` let the planner use available device memory. It repeated the 128,000-token input, FP8 KV and 12 GiB host budget with no prefix reuse. All 64 generated IDs matched the capped arm. Both used 32 chunks, the same 10,240 resident experts and zero measured expert transfers.

| GPU budget | Maximum rows | Prefill tokens/s | TTFT s | Decode tokens/s | Request s |
|---|---:|---:|---:|---:|---:|
| 26 GiB | 4,096 | 4,881.63 | 26.221 | 95.66 | 26.879 |
| Automatic | 4,096 | 4,754.71 | 26.921 | 96.66 | 27.572 |

The automatic run saw 30,940 MiB free at entry and 30,424.44 MiB after CUDA setup. Its 25,847.93 MiB plan already included the 700 MiB system reserve and 1,024 MiB runtime allowance. That left 4,576.51 MiB uncommitted. Peak reported use was 25,686 MiB, with at least 6,483 MiB free. Cold startup took 42.207 s separately. Tracked device allocations returned to zero. The single automatic run was 0.693 s slower with unchanged placement. Repeat in both orders before attributing that difference to budget selection.

The adaptive planner grows by 256 rows only while the full bank, routing metadata and host staging still fit. At a fixed 26 GiB, a 7,936-row workspace would leave only 10,215 expert slots in the planner replay. Preserve full residency first. Record the actual chunk sequence because a numeric setting alone does not establish the executed width.

### Explicit prefill widths

A local planner check on `93414d51` honored both requested widths for 3,964 + 128. At 2,048 rows the two chunks used 2,048 and 1,916 rows. The request recorded 17,731 expert hits, 1.156 s TTFT, 101.96 decode tokens/s and 2.402 s total. At 4,352 rows a single chunk used 3,964 rows, with zero hits, 0.475 s TTFT, 106.58 tokens/s and 1.667 s total. Both kept the full bank resident, transferred zero experts and matched the archived output. A canceled 2,048-row run emitted no tokens and its fresh retry also matched. Startup rejected 4,097 rows because widths above 4,096 must be multiples of 256. Use the smaller setting when memory requires it. The split also changes how the engine accesses experts.

### Adaptive prefill results

On `faea3007`, the 128K repeat compared both widths in one process with the wider arm first and automatic GPU budgeting for both. Each used device routing, 10,240 resident experts, FP8 KV, mapped n-grams and a 12 GiB host budget. All timings below exclude startup. Every arm matched the archived greedy IDs with no prefix reuse or expert transfers during measurement. Tracked device allocations returned to zero. The runtime landed on the integration branch at `11a37798`. The intervening changes added a host workspace test and clarified configuration documentation.

| Input + output | Comparison | Maximum rows | Chunks | Prefill tokens/s | TTFT s | Decode tokens/s | Request s |
|---|---|---:|---:|---:|---:|---:|---:|
| 128,000 + 64 | First wide run | 7,936 | 17 | 6,114.39 | 20.934 | 68.31 | 21.856 |
| 128,000 + 64 | Paired repeat, first | 7,936 | 17 | 5,864.79 | 21.825 | 92.53 | 22.506 |
| 128,000 + 64 | Paired repeat, second | 4,096 | 32 | 5,090.91 | 25.143 | 96.92 | 25.793 |
| 3,964 + 128 | Automatic | 7,936 | 1 | 5,610.31 | 0.707 | 107.79 | 1.885 |
| 32,612 + 128 | Automatic | 7,936 | 5 | 6,131.70 | 5.319 | 80.08 | 6.904 |
| 63,362 + 128 | Automatic | 7,936 | 8 | 6,386.17 | 9.922 | 100.33 | 11.188 |

**Keep the 7,936-row ceiling.** In the paired repeat, request time fell 12.74% and request throughput rose 14.60%. Expert cache claims fell from 298,455 to 163,231. The wider plan used 817.73 MiB more, leaving 3,758.71 MiB uncommitted after reserves. The first wide run's 68.31 decode tokens/s did not repeat. The last 16 intervals in the paired run reached 97.38 tokens/s wide and 97.63 fixed. Both widths ended prefill with the same 1,024 rows.

The shorter workloads used [archived device controls](execution.md#matched-production-results) from a different build with fixed GPU budgets. At 32K, chunks fell from eight to five and request time from 8.724 to 6.904 s. At 64K, chunks fell from 16 to eight and request time from 14.545 to 11.188 s. The 4K request took 2.100 s on the archived build and 1.885 s here. Both fit one chunk, so chunk count cannot explain the difference.

### Reviewed default-profile benchmarks

The reviewed follow-up branch at `75da34ca` ran the same README fixtures on the RTX 5090. The request used Qwen4-35B-A3B NVFP4, FP8 KV, the original BF16 head, and automatic 7,936-row prefill capacity. Each context ran in a fresh process with a short warmup before request timing. All archived IDs and quantum boundaries matched. All 10,240 experts stayed resident with zero request transfers, and every process returned tracked GPU allocations to baseline. The request samples establish the reviewed build's behavior across contexts. The paired direct-read screen above measures the speed change.

| Context | Input + output | TTFT s | Decode tokens/s | Request s | Full load s |
|---|---|---:|---:|---:|---:|
| 4K | 3,964 + 128 | 0.438 | 134.99 | 1.378 | 8.06 |
| 32K | 32,612 + 128 | 3.365 | 115.88 | 4.461 | 11.54 |
| 64K | 63,362 + 128 | 6.299 | 114.15 | 7.412 | 13.57 |
| 128K | 128,000 + 64 | 13.264 | 111.75 | 13.828 | 20.03 |

The grants peaked at 55.15 °C and retained at least 5,811 MiB free. Full-load time includes model startup and warmup. The branch merged into rust/next-21 at `4bb201c2` after Linux Bazel, Windows, and all device groups passed on the test-corrected head. The tested production and native code remained the same.

### Where 32K decode slows

For the 32,612 + 128 automatic run, compare two equal groups of 63 intervals, leaving the last decode row for validation. The unprofiled rate fell from 99.89 to 66.64 tokens/s. Mean admission-to-retirement time increased from 9.975 to 14.970 ms while gaps between quanta stayed near 0.035 ms. The next question was how much of each admitted interval the GPU spent executing.

A separate Nsight trace on `faea3007` matched all 128 output IDs and 47,593 expert cache hits with zero measured transfers. The single stream used 211,313 ordinary launches and no CUDA graph launches across 127 decode rows. The first analyzer rejected valid interleaving of independent shared and routed work. The corrected check validated both branches before each of 5,080 joins and rejected the archived host route and reordered operations.

| Profiled mean ms per interval | Early | Late |
|---|---:|---:|
| Embedding start to next embedding start | 13.407 | 19.128 |
| GPU active | 8.531 | 8.559 |
| GPU idle | 4.877 | 10.569 |
| Of idle, before the next ordinary kernel API entry | 3.088 | 8.475 |
| Of that delay, block to first expert branch | 0.522 | 2.086 |
| Waiting to submit the expert join | 0.775 | 2.808 |
| Expert finish to hyperconnection injection | 0.644 | 1.537 |
| Injection to grouped RMS normalization | 0.832 | 1.394 |

The last four rows are parts of the pre-entry delay. Most of the extra time appeared before the host entered the launch API. The seven routed expert operations were already tightly submitted when contiguous. Profiling added overhead, and Nsight reported a driver compatibility warning. The trace identifies where to test, without establishing how much time is recoverable.

At the archived 80.08 tokens/s and 6.904 s request time, 5% higher throughput requires saving 0.595 ms per interval for decode alone or 2.589 ms across each of 127 intervals for the complete request if prefill is unchanged.

A later CUDA activity probe used the promoted eager path and the natural prelude control. The first recorder-off arm matched all 128 output IDs and reached 118.20 decode tokens/s. The first recorder-on arm stopped before model load when CUPTI returned initialization status 15. Loading matching PerfWorks libraries resolved initialization in a one-grid control. [NVIDIA CUPTI hardware event system](https://docs.nvidia.com/cupti/13.4.0/main/main.html#hardware-event-system-hes)

The repaired probe then passed all four matched natural-prelude arms. Each hardware trace recorded all 220,580 expected launches, including 211,313 decode launches, with zero drops and exact outputs. Mean decode interval overhead was 10.15% and median interval overhead was 8.99%, both outside the 2% observer gate. The slowest moving eight-step average was 10.89 ms, below the 12 ms threshold. Mean GPU active time was 6.736–6.748 ms in the instrumented arms. In one arm the HC injection to FP8 n-gram expansion edge accounted for 19.525 ms across all 127 decode steps and was the largest gap in ten. That boundary includes upload and submission. The retained data guide a lighter host timing probe for gather, publication and submission.

The host-only probe and its uninstrumented partner matched all output IDs and stayed within 2% on mean and median decode interval duration. They measured 119.15 and 117.12 tokens/s and took 4.390 and 4.389 s per request. In the probe's first 12.963 ms interval, callbacks accounted for 4.162 ms after the previous layer's injection submission. The 16 read-to-callback times ranged from 0.024 to 4.464 ms. Two were at least 4.438 ms, while every other read reached its callback within 0.084 ms. The prompt never requested either delayed record or its page. This replay observes callback delivery and logical page access. Checking page residency at the measurement boundary can distinguish prior prompt access from the actual cache state. Neither host arm reproduced a sustained slowdown.

A separate passive Linux residency probe observed all 16 first-row pages resident just before decode, including the two delayed pages from the earlier run. It performed zero prewarming reads. The first decode interval was 7.749 ms, and its slowest read reached its callback in 61.524 µs. All continuation and placement checks passed. That baseline offered no residency contrast for targeted warming. The artifact is on ext4, which lacks the copy-on-write clone needed to obtain a separate inode cheaply. A private sparse file now holds only the two delayed pages, byte for byte at their original offsets, in 8,192 allocated bytes. Four CPU cycles proved both pages absent with `mincore`, read the exact bytes and then verified both resident. The state changes applied to the private inode. A hand-driven RustEE io_uring control then alternated 16 cold and 16 warm pairs with the same two 128-byte offsets. Every read returned the exact bytes. Median submit-to-continuation latency was 17.53 µs cold and 1.89 µs warm, with a cold maximum of 35.60 µs. The two groups had median reaping-to-continuation latency below 0.12 µs. This proves a local cache-residency contrast using actual I/O. It uses private disk extents and active completion polling. The built serving witness routes just these two records through the private file in both arms and verifies residency at issuance. It can test the effect of residency on the same request without assuming that the sparse extents share the source artifact's physical placement.

A separate scratch recorder compiles against the pinned RustEE transport and uses the same clock from read issue through the callback. It records entry to kernel submission, return from submission, completion reaping and the continuation. The offline verifier binds all 2,032 expected read offsets to their prompt position and head, checks byte counts and accepts an early completion before submit return. It rejected missing, duplicate, short-read and reordered-callback controls. The device run must verify exact IDs and quantify observer overhead. A reaping timestamp includes any wait before userspace polls the completion queue.

The first complete transport receipt verified all 2,032 reads, 128 output IDs and no expert movement. Its first decode interval took 14.155 ms. Fifteen reads on one ring took 3.70–3.80 ms from read start to callback, with the time accumulating before the completion reap. The remaining read reached its callback in 37 µs. The critical callback contributed 3.526 ms after layer-zero injection. In the same request, interval 116 took 22.863 ms and its last n-gram callback arrived 0.974 ms before injection ended. Injection-to-expansion submission took 0.262 ms, leaving about 20.82 ms of that quantum after expansion submission. The slowest eight contiguous intervals averaged 13.019 ms and six overlapping windows passed the 12 ms threshold. This trace distinguishes a first-interval reaping delay from the later slowdown within the request. Its same-binary control kept the existing host markers and disabled only transport tracing. The control delivered 113.00 decode tokens/s and the traced arm delivered 94.31. Mean and median periods differed by 19.81% and 22.36%, above the 2% observer gate. The control's slowest eight intervals averaged 10.327 ms. It had no callback waiting after layer-zero injection in the first interval, which still took 12.810 ms. The grants shared the host with other work and ran in one order. The pair cannot isolate observer overhead or establish the ordinary frequency of either slowdown.

A separate private cold-page request verified both target pages absent at issuance. Thirteen of the 14 ordinary heads and both redirected heads had roughly 3.6 ms submit-to-reap delays in the first interval. One ordinary head returned in 8.4 µs. The first interval took 13.157 ms with 3.474 ms waiting after injection. The complete request still decoded at 114.22 tokens/s. With both private pages warm at issuance, the same two reads took 43.55 and 36.11 µs. The other 14 heads had median callback durations of 3,626.07 µs in the cold arm and 44.87 µs in the warm arm. The first interval shortened from 13.157 to 8.522 ms. Overall rates were 114.22 and 113.92 decode tokens/s. The first-row delay cleared for ordinary heads as well as the two redirected records. The one shared-host pair does not establish that warming those two records caused the common change.

A first-ring observer bracketed the existing completion-queue checks without consuming extra entries. In the initial live receipt all 16 first-interval reads completed in four batches, with a longest observed gap of 5.498 µs between checks. That first interval took 10.078 ms and showed no millisecond-scale reap delay. Later intervals slowed from 95.68 tokens/s over the first 32 to 71.76 over the last 31. The slowest eight averaged 16.345 ms. The 20.370 ms peak arrived after every n-gram callback completed. The ring trace ended after the first interval, so it cannot locate the late slowdown. A combined private-page and poll control can test whether a cold burst coincides with a polling gap or with repeated empty checks.

A common-clock audit partitioned five accepted 32K receipts at injection end, expansion submission and quantum retirement. Every receipt matched the same 128 output IDs, natural prelude, full resident bank and FP8 KV. In the poll receipt, the last 31 intervals were 3.484 ms slower on average than the first 32. Of that increase, 3.203 ms occurred after expansion submission, 0.181 ms before injection ended, 0.067 ms between injection and expansion submission and 0.033 ms outside the quantum. Added callback wait within the injection-to-expansion interval was 0.029 ms. All read callbacks were already complete before injection in each of that receipt's slowest eight contiguous intervals, and in seven of the transport receipt's slowest eight. In each private-page arm the slowest eight averaged about 10.42 ms, with all callbacks complete before injection. These boundaries locate the measured delays in these runs. Time after submitting expansion still includes device work and subsequent host submissions.

A layer-boundary observer verified 202 ordered host marks for each of the 127 decode intervals. This arm decoded at 117.71 tokens/s. Its slowest eight intervals averaged 10.962 ms, below the 12 ms screening threshold. One 16.884 ms interval accumulated extra time across block and MoE submission boundaries, with head submission to retirement within 5 µs of its median. The marks identify intervals on the host clock and leave device kernel time unmeasured. The same binary with the layer observer off ran in a later GPU-exclusive grant on the shared host. It matched the exact IDs and placement at 101.56 tokens/s. Quarter rates stayed between 100.62 and 102.58 tokens/s, with no eight-interval window averaging at least 12 ms. Startup was 44.46 s with the layer observer off and 38.44 s with it on. Mean and median decode periods differed by 13.72% and 14.87%, outside the 2% qualification gate. This ordering does not isolate overhead. Both arms retain the same n-gram host timestamps.

A narrower follow-up pairs wall and thread CPU timestamps within synchronous block and MoE submission calls on the same thread. Applying those call boundaries retrospectively to the 16.884 ms layer-trace interval, 3.564 ms of its 8.562 ms increase over the median step lies inside those paired calls. The remaining 4.998 ms stays wall-only. A CPU-only control measured 65.3 µs median recorder overhead per 80 paired calls. Live overhead and residual attribution still need matched serving receipts. CPU time includes both kernel work on the calling thread and busy waits. Residual wall time alone cannot distinguish blocking from descheduling.

The combined cold-page and ring observer captured a different first-row pattern. Both private pages were absent at issue and returned exact bytes in 4.302 and 4.307 ms. Their ring returned empty 263 and 266 times after submission, including checks at least 4.257 and 4.285 ms after submit return. The longest unobserved interval was 0.153 ms. The other 14 heads had a 7.744 µs median callback, so this receipt did not reproduce the common delay across ordinary heads. The first interval took 16.456 ms, including 4.115 ms waiting for the callbacks after injection. The request decoded at 46.55 tokens/s. Its slowest eight intervals averaged 24.932 ms, of which 23.741 ms accrued after expansion submission. Their mean callback wait was 0.008 ms. This trace distinguishes the two cold reads from the broader late slowdown. With the same private pages resident, those callbacks arrived in 3.063 and 13.003 µs, and the median for the other 14 heads was 7.549 µs. The first interval was 9.309 ms, with zero callback wait after injection. Warm decode was 120.59 tokens/s, with the slowest eight intervals averaging 8.699 ms. Across both private-page pairs, the first-token delay repeated when the private pages were cold. The sustained late drop occurred in only one of the two cold arms.

A reproducibility check applied the existing 12 ms eight-interval screen to 12 exact same-runtime requests. Six used the natural prelude and six started the measured request directly. Every request stayed below the screen. Median decode was 119.85 with the prelude and 117.97 without it. The two cancellation runs on the same promoted revision had slowest eight-interval means of 18.150 and 11.155 ms respectively. An additional accepted observer-off control reached 116.18 tokens/s with no individual interval reaching 12 ms. Treat the unrepeatable sustained dips as benchmark variation and park additional late-stage profiling. The deliberately cold read intervention established a first-interval effect in scratch.

### Paired runtime screens

Each scratch comparison used a single binary based on `11a37798` and separate fresh starts for the control and candidate. All used FP8 KV, a 12 GiB host cap, a full 10,240-expert bank, device routing and 7,936-row maximum chunks. Each matched the archived greedy IDs, prefill positions and hit counts with zero measured transfers and no tracked device allocations after shutdown. The arrows always run from control to candidate. Request throughput excludes startup.

| Change and run order | TTFT s | Decode tokens/s | Request s | Request throughput |
|---|---:|---:|---:|---:|
| 32K expert branches and join, control first | 6.144 → 5.608 | 99.96 → 100.82 | 7.415 → 6.868 | +7.96% |
| 32K expert branches and join, candidate first | 5.609 → 5.998 | 96.55 → 100.64 | 6.925 → 7.260 | -4.62% |
| 4K compact weighting, candidate first | 0.758 → 0.734 | 107.06 → 73.20 | 1.944 → 2.469 | -21.26% |
| 32K compact weighting, control first | 6.214 → 5.616 | 98.21 → 98.85 | 7.508 → 6.900 | +8.80% |
| 32K compact weighting, candidate first | 5.606 → 5.447 | 99.08 → 95.04 | 6.888 → 6.783 | +1.54% |
| 32K shared BF16 inputs, control first | 5.642 → 5.171 | 99.91 → 100.31 | 6.913 → 6.437 | +7.39% |
| 128K shared BF16 inputs, control first | 23.346 → 20.904 | 96.88 → 80.62 | 23.996 → 21.686 | +10.66% |

**Joint submission.** Submitting the routed branch, shared branch and join together changed only decode. In the first pair, 0.536 s of the 0.547 s request difference had already accrued at the first token. The matched late windows reached 99.91 and 101.87 tokens/s. Neither reproduced the profiled slowdown. Decode improved by 0.86% in the first pair and 4.24% in reverse order. The unchanged prefill path was slower in the reverse candidate process. Retain the decode change for confirmation against the combined build. These runs give no consistent whole-request gain.

**Compact weighting.** In the 32K profile, 47,593 per-expert weight launches consumed 153.354 ms. Across 19,190 transitions to indexed gate/up kernels, 944.845 ms of idle time preceded the next launch API call. A separate 376.386 ms gap before the first block appeared in only one of five chunks. These gaps include other work and do not predict savings. The candidate weights the entire compact pair array once at layer finish, preserving the existing BF16 multiply and ordered combine. Both orders improved 32K request time. The 4K trial cut TTFT by 24 ms but lost more during decode. The combined build subsequently reached 107.27 decode tokens/s at 4K.

**Shared BF16 inputs.** A 64-row, 64-column tile stages each activation once per thread block. Across all test sizes the four-variant operator screen passed 156 bitwise comparisons. At 7,936 rows the selected variant reduced time by 35.8%, 56.7% and 60.7% on the three [BF16 shapes](execution.md#bf16-row-tiles) in table order. A separate 27-point timing sweep from 1,024 to 7,936 rows also favored this variant throughout. A library comparison with reduced-precision accumulation disabled showed 2.20–3.33× headroom on the three large shapes, but changed 0.018–0.026% of BF16 words. The split-K 8,192 × 256 case changed 0.425%. A stale 39-case check rejected the first 12-case library run. The corrected check passed a fresh run. The library remains a numerical comparison only.

The full-model candidate changed only the three eligible shapes in complete 7,936-row chunks. The paired harness independently counted 444 targeted launches at 32K and 1,776 at 128K. The first harness wrote TTFT in the first-token count field. The corrected comparison used fresh controls. Prefill rose from 5,780.72 to 6,307.15 tokens/s at 32K and from 5,482.73 to 6,123.19 at 128K. At 128K the last 31 decode intervals fell from 97.33 to 72.39 tokens/s despite unchanged decode dispatch. Repeat in reverse order before projecting longer responses. Compare both prefill changes together against each one alone.

### Whole layer submission

A separate scratch binary at `f1a637f9` submitted the block, resident expert stages and final hyperconnection injection together for each decode layer. The split control already submitted the two expert branches and their join together. Both modes used the same FP8 KV fixtures and reproduced all 128 generated IDs without measured expert transfers. Each process ran 4K followed by 32K.

| Workload | First arm | Decode tokens/s, split → whole | Request s, split → whole |
|---|---|---:|---:|
| 4K | Split | 107.69 → 102.46 | 1.851 → 1.835 |
| 32K | Split | 97.95 → 97.43 | 5.702 → 5.915 |
| 4K | Whole | 108.20 → 108.46 | 1.725 → 1.767 |
| 32K | Whole | 92.19 → 100.71 | 5.793 → 5.807 |

Neither workload showed a decode gain in both orders. At 32K both whole-layer requests took longer. Keep the expert-only submission.

### Resident GDN graph replay

A scratch comparison on `6cfb298d` replayed the 30 resident GDN layers while leaving the other stages eager. Each arm served 3,964 + 128 after warmup. Both orders matched the reference IDs and stage coverage with zero expert transfers. Each replay run recorded 30 captures and 3,810 subsequent uses over 127 decode intervals. The request column excludes warmup. The final column adds warmup for both arms, including capture for replay. Both measures exclude startup.

| First arm | TTFT s, eager → replay | Decode tokens/s | Request s | Decode gain | Request throughput | Throughput including warmup |
|---|---:|---:|---:|---:|---:|---:|
| Eager | 0.437 → 0.445 | 108.38 → 110.36 | 1.609 → 1.595 | +1.83% | +0.83% | +0.71% |
| Replay | 0.463 → 0.463 | 108.07 → 110.26 | 1.638 → 1.615 | +2.02% | +1.48% | +1.24% |

Warmup plus request time fell from 1.690 to 1.678 s and from 1.720 to 1.699 s. All 30 entries fit without eviction.

On the packed DP4A build `90d18344`, both controls set `kernels.graphs.captures-per-view` to 1 and admitted the same extra 1,317,120 host bytes. The eager control restored the three-stage schedule after admission. The replay arm used the normal graph path. This holds the memory plan constant. Both orders matched all 128 output IDs with no expert transfers. Each replay run used the same 30 recorded layers for 3,810 replays.

| First arm | TTFT s, eager → replay | Decode tokens/s | Request s | Decode gain | Request throughput | Throughput including warmup |
|---|---:|---:|---:|---:|---:|---:|
| Eager | 0.481 → 0.457 | 130.18 → 133.02 | 1.457 → 1.411 | +2.19% | +3.22% | +2.81% |
| Replay | 0.434 → 0.433 | 129.51 → 132.46 | 1.415 → 1.392 | +2.28% | +1.64% | +0.94% |

Replay merged as an opt-in feature. The resident GDN cache is private to a device stepper. Its only key is the admitted layer index, and capacity equals the admitted layer count. Changing token position, routing different experts, or opening another stepper cannot add a new key to that cache. LRU and LFU only become a meaningful comparison if a future design records multiple variants per layer or shares the cache between steppers. The default setting of zero skips recording and its host allocation. The [combined build](execution.md#packaged-bf16-decode) verifies the graph contents with specialized BF16 kernels.


Both 4K orders on the combined prefill stack preserved all IDs, module images and expert placement. Eager-to-replay decode moved from 134.96 to 137.96 and from 134.88 to 136.17 tokens/s. Complete requests took 1.428→1.349 s and 1.378→1.439 s. Throughput including warmup moved +5.33% and −4.32%. The decode gain reproduced. Keep replay opt-in given the mixed complete-request result.

Both fresh 32K orders on the combined prefill stack used matching module images, archived output IDs, a full expert bank, FP8 KV and 7,936-row prefill. Replay captured 30 graphs and used them 3,810 times per request. Both arms moved zero expert records. Request timing starts after readiness. The warmup column adds the separate warmup request, including capture for replay.

| Fresh process order | Eager / replay decode (tokens/s) | Eager / replay request (s) | Eager / replay warmup and request (s) |
|---|---:|---:|---:|
| Eager, then replay | 113.69 / 125.16 | 4.305 / 4.214 | 4.462 / 4.296 |
| Replay, then eager | 118.41 / 127.21 | 4.251 / 4.034 | 4.328 / 4.115 |

Decode improved 10.09% and 7.43%. The improvement spans both halves of decode in both orders. Throughput including warmup improved 3.86% and 5.16%. Both fresh 64K orders reused the same executable and the 63,362 + 128 fixture. Within each pair, the arms had identical cache keys and module files, a full expert bank with FP8 KV, and zero expert transfers. Replay captured 30 graphs and used them 3,810 times per measured request. The absolute include path accounts for different cache keys from the 32K runs. Independent file checks confirmed all ten ELF payloads match the 32K images.

| Fresh process order | Eager / replay decode (tokens/s) | Eager / replay request (s) | Eager / replay warmup and request (s) |
|---|---:|---:|---:|
| Eager, then replay | 115.47 / 125.75 | 7.261 / 7.172 | 7.337 / 7.253 |
| Replay, then eager | 115.35 / 127.40 | 7.139 / 6.950 | 7.219 / 7.115 |

Decode improved 8.90% and 10.44%, and throughput including warmup improved 1.17% and 1.46%. The reverse replay arm spent 165.748 ms in warmup, versus 80.455 ms eager. Both fresh 128K orders matched all 128,000 + 64 IDs, the module images and full expert placement with FP8 KV. Replay used 1,890 measured graphs each time with zero expert transfers.

| Fresh process order | Eager / replay decode (tokens/s) | Eager / replay request (s) | Eager / replay warmup and request (s) |
|---|---:|---:|---:|
| Eager, then replay | 112.66 / 123.18 | 13.002 / 12.728 | 13.089 / 12.811 |
| Replay, then eager | 111.84 / 123.57 | 12.680 / 12.983 | 12.756 / 13.066 |

Decode improved 9.34% and 10.49%. Including warmup, full-request throughput moved +2.17% and −2.37%. Time to first token moved from 12.443 to 12.216 s and from 12.116 to 12.473 s, and decode benefited in both orders. Keep replay opt-in with the mixed complete-request result.

A cache-policy audit checked every decode boundary in the eight replay receipts from 4K through 128K. Each stepper reserved 30 graph slots and used one stable key per GDN layer. Each process recorded 30 graphs during warmup, then served 26,640 measured replays across the eight runs without rerecording. LRU and LFU would retain the same entries for this sequence. A variable-shape comparison needs actual displaced keys and subsequent reuse. The compiled CUDA module cache has its own filesystem keys, and engine expert evictions measure weight placement.

### Single row BF16 projections

Across 126 ordinary decode intervals on `f5c36b62`, three BF16 kernel families accumulated 487.827 ms of GPU time in a 1,345.639 ms window. The 36.25% share includes work that may overlap. The same launch grid covers multiple input widths, so the trace alone cannot assign the full time to one shape.

The scratch variant specializes the active row count and accumulator storage while preserving FMA order, warp reduction, split boundaries and BF16 rounding. All eight shapes and three edge cases matched output bytes. Hot timings reuse one panel. Buffered timings rotate the indicated number of input and weight panels. The vocabulary head alone exceeds the buffer target.

| Kernel | K × N | Panels | Hot µs, generic → specialized | Buffered µs, generic → specialized |
|---|---:|---:|---:|---:|
| Unsplit | 256 × 8,192 | 32 | 4.292 → 2.226 | 4.363 → 3.648 |
| Unsplit | 2,048 × 8,192 | 4 | 10.474 → 8.194 | 22.016 → 22.069 |
| Unsplit | 2,048 × 248,320 | 1 | 600.258 → 599.636 | 617.580 → 599.572 |
| Unsplit | 2,048 × 4,096 | 8 | 8.192 → 6.068 | 12.000 → 11.259 |
| Split 4 | 4,096 × 2,048 | 8 | 7.938 → 6.056 | 11.776 → 11.515 |
| Split 4 | 2,048 × 512 | 64 | 4.096 → 3.970 | 2.786 → 2.422 |
| Split 8 | 8,192 × 256 | 32 | 4.204 → 4.038 | 4.168 → 3.816 |
| Split 8 | 8,192 × 4 | 128 | 4.012 → 2.210 | 1.968 → 1.248 |

The 256 × 8,192 shape improved in both conditions. At 2,048 × 8,192 the hot gain disappeared when rotating panels. A slow baseline sample affected the vocabulary head estimate.

The model screens specialized only the ordinary resident decode path. The 2,048 × 8,192 projection kept its generic binding. Both arms used the same packed expert kernels, 7,936-row prefill capacity, full bank and FP8 KV. They matched all 128 greedy IDs with zero expert transfers. The first 4K generic launch stopped before GPU work because its source tree identifier was missing. After that was fixed, a missing cache check in the verifier required an independent audit of the original measurement. The audit confirmed the same inputs and binaries, cache state, placement and clean teardown.

| Input and first arm | TTFT s, generic → one row | Decode tokens/s | Request s | Decode gain | Request throughput |
|---|---:|---:|---:|---:|---:|
| 4K, generic first | 0.439 → 0.522 | 129.69 → 133.54 | 1.419 → 1.473 | +2.97% | -3.66% |
| 4K, one row first | 0.440 → 0.435 | 129.81 → 135.23 | 1.418 → 1.375 | +4.18% | +3.16% |
| 32K, generic first | 3.266 → 3.363 | 115.92 → 120.80 | 4.362 → 4.414 | +4.21% | -1.19% |
| 32K, one row first | 3.328 → 3.331 | 115.17 → 120.38 | 4.431 → 4.386 | +4.53% | +1.03% |

The first three pairs used a scratch selector on `01ffc174`. The final 32K pair used the `58fd52b3` release dispatch with a test switch that changed only resolution of the three optional kernel symbols. Both 32K comparisons favored specialization in every decode window (32, 32, 32 and 31 intervals). Longer TTFT erased the decode savings in both generic-first runs. Keep the specialization for its repeated decode gain and treat complete request time as mixed.

### Single row expert projections

For one-row indirect expert projections, signed DP4A computes four integer products at once from the E2M1 codes. This keeps the NVFP4 artifact, per-block FP32 scaling and fused multiply-add, warp reduction order and BF16 output rounding. The archived layer check matched projection bytes, failure status and tail guards. With 48 rotating addresses and balanced graph replay orders, median gate/up fell from 33.771 to 7.906 µs and down from 15.481 to 4.678 µs. Across 40 layers the projected saving is 1.467 ms per token.

A scratch model on `6cfb298d` selected the new implementation only for one-row calls. Each arm used 3,964 + 128, full residency and FP8 KV. All 128 greedy IDs and the per-token projection launch counts matched. No experts moved during measurement.

| First arm | TTFT s, scalar → DP4A | Decode tokens/s | Request s | Decode gain | Request throughput |
|---|---:|---:|---:|---:|---:|
| Scalar | 0.452 → 0.444 | 107.72 → 129.60 | 1.631 → 1.424 | +20.31% | +14.49% |
| DP4A | 0.449 → 0.435 | 107.42 → 127.54 | 1.631 → 1.431 | +18.73% | +13.97% |

The measured savings of about 1.47–1.57 ms per decode interval are close to the layer projection. The [combined package](execution.md#resident-prefill-results) reached 129.54 tokens/s at 4K and 114.72 at 32K. Isolate the longer-context effect with a matched control. Greedy agreement here covers one prompt.

The long-context control uses the same 459e9c47 pipeline runner and a native source tree that differs in two template arguments. These switch the static one-row gate/up and down kernels back to scalar math. The installed manifests differ only at that header. Offline SM120 compilation compared all 55 Qwen4 function bodies and found changes in only those two kernels. The ordinary DP4A build matched every function body from a prior 64K serving cache. This isolated the two projection bodies for the archived 64K and 128K comparisons.

An exact 64K serving pair changed only the two loaded indirect projection bodies. Both arms retained the full expert bank, FP8 KV, 7,936-row prefill, 689,987 wide n-gram reads and all 128 archived IDs. Scalar to DP4A decode moved from 99.69 to 105.48 tokens/s, TTFT from 6.496 to 7.006 s and full request time from 7.770 to 8.210 s. Fresh-process startup also varied, from 40.776 to 55.163 s. The reverse order again matched every output and improved decode from 100.85 to 120.23 tokens/s. In that order TTFT was 6.331 and 6.360 s, and full request time was 7.591 and 7.417 s. Both orders support the decode improvement. Keep the integrated DP4A projections for the shorter-context improvement. Both 128K orders matched all tokens and placement with 1,500,961 wide reads and zero expert transfers. Decode from scalar to DP4A moved 91.45→90.32 and 101.20→95.02 tokens/s. Whole request time moved 14.186→14.095 and 13.856→14.434 s. The two projection headers were unchanged between `459e9c47` and `eccc63de`. The archived comparisons predate the newer n-gram changes and experimental QSA tiler. The follow-up held allocated context capacity fixed and compared matched decode intervals at the same sequence positions. On the reviewed read-lookahead head, both projection versions passed live audits at 63,362 and 128,000 prompt tokens with the same 131,072-position allocation. At each position the two arms matched the archived continuation, the expected loaded module for each version, and exact placement and device allocation. Neither arm moved experts. These audits establish correctness on both fixtures. The matched 64K timing runs also used the same 131,072-position capacity and processed the same 127 decode intervals.

| 64K process order | Decode tokens/s, scalar → DP4A | Request s, scalar → DP4A | Median admission to retirement, scalar → DP4A (ms) |
| --- | ---: | ---: | ---: |
| DP4A first | 103.07 → 109.09 | 6.970 → 6.898 | 9.531 → 8.415 |
| Scalar first | 102.95 → 118.45 | 6.942 → 6.797 | 9.548 → 8.245 |

DP4A improved 64K decode by 5.84% and 15.06%. Complete requests took 1.04% and 2.09% less time. The first DP4A run slowed to 74.95 tokens/s in the last 16 intervals, compared with 101.35 in its scalar control. The reverse DP4A run reached 114.14 in that window, compared with 102.19 in its control. The late slowdown did not repeat.

The matched 128K runs decoded positions 128,000–128,062 with the same 131,072-position capacity. All four runs matched the archived outputs and actual device allocation with zero expert movement.

| 128K process order | Decode tokens/s, scalar → DP4A | Request s, scalar → DP4A | Median admission to retirement, scalar → DP4A (ms) |
| --- | ---: | ---: | ---: |
| DP4A first | 101.98 → 119.14 | 12.206 → 12.123 | 9.601 → 8.281 |
| Scalar first | 102.80 → 117.01 | 12.191 → 12.141 | 9.536 → 8.455 |

Decode improved 16.82% and 13.82%. Complete requests took 0.68% and 0.41% less time. The first and last 16 decode intervals improved in both orders. The earlier 128K regression did not reproduce on the current stack under matched capacity. Retain uniform DP4A dispatch for the tested build.

Replaying the archived intervals by actual decode position shows where the earlier result varied. At 64K, DP4A improved seven of eight order-by-quarter throughput comparisons. At 128K it slowed the first 16 and final 15 intervals in both orders. Scalar to DP4A throughput changed from 94.85 to 89.55 and 96.47 to 92.04 tokens/s in the first window, and from 98.75 to 89.05 and 103.28 to 96.62 in the final window. Median admission-to-retirement time increased in all four of those comparisons. The middle two quarters favored DP4A in one order. The archive used different allocations at 64K and 128K. The fixed-capacity comparison above removed that ambiguity and favored uniform DP4A.

### Combined prefill results

Runtime `48709311` combined compact weighting, shared BF16 inputs and the [singleton arithmetic fix](quantization.md#split-prefill-check). The two commits through `9c89682c` added tests only. This batch merged into the integration branch at `05582b2f`. All four runs used automatic memory sizing, up to 7,936 rows, 10,240 published experts, FP8 KV, mapped n-grams and a 12 GiB host cap. Greedy IDs and prompt partitions matched the [archived automatic runs](execution.md#adaptive-prefill-results). Measured expert transfers and tracked device bytes at shutdown were zero.

| Input + output | Archived request s | Combined request s | TTFT s | Prefill tokens/s | Decode tokens/s | Last 16 tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| 3,964 + 128 | 1.885 | 1.978 | 0.794 | 4,993.38 | 107.27 | 106.91 |
| 32,612 + 128 | 6.904 | 6.506 | 5.190 | 6,283.33 | 96.53 | 89.66 |
| 63,362 + 128 | 11.188 | 10.729 | 9.315 | 6,802.49 | 89.80 | 69.04 |
| 128,000 + 64 | 22.506 | 20.101 | 19.450 | 6,580.97 | 96.81 | 95.74 |

These are separate launches, so the differences describe the runs without isolating the changes. The 4K request was 93 ms slower. The earlier 128K decode slowdown did not recur. At 64K, the first and second groups of 63 intervals averaged 96.37 and 84.39 tokens/s. The last 16 averaged 69.04 versus 98.65 in the archive. The [isolated grouped run](execution.md#grouped-prefill-results) below changed both process order and runtime.

A separate CUDA trace counted 111 shared-input projections in the canceled first chunk, 444 on a fresh 32K request and zero during warmup or decode. At 20 GiB, the partial bank held 7,704 slots. Both fresh generations matched archived IDs with 10,704 cold and 4,819 repeat transfers. This test exercised fallback and cleanup.

**256K retrieval.** Automatic sizing with FP8 KV and resident device routing processed 262,112 prompt tokens in 34 chunks at 6,487.00 prefill tokens/s. Both answers and the declared stop matched. TTFT was 40.406 s and completion took 40.468 s at 96.54 decode tokens/s over only six intervals. Startup took 34.734 s separately. The full process took 79.400 s and kept at least 4,339 MiB free. The first harness inherited host routing and returned the same answer in 41.333 s but failed the residency check with 7,286 cold transfers. The corrected run had zero measured transfers. One retrieval case does not establish broad quality or deployment readiness.

### Grouped expert operators

A scratch CUDA graph replay used recorded span sizes from a 7,936-row layer with synthetic packed inputs, weights and routing pairs. The 63,488 pairs touched 233 experts. Grouping the indexed gate/up tensor-core work for 207 experts cut its median time from 3.834 to 3.086 ms. The broader operator included scalar tails, activation packing, down projection and compact weighting. It took 7.467 → 4.932 ms with 932 → 6 launches. Packed scratch and weighted outputs matched bitwise on both the wide and 138-pair cases. Router work, shared experts, ordered combine and serving overhead were outside the measurement. The first gate/up harness stopped on a missing manifest before measurement.

A three-arm repeat separated compact weighting from grouping. Median operator times were 7.483 ms for 932 launches, 7.094 ms for 700 with compact weighting and 4.921 ms for six grouped launches. That is 1.441× faster than the compact operator with matching scratch and output bits.

The first full-model control stopped before startup because the package lacked a required NVRTC library. With the complete runtime, one scratch binary based on `11a37798` compared compact weighting against grouped prefill. Both used FP8 KV, 7,936-row capacity, the full immutable bank and unchanged device decode. They matched all 128 generated IDs and all five prompt chunks improved. Neither arm transferred expert records during measurement or retained tracked allocations at shutdown.

| Compact → grouped | TTFT s | Decode tokens/s | Request s | Request throughput |
|---|---:|---:|---:|---:|
| 32,612 + 128 | 5.588 → 4.701 | 98.59 → 92.61 | 6.876 → 6.073 | +13.23% |
| 128,000 + 64 | 23.384 → 18.316 | 92.87 → 95.93 | 24.063 → 18.973 | +26.83% |

At 32K, prefill rose from 5,836.40 to 6,936.79 tokens/s. The same 47,593 logical spans covered 10,435,840 pairs. Direct resident reads removed per-span cache claims and counted expert submissions fell from 142,979 to 1,400 across 200 layer joins. This comparison includes host scheduling, resident access and launch changes together. The last 16 decode intervals reached 98.74 and 96.61 tokens/s.

At 128K, prefill rose from 5,473.74 to 6,988.30 tokens/s. Counted expert submissions fell from 490,373 to 4,760 across 680 layer joins while preserving all 40,960,000 pairs, prompt positions and 64 output IDs. Neither arm transferred experts during measurement. The last 16 decode intervals reached 93.34 and 96.45 tokens/s.

### Paired expert tiles

An SM120 scratch operator reused a single weight fragment across two 16-row tiles of the same expert, keeping independent accumulators and the existing reduction order. The recorded 7,936-row shape had 63,488 pairs across 233 experts. It allowed 1,977 paired blocks and 109 unpaired tiles out of 4,063 tensor-core tiles. Packed inputs and weights were generated. The 313-pair short control and wide shape matched scratch and output bytes after each stage. Tail sentinels and a one-bit negative control passed.

| Median CUDA graph replay | 16 rows ms | Paired rows ms |
|---|---:|---:|
| Gate/up | 3.778 | 2.171 |
| Down | 1.259 | 1.065 |
| Gate/up, packing and raw down output | 5.112 | 3.278 |

The combined operator ran 1.56× faster. It ends before route weighting and ordered combine. A separate model screen used one binary based on `34c82ee2` with the same planner and graph, switching the grouped gate/up and down kernels. The controls predate parallel host reads. All arms reproduced the archived greedy IDs, with verified launch geometry, no expert traffic and clean teardown.

| Input + output | First arm | TTFT s, M16 → M32 | Decode tokens/s | Request s | Request throughput |
|---|---|---:|---:|---:|---:|
| 32,612 + 128 | M16 | 4.328 → 3.997 | 99.87 → 95.74 | 5.599 → 5.324 | +5.18% |
| 32,612 + 128 | M32 | 4.623 → 3.931 | 84.07 → 99.50 | 6.133 → 5.208 | +17.77% |
| 128,000 + 64 | M32 | 16.941 → 17.007 | 94.22 → 97.31 | 17.610 → 17.655 | -0.26% |

At 32K both orders favored paired tiles for TTFT and completion. The slower control decode of 84.07 tokens/s contributed to the larger margin. At 128K the single pair was within 45 ms. Use the paired tiles for the repeated 32K gain and recheck 128K before attributing a long-context gain to them.

### Pack and scalar cutoff operator controls

Two CUDA event screens used the layer-26 distribution from a 7,936-row trace, with 63,488 pairs across 233 expert spans and synthetic records. The gather-pack screen used synthetic token assignments with eight distinct experts per token and held the per-span down work, compact weighting and ordered combine fixed. Separate gather and pack took 9.224 ms, direct fused gather-pack took 7.766 ms, and a shared pack with indexed gate/up took 7.270 ms. All three matched on both fixtures. Fusion reduced time by 15.81% against separate gather and pack. Shared packing saved a further 6.38% in this operator comparison.

The current resident path publishes one gate/up pack per token before host route planning and the grouped kernel indexes both packed planes by token. At the observed layer-26 width that is 7,936 packs and 9,142,272 packed bytes, compared with 63,488 packs for per-expert fusion. The current path already avoids the BF16 gather buffer. Keep shared packing. A separate suffix test merges compact weighting into ordered combine. A CPU replay covered 63,488 ordered pairs across 32 sampled columns and matched all 253,952 BF16 output words. Skipping the BF16 weighting round changed 65,511 words. Reversing addition order changed 74,011. This suffix could remove 496 MiB of logical intermediate reads and writes in the width-7,936 case. Its native comparator took the same grouped down result in both arms and matched every output word on the wide fixture and two edge shapes, including empty, duplicate and partial groups. Eight balanced samples per arm measured a median of 520.208 µs for separate weighting and combine and 195.568 µs for the fused suffix, a 62.4% reduction. This operator fixture uses synthetic inputs with the archived layer-26 shape. A 64K serving comparison on the integrated product baseline selected the fused suffix 280 times across the seven full 7,936-row chunks and kept the existing suffix for the final chunk. Both arms matched the archived output IDs, FP8 placement and expert residency. Prefill moved from 6.155 to 6.009 s and total request time from 7.225 to 7.114 s. Decode moved from 118.74 to 115.00 tokens/s. The reverse-order comparison also matched all output IDs and 280 candidate launches. Prefill moved from 6.207 to 6.043 s and request time from 7.341 to 7.150 s. Decode moved from 112.00 to 114.75 tokens/s. The prefill and complete-request improvement reproduced in both process orders on this 64K fixture. Carry the fused suffix into the integrated comparison.

The grouped bank screen held the paired MMA kernels, shared inputs, down pack and compact weighting fixed. It checked each cutoff against the corresponding per-span path. Short and wide outputs were exact across all four cutoffs.

| Minimum rows for MMA | MMA tiles | Scalar spans | Median ms |
|---:|---:|---:|---:|
| 4 | 4,074 | 15 | 3.317 |
| 8 | 4,063 | 26 | 3.617 |
| 12 | 4,049 | 40 | 4.160 |
| 16 | 4,044 | 45 | 4.479 |

Cutoff 4 reduced the layer operator time by 8.30%. The production descriptor writer and native validator both enforce cutoff 8. The scratch screen supplied host-validated descriptors. The first runtime candidate changed the resident descriptor writer and native validator together. Its 32K request matched all 128 output IDs with the same 7,936-row workspace, FP8 KV, 10,240 expert slots and zero measured expert transfers. Prefill improved from an earlier cutoff-8 control's 9,495.27 to 10,012.39 tokens/s. Decode fell from 118.22 to 74.39 tokens/s, and request time rose from 4.509 to 4.964 s. The final 16 decode intervals reached 60.52 tokens/s. The cutoff-4 repeat reached 10,010.50 prefill and 117.15 decode tokens/s, finishing in 4.342 s. The paired cutoff-8 control reached 9,967.23 and 117.24, finishing in 4.355 s. Both matched the archived IDs and all placement checks. The adjacent request-rate gain was 0.31%, far smaller than the operator result. Keep cutoff 8.

### Grouped prefill results

The production path at `14501be1` used the full 10,240-expert bank, automatic device sizing, 7,936-row prefill and FP8 KV. The subsequent `c509476b` batch also submits both resident decode branches and their join together and rejects invalid router rows. Both router device tests passed. The batch merged into the integration branch at `34c82ee2`. The timings below exclude startup. Every listed arm matched archived greedy IDs with zero measured expert cache claims, transfers or tracked bytes at shutdown.

| Revision | Input + output | Request s | TTFT s | Prefill tokens/s | Decode tokens/s | Last 16 tokens/s |
|---|---|---:|---:|---:|---:|---:|
| 14501be1 | 3,964 + 128 | 1.754 | 0.545 | 7,271.12 | 105.05 | 100.35 |
| 14501be1 | 32,612 + 128 | 5.472 | 4.148 | 7,861.50 | 95.98 | 80.09 |
| 14501be1 | 63,362 + 128 | 9.537 | 8.236 | 7,693.72 | 97.61 | 99.03 |
| 14501be1 | 128,000 + 64 | 18.492 | 17.822 | 7,182.21 | 94.00 | 95.07 |
| c509476b | 3,964 + 128 | 1.824 | 0.590 | 6,716.61 | 102.90 | 101.59 |
| c509476b | 32,612 + 128 | 5.567 | 4.300 | 7,584.63 | 100.24 | 103.79 |

The 4K and 32K cases shared a process with separate starts. The 64K and 128K cases each ran alone. The earlier 64K slowdown did not recur. Use the matched compact and grouped pairs above to estimate gains because the production revisions and process histories differ.

The cancellation check retired a single 7,936-row chunk without output, then served a fresh 32K request. A trace counted 240 grouped launches in the canceled chunk, 1,200 in the five fresh chunks and none during ordinary decode. At 20 GiB the 7,704-slot fallback matched both requests using the original indexed route, with 10,704 and 4,819 transfers.

**N-gram readiness.** From the first prompt embedding to the first decode embedding, the traced 32K request took 4,462.272 ms including 1,451.089 ms idle. Three chunks accounted for almost all of the 551.737 ms exposed before n-gram copies. Of that time, 551.659 ms elapsed before the first copy API calls. The copies themselves took 2.607 ms total.

### Parallel read issuance

A separate instrumented run on `c509476b` timed eight host read groups per chunk. Their issue intervals never overlapped. For the four full 7,936-row chunks, summed issue time was 184.504, 246.657, 189.090 and 275.421 ms. The last group to finish waited at most 5.616 ms from the end of issuance to the join on those chunks. The final 868 rows took 34.194 ms of issuance. These host intervals can overlap GPU work, so they cannot be added to the earlier CUDA trace. The instrumented and uninstrumented requests took 5.427 and 5.807 s respectively. Neither changed scheduling.

The scratch comparison moved issuance onto independently scheduled host stages. The same binary served 32,612 + 128 with FP8 KV, 7,936-row capacity and all 10,240 experts published. Each arm first canceled after one full prefill chunk with no emitted tokens. The fresh requests matched all archived IDs with zero measured expert transfers and clean teardown. Both modes reserved the same 1,109,629,704 host bytes. The timing probes were off.

| Run order | TTFT s, serial → parallel | Decode tokens/s | Request s | Request throughput |
|---|---:|---:|---:|---:|
| Serial first | 4.425 → 3.648 | 98.82 → 97.33 | 5.711 → 4.953 | +15.29% |
| Parallel first | 4.228 → 3.588 | 99.62 → 99.95 | 5.502 → 4.859 | +13.25% |

All five prefill chunks were faster in the first pair. The reverse order confirmed the request improvement. A separate trace showed peak concurrency of 6, 3, 5 and 7 groups across the four full chunks.

On `f5c36b62` the same cancellation and fresh-request trace showed 91.098 ms of exposed wait, down from 551.737 ms. Of the remaining wait, 91.027 ms preceded the upload calls. The copies took 2.517 ms total. Eliminating all remaining wait would save about 1.8% of the separately timed 5.076 s request if the trace were representative. Defer further buffering on this workload.

### Exact n-gram read locality

Replaying the frozen prompt and continuation IDs with the production split and hash counts duplicate requests for the same immutable record. A part-local gather can reuse a record while preserving consumer order and continuing to issue eight parts independently. The quantum and request columns are upper bounds for reuse across increasingly long lifetimes.

| Context fixture | Reads avoided in each part | Reads avoided in each quantum | Reads avoided across request |
|---|---:|---:|---:|
| 4K | 9.48% | 17.86% | 18.60% |
| 32K | 25.07% | 37.21% | 45.68% |
| 64K | 31.88% | 45.23% | 54.54% |
| 128K | 25.94% | 38.06% | 53.71% |

Within each part, coalescing the remaining reads into spans on the same 4 KiB page eliminated only another 0.05–0.12% of read submissions. Span payload increased by 0.6–1.2%. Reading whole pages would increase payload by about 32 times. A separate guarded 32K witness checked actual submissions and exact output. Prefill read calls fell from 521,792 to 390,458, down 25.17% or 16.03 MiB of submitted row bytes. Decode emitted 2,032 read calls in each arm. Each part matched the frozen replay with zero immediate refusal. These are application-level read operations. The witness timing is separate from the performance comparison.

The first live pairs used the same scratch executable in both modes, full expert residency, automatic prefill, FP8 KV, exact continued IDs and zero measured expert transfers. The first 64K pair slowed with deduplication. Its reverse fresh-process pair improved. The first balanced same-runtime grant provides an additional control with order spread across six consecutive requests.

| Context and order | Prefill s, off to on | Decode tokens/s, off to on | Request s, off to on |
|---|---:|---:|---:|
| 32K, off first | 3.319 → 3.191 | 117.76 → 120.65 | 4.397 → 4.243 |
| 32K, on first | 3.359 → 3.198 | 106.25 → 120.73 | 4.554 → 4.250 |
| 64K, on first | 6.342 → 6.521 | 119.46 → 115.77 | 7.405 → 7.618 |
| 64K, off first | 6.381 → 6.196 | 120.25 → 117.21 | 7.437 → 7.279 |

At 32K prefill throughput increased 4.02% and 5.05% across the two orders. The larger complete-request gain in the reverse pair includes a slower control decode. Singleton decode reads stayed fixed in the independent count witness.

A separate 64K grant used one warmup and six requests on the same runtime, alternating with order off, on, on, off, off, on. Exact IDs and reset checks passed on all six. Median request time was 7.554 s off and 7.284 s on. Median TTFT was 6.475 s off and 6.229 s on. The grant took 83.908 s including startup and shutdown. The complementary grant reached medians of 7.579 s off and 7.253 s on, with TTFT of 6.499 s off and 6.186 s on. It completed in 83.312 s. Across the two grants, comparing on and off at each equivalent request ordinal, all six request times improved. Request throughput gains ranged from 1.12% to 5.04%. The median-rate gains within the two grants were 3.71% and 4.49%. These results qualify the same-runtime wide resident path for production review. Keep the exact tested performance comparison when changing allocation strategy.

The bounded serving implementation uses two arrays, in-place sorting and first-occurrence issue order. It applies to resident FP8 chunks with more than 4,096 actual rows. Two complementary warm 64K grants used the same ordering controls and completed in 85.060 and 85.211 s including startup and shutdown. All twelve requests passed exact continuation, reset and zero expert transfer checks. The scratch comparison used a switch to select either arm.

| 64K order | Median TTFT s, off to on | Median request s, off to on | Request throughput gain |
|---|---:|---:|---:|
| Off first | 6.410 → 6.260 | 7.478 → 7.355 | 1.68% |
| On first | 6.413 → 6.261 | 7.483 → 7.355 | 1.74% |

At equivalent request ordinals the bounded implementation improved request throughput by 0.84–3.53% in all six comparisons. A separate 32K issue witness counted 391,754 prefill reads, down 24.92% from 521,792. The 868-row tail kept its 13,888 direct reads and decode kept 2,032 reads. The final automatic release build matched all 128 continuation IDs with chunks of 7,936, 7,936, 7,936, 7,936 and 868 rows. It used FP8 KV, retained all 10,240 expert slots with zero measured movement, admitted 1,108,613,896 bytes of host workspace and other host placement, and left at least 6,863 MiB device memory free. The guard accepted the 44.304 s full run. This single release check measured 3.187 s TTFT and 119.86 decode tokens/s.

The same automatic release build also matched all 64 continuation IDs on the 128,000-token prompt, with sixteen 7,936-row chunks and a 1,024-row tail. It kept FP8 KV, all 10,240 experts resident and the same host claim. No experts moved during the request. The shared 30 GiB GPU correctness grant and 16 GiB host grant completed in 62.401 s with at least 5,811 MiB device memory free. Decode in that shared run was 74.14 tokens/s, with 58.73 and 91.56 across the first and last 16 intervals. Treat these timings as descriptive. The preceding 8 GiB host grant refused the configured 12 GiB host limit before measurement.

A CPU-only screen replayed the eligible wide parts with a bounded open-addressed planner. It matched the exact sorted planner and an independent first-occurrence reference for every part. At 32K, 64K and 128K, median serial planning time was 26.19 → 5.52 ms, 43.74 → 11.77 ms and 92.12 → 18.88 ms. This equal-read comparison excludes I/O, assembly, uploads and inference. The table used at most 128 KiB per tested part, encountered at most 22 probes for any row, and fell back to sorting after 32 probes in a forced-collision control. These serial timings bound the opportunity separately from stage concurrency.

Replaying contiguous groups of two parts removed another 5.48–6.24% of eligible read calls over part-local reuse. Groups of four removed 11.01–13.14%, and groups of eight removed 16.39–19.67%. In the eight-part model, each part after the first used records first seen in an earlier part. At 128K, one part would wait on up to 74.36% of its unique records from earlier parts if reads remained with their first owner. This count-only model excludes the cost of coordinated issuing and completion.

A two-part CPU prototype used the real RustEE completion path and the engine's gather with synthetic address-encoded records. It assigned shared reads to minimize the larger issuer load and reproduced ordered row bytes and multiplicity for all 224 wide parts in the three archived requests. At 32K, 64K and 128K it reduced read counts from 377,866 to 356,079, from 689,987 to 646,952, and from 1,500,961 to 1,418,659. The highest issuer counts fell from 14,408 to 13,720 at 32K and 64K and from 14,775 to 14,113 at 128K. The sum of the per-chunk maxima fell by 6.95–8.10%. These counts describe equal-cost reads. They exclude model payload I/O, scheduling cost and elapsed time. A separate serial CPU comparison timed the actual plans and pair issue-list construction on the same logical addresses. Across eight alternating samples, median paired-minus-independent planning cost was 2.181 ms at 32K, 4.658 ms at 64K and 8.557 ms at 128K. Every paired planning sample was slower. Serving can overlap the plans and read completions. All 38 focused tests passed, including cancellation using the generation handle, refused or dropped callbacks and two unissued parts. A live comparison must account for pair planning, pinned memory and completion before claiming a request gain.

The first same-binary 64K serving comparison preserved all 128 output IDs and used FP8 KV with all 10,240 slots. The baseline issued 689,987 wide-part reads. The paired arm issued 652,506, including 57,886 reads in the ordinary final part group, and published all 28 pair plans. TTFT went from 6.288 to 8.865 s and complete request time from 7.577 to 12.989 s. Decode also slowed from 98.52 to 30.80 tokens/s, although both arms use the part-local path for single-row decode. Runtime startup went from 40.11 to 50.68 s. The two arms ran in separate GPU-exclusive grants on a shared host. In the reverse order the same exact read counts and continuations repeated. Part-local to paired TTFT went from 6.415 to 7.056 s, request time from 7.552 to 8.425 s, and decode from 111.70 to 92.77 tokens/s. The common singleton path and startup again varied between processes. Pair coordination reduced reads, and neither order showed a request gain. Retain the tested part-local implementation.

A separate byte-accounting replay kept the same part-local reads and costed filling the existing pinned part loan directly. The current FP8 path allocates a short host vector for each distinct read, assembles a part and copies that part into its pinned loan. A direct read to every first-occurrence slot could leave only the later duplicate-slot copies. Across the eligible 64K parts it would remove 689,987 individual row vectors, 64 joined-part vectors and 218,083,712 bytes of explicit destination writes. The pinned output bytes and number of file reads are unchanged. Reusing the loan requires every read-range owner to hold it through the covering completion, and a failed ring must quarantine the loan if ownership never returns. A CPU prototype passed 20 focused controls covering ordered assembly, cancellation, short reads and retained ownership when a ring drops its return path. It keeps the 16 MiB pinned gather charge and projects ordinary metadata within the existing allowance. The first matched 64K device pair validated all 64 part receipts, 689,987 file reads, 1,013,792 output records and all 128 IDs. Both arms retained the full expert bank, FP8 KV and identical admission. All eight gather windows shortened. Their summed first-start-to-last-publication time fell from 640.755 to 533.759 ms. TTFT moved from 6.311 to 6.193 s and total request time from 7.379 to 7.298 s. Decode was 118.83 and 114.90 tokens/s. The reverse order matched every count and output again. Its gather windows summed to 634.645 and 535.486 ms, TTFT was 6.323 and 6.200 s, and total request time was 7.406 and 7.330 s. Decode was 117.30 and 112.43 tokens/s. Both orders improved prefill and complete requests. Decode uses the existing short path.

The pinned Linux I/O transport ordinarily enters the ring once for each accepted 128-byte read. Grouping independent submissions into 16-read batches within each part projects 43,142 enters from 689,987 on the archived 64K addresses. A width of 32 projects 21,588. Both estimates keep the same file offsets and read bytes. A separate trace replay tested whether sorting by the artifact's physical offsets would help combine nearby records. At 64K, all orderings kept 689,987 reads over 689,239 distinct 4 KiB pages counted within parts. Ordering by file offset within each 32-read window produced one same-page adjacency. Ordering each whole part by file offset produced 748 same-page adjacencies and 35 exact contiguous 128-byte pairs. Every order preserved the first-output map. A follow-up replay tested all three archived lengths with part-local direct reads, including the 4,096-row filtered snapshot. At 32K, 64K and 128K, joining exactly contiguous filtered records could avoid 16, 29 and 83 submissions out of 334,975, 602,631 and 1,339,986. Joining every eligible range within one page could avoid 366, 583 and 1,422 submissions, each under 0.11%, and would read another 470,656, 743,040 and 1,855,232 gap bytes. Keep independent reads and batch their submissions without widening reads. These are address-based bounds without storage latency measurements. In a native CPU experiment using the real RustEE transport, 65 shuffled reads matched every byte and used five enters at width 16, including the last partial batch. Sixteen submission and lifecycle checks also covered partial consumption, a contended tail, interrupted enters, cancellation, short EOF and independent lanes. The probe is independent of the pinned gather path and drives native completion stages explicitly on the CPU. An attached two-worker CPU control took 65 records from each of the 64 frozen parts and remapped them to a small hot file. Batch width 16 matched all 4,160 payloads and reduced enters from 4,160 to 320 without queue pressure. Across paired waves, instrumented time fell from 5.973 to 4.876 ms and from 5.755 to 4.758 ms. With a forced 16-entry submission queue, 1,826 reads moved to a different ring and enters rose to 3,822. The first full quantum from that 64K request contains 105,941 physical reads across eight parts and 92,617 distinct absolute offsets. The two-physical-core ordinary arm reached its guard before a full receipt. A ten-physical-core control used the default 256-entry submission queue, 512-entry completion queue and 64-entry reserve. Both arms matched every payload and original owner and retired all reads. Width 16 reduced actual enters from 105,941 to 99,169 (6.39%). Busy promoted 98,711 reads into eager retries versus 73,878 in the ordinary arm, and acceptance on another ring rose from 66,086 to 88,299 reads. Forced Busy and cancellation controls also passed. The batch arm finished within five enters of the bound imposed by eager retries. A separate completion-driven control limited each part to 32 in-flight reads. With the original 105,941 absolute offsets and deterministic replacement payloads, both arms reconstructed 126,976 ordered records in the original loans. Busy attempts went from 2,079,534 to zero, and retry migrations from 67,712 to zero. Both arms still made 105,941 submission calls. A stock transport pass and a diagnostic pass matched, and 16 deterministic controls covered callbacks, cancellation, failed and short reads, and final loan retirement. An attached diagnostic compared immediate refill with 16-credit bursts, each within the same limit of 32 in-flight reads per part. Burst refill with per-ring batching reduced 105,941 submission calls to 6,628 and settled all 105,941 reads. The count includes five successful calls that consumed zero entries. It also covers eight forced retry migrations and a cancellation that drained 312 accepted reads without publishing a part. Burst refill alone kept one call per read and took less elapsed time than the batched arm in this single CPU wave. The CPU elapsed values include scheduler and file-cache effects.

The immediate-refill candidate and the direct-read control also passed separate 64K serving audits. Both matched all 128 output IDs, 64 part digests over 129,765,376 post-assembly bytes, and all 689,987 file reads, then released all tracked device memory. The first hash-free pair ran with the direct-read control first. At the same 7,936-row width and 689,987 file reads, request time moved from 7.860 to 7.170 s, a 9.63% throughput gain. TTFT moved from 6.735 to 6.080 s. The sum of the eight gather publication windows fell from 1,107.2 to 415.7 ms, and process CPU time during the request fell from 51.73 to 39.52 s. Decode moved from 112.91 to 116.53 tokens/s. When refill ran first, request time was 7.427 s with refill and 7.220 s without it. TTFT was 6.334 s and 6.124 s respectively. Gather publication sums went from 473.7 ms without refill to 550.5 ms with it, and process CPU went from 40.96 to 44.93 s. Both orders preserved every checked ID and read count. The first gain did not reproduce. Keep the current serving path while evaluating a balanced same-runtime comparison. One audited 64K grant then ran off, immediate and burst with a shared owner. Each request matched all 128 output IDs, 64 FP8 payload digests, 689,987 part-local reads and allocation retirement. The timing runs omitted payload hashes.

Six 64K timing grants then ran each ordering of the three request modes once. Each grant shared one runtime across its three measured requests. All 18 requests produced the same 128 IDs, kept the same placement and issued 689,987 reads each. Against off, burst finished faster in five of six grants, with a paired median saving of 157.991 ms. Immediate also won five of six, with a paired median saving of 54.095 ms. Burst saved 148.703, 170.385 and 151.214 ms in the three ordinal-matched mean comparisons. The median complete request took 7.243 s with refill off, 7.080 s with burst and 7.144 s with immediate. Median summed gather publication windows were 481.5, 349.3 and 420.6 ms in that same order. Median process CPU time during the request was 39.77, 37.46 and 39.98 s. The combined burst and fused build kept all 128 output IDs, FP8 KV and resident placement in both 64K orders. With the baseline first, TTFT changed from 6.404 to 5.962 s and the request from 7.537 to 7.030 s. In reverse, TTFT changed from 6.133 to 6.124 s and the request from 7.240 to 7.219 s. Decode was 112.11→118.87 and 114.74→115.97 tokens/s. The first order favored the combined build by 507 ms. The reverse order was within 22 ms. The same combined product build matched the archived outputs across 4K, 32K, 64K and 128K with FP8 KV, a full expert bank and clean shutdown. The exact combined runner also matched the 64K outputs with the older native bundle, exercising the route that does not require the fused symbol.

A replay of the same six burst runs measured a 7.394 ms median spread between the eight part starts, versus 37.382 ms with refill off and 16.863 ms with immediate refill. Moving all observed starts to the first start while holding each part duration fixed saved a modeled median 29.110 ms per burst request and ranged from 6.649 to 124.747 ms. The part with the most reads published last in 17 of the 48 burst spans. The median delay from the last accepted read to publication for the last part was 0.110 ms. These timestamps support prioritizing the one-span overlap over a static read-count ordering. The replay holds disk and scheduler contention fixed.

An exact record-ID replay also tested an LRU across singleton decode intervals. At 32K, 8,192 record slots hit 16 of 2,032 reads with a decode-only cache and 88 with explicit seeding from the prompt tail. The first decode row hit zero in both cases. At 128K the corresponding counts were 80 and 176 of 1,008 reads. The seeded model orders keys by token within a recent prompt suffix, independent of asynchronous read completions. The 32K result gives little support for a decode-only read cache as the first fix for the slow intervals.


### Previous prefill span reuse

A row present in the immediately preceding committed prefill span can serve as a request-local snapshot entry for the next span. The exact-address replay populated each snapshot from the prior span's reads and counted hits against distinct reads within each of the next span's eight parts. The first span always missed. A shared selector ordered keys by prior input-row frequency. The local selector kept up to 1,024 rows from each part, preferring keys that occurred twice or more in that part. The local selector can retain the same key in multiple parts. Both budgets count 8,192 slots at 128 bytes each before index storage.

| Context | Baseline distinct reads across parts | Avoided with span-wide frequency | Avoided with local duplicates |
|---|---:|---:|---:|
| 32K | 377,866 | 33,120 (8.77%) | 25,652 (6.79%) |
| 64K | 689,987 | 66,565 (9.65%) | 49,218 (7.13%) |
| 128K | 1,500,961 | 123,799 (8.25%) | 94,093 (6.27%) |

On the first two archived 64K spans, a synthetic-payload replay of the local selector avoided 9,146 of 91,041 second-span reads and produced identical ordered output bytes. The CPU mock enforced successful commit before publication, refused conflicting immutable bytes and partial publication, and missed when the owner or span changed. The serving driver commits a retired span before admitting its successor. A bounded sample then read actual 128-byte rows from the NVFP4 artifact. It checked 669 exact cache hits and issued 741 reads against 1,410 control reads for the same sampled keys. The proposed layout uses 2,309,632 bytes for both snapshots and consolidation buffers before fixed runtime bookkeeping. An isolated CPU settlement patch adds hits to the existing first-slot plan while issuing physical reads only for misses. It submitted two reads for three canonical records in the mixed case and zero in the all-hit case. Seven retained-hit controls and 20 baseline controls checked exact output order, duplicates, refusal, cancellation, and loan retirement. A subsequent scratch prototype copies threshold-two selections into separate bounded storage and publishes them at successful owner retirement. Its focused tests and full-engine metadata check passed. The linked scratch driver passed the CPU admission fixture with 2,400,120 host bytes reserved in both arms and identical 7,936-row, FP8 and 10,240-slot geometry. The archive predicts 640,769 physical reads with retention versus 689,987 for the control. Both 64K arms passed live admission with 1,111,014,016 host bytes, including the reserved retention workspace. The full audit matched 129,765,376 post-assembly FP8 bytes across all 64 parts and all 128 output IDs. Retention reduced reads from 689,987 to 640,769, matching the exact-address prediction. The first 7,936-row span missed as expected. Every part in the following seven spans saved reads, with per-span reductions of 4.61–12.03%. Both arms retired all tracked allocations. These audited counts describe file read requests. In the first hash-free pair, the sum of gather publication windows fell from 505.419 to 480.183 ms. TTFT rose from 6.065 to 6.139 s, and total request time rose from 7.151 to 7.249 s. Request CPU time rose from 41.147 to 42.612 process seconds. The control ran first. With retention first in the reverse pair, gather publication windows summed to 439.760 ms with retention versus 505.043 ms for the control. Request time was 7.129 s with retention and 7.220 s without it. TTFT was 6.004 s and 6.106 s respectively. Both orders reduced gather time and preserved the audited read counts. The complete-request results switched sign. Keep the current serving path.

A separate count replay divided the same payload budget across the last one, two, four or eight committed spans. Each span retained the most frequent rows from its own inputs. Overlapping records occupied separate snapshot slots, and each current part-local read could be saved only once.

| Payload budget | Window | 32K reads avoided | 64K reads avoided | 128K reads avoided |
|---|---:|---:|---:|---:|
| 1 MiB | One span | 8.77% | 9.65% | 8.25% |
| 1 MiB | Two spans | 7.73% | 8.46% | 7.81% |
| 4 MiB | One span | 11.97% | 13.72% | 11.87% |
| 4 MiB | Two spans | 12.38% | 14.43% | 13.05% |
| 16 MiB | One span | 16.80% | 19.02% | 16.85% |
| 16 MiB | Two spans | 16.25% | 20.03% | 18.59% |

No longer history met the screen of three additional percentage points at both 64K and 128K. These budgets count retained payloads and omit indices, concurrent staging, CPU time and storage traffic.

A separate committed-span replay kept one owner per retained key at the same 32,768-slot limit. It halved each carried score after a span, added the observed row frequency, and favored an existing owner at equal score. The snapshot became visible only to the next span. This matched the archived read counts for both one-span controls. At 64K, the carry policy avoided 106,154 of 689,987 reads, up from 99,586 with the best equal-split history. At 128K it avoided 212,868 of 1,500,961, up from 195,810. The increases were 0.95 and 1.14 percentage points. Replacing row frequency with the number of distinct part-local reads did worse at both lengths. Preserving a retained owner also reduced modeled new-payload copies by 47% and 55% against a full one-span replacement at 64K and 128K. These counts exclude the cost of maintaining and publishing scores and live owners. The carry policy stayed below the three-point screen. The next serving comparison keeps the one-span filter and the landed burst refill.

A separate replay grew only the exact one-span policy used in the live candidate. It retains duplicated rows first within each part. The 1,024-row quota reproduced every span's live read count at 64K. The projected host reservation charges both snapshots, payloads, indices and the existing fixed allowance.

| Retained rows per part | Projected host bytes | 32K reads avoided | 64K reads avoided | 128K reads avoided |
|---:|---:|---:|---:|---:|
| 1,024 | 2,400,120 | 6.79% | 7.13% | 6.27% |
| 2,048 | 4,759,416 | 9.05% | 9.90% | 8.36% |
| 4,096 | 9,478,008 | 11.35% | 12.66% | 10.72% |
| 8,192 | 18,915,192 | 14.55% | 16.63% | 14.10% |

The 4,096-row quota is the smallest that passed the additional-read screen at both 64K and 128K. The serving trial below tests whether the read reduction improved end-to-end time.

A count replay checked a packed negative filter before the exact sorted lookup. At 1,024 rows per part, a 32 KiB filter with two bit probes skipped 91.40% of all later-span lookups at 64K and 93.06% at 128K. At 4,096 rows per part the same filter skipped 82.23% and 85.39%. One probe at the same size skipped 76.94% and 79.83% at the larger quota. All real hits survived in every arm, including at 4,096 rows per part. False positives still need exact key comparison. A pinned CPU replay then timed filter construction and exact probes in all six orders. It passed 11 ownership, malformed-input and replay tests and preserved read counts within each quota. Across the archived 64K and 128K lookups, the 4,096-row quota took 15.511 and 35.234 ms without a filter. A single probe took 8.551 and 18.458 ms. Two probes took 12.333 and 18.022 ms. At the 1,024-row quota the unfiltered medians were 11.956 and 21.522 ms. The fastest filtered medians were 3.961 and 7.039 ms with two probes. These times cover the CPU snapshot and lookup only. The guarded 64K audit against direct reads used 4,096 rows per part and one probe. It matched all 64 ordered payloads totaling 129,765,376 bytes, all 128 continuation IDs and equal admitted host and device placement. Direct reads fell from 689,987 to 602,631 and returned to 689,987 on stock rollback. The first span saved zero reads. Read counts in later spans fell by 8.55–23.60%, with the highest proportional reduction in the final span. Exact payload matching approved a separate comparison that excludes payload hashing from the timing interval. In the first order, prefill fell from 6.580 to 6.494 s and the summed PLE gather windows fell from 906.8 to 867.1 ms. The full request rose from 7.677 to 7.863 s as decode fell from 115.78 to 92.75 tokens/s. The final 16 decode quanta averaged 8.772 and 13.684 ms from admission to retirement. In reverse order, prefill fell from 6.499 to 6.061 s and the summed gather windows fell from 838.4 to 432.1 ms. Full request time fell from 7.633 to 7.160 s as decode moved from 111.99 to 115.64 tokens/s. Both orders matched all 128 IDs, placement and the 9,543,576-byte host reservation. Both reproduced the read reduction and shorter prefill. The single slow decode was normal benchmark variation. Retain the filtered candidate for comparison against the batched refill path.

On the landed batched-refill stack, both hash-free 64K orders preserved all IDs and placement and reduced wide file reads from 689,987 to 602,631, a 12.66% cut. Prefill went from 6.038 to 6.118 s and from 5.994 to 5.906 s. Complete requests went from 7.108 to 7.223 s and from 7.118 to 7.001 s. Geometric request throughput changed by +0.02% across the two orders. Keep the landed refill path with retention off.

### Resident prefill results

The packaged build at `f5c36b62` includes the startup cache and parallel n-gram reads for fully resident prefill of at least 512 rows. Revision `6cfb298d` adds paired expert tiles and has the same tree as `8bc59777`. The combined package at `01ffc174` adds explicit prefill placement and signed integer decode. The combined revision merged into integration at `f25c4765` with an identical source tree. All three used automatic sizing with all 10,240 expert slots, FP8 KV and 7,936-row capacity. Each run matched archived greedy IDs with zero expert transfers during the request. Startup is excluded.

| Revision | Input + output | Request s | TTFT s | Prefill tokens/s | Decode tokens/s | Last 16 tokens/s |
|---|---|---:|---:|---:|---:|---:|
| f5c36b62 | 3,964 + 128 | 1.694 | 0.522 | 7,594.94 | 108.37 | 109.27 |
| f5c36b62 | 32,612 + 128 | 5.076 | 3.810 | 8,558.68 | 100.38 | 99.74 |
| f5c36b62 | 63,362 + 128 | 8.378 | 7.082 | 8,946.57 | 98.00 | 99.81 |
| f5c36b62 | 128,000 + 64 | 15.185 | 14.536 | 8,805.83 | 97.01 | 97.76 |
| 6cfb298d | 3,964 + 128 | 1.618 | 0.447 | 8,871.20 | 108.45 | 108.67 |
| 6cfb298d | 32,612 + 128 | 4.620 | 3.317 | 9,832.51 | 97.46 | 100.52 |
| 6cfb298d | 63,362 + 128 | 7.618 | 6.332 | 10,007.28 | 98.73 | 97.13 |
| 6cfb298d | 128,000 + 64 | 14.286 | 13.641 | 9,383.81 | 97.61 | 95.25 |
| 01ffc174 | 3,964 + 128 | 1.433 | 0.453 | 8,750.83 | 129.54 | 130.08 |
| 01ffc174 | 32,612 + 128 | 4.499 | 3.392 | 9,613.51 | 114.72 | 112.23 |
| 01ffc174 | 63,362 + 128 | 7.725 | 6.627 | 9,560.53 | 115.73 | 116.60 |
| 01ffc174 | 128,000 + 64 | 14.201 | 13.597 | 9,413.59 | 104.44 | 112.76 |

These are separate qualification runs. The first build correctly declined application caching because the cache root was group-writable (0775). With a private root (0700), the second populated ten entries that remained unchanged through the next start. Use the matched pairs above to isolate each change. On the second build, resident decode varied by only 1.27 tokens/s from 32K through 128K. This series does not locate the point where offloading begins.

On `01ffc174`, the first 16 decode intervals at 128K averaged 92.58 tokens/s. The first two took 21.986 and 14.395 ms. The remaining 47 after that opening window averaged 109.20 tokens/s. The last 16 reached 112.76 tokens/s, close to the 32K and 64K tails. With only 63 intervals, the early slowdown weighs more heavily in the 128K average. All 10,240 experts were resident and no expert transfers occurred. Match generation lengths and compare early and late windows before inferring a sustained context penalty.

All three builds canceled before output and reproduced the fresh 32K continuation. The combined build retired one 7,936-row chunk before cancellation. Its four context runs retained at least 5,803 MiB free.

### Packaged BF16 decode

**Integration status.** The RTX 5090 campaign ended with the decode changes merged at `d83f64c5`, on top of the pipeline batch at `f25c4765`. The first Windows build rejected qualified type references and placement of a safety comment. Revision `65442b6a` corrected the Rust imports, local bindings and comment placement without changing kernel selection, argument order or native kernel sources. Both batches passed CI. The final merge has the same tree as `65442b6a`. The device measurements below belong to the earlier `58fd52b3` build. Main at `6b85a5a4` subsequently shipped Qwen4-35B-A3B NVFP4 with FP8 KV as the default profile.

Revision `58fd52b3` combines one-row BF16 projections with optional GDN replay. The public runner used the default graph setting of zero, the full resident bank, FP8 KV and automatic 7,936-row prefill. Every archived output ID and chunk boundary matched. Measured expert traffic was zero, and the four contexts retained at least 5,811 MiB free. Times exclude startup.

| Revision | Input + output | Request s | TTFT s | Prefill tokens/s | Decode tokens/s | Last 16 tokens/s |
|---|---|---:|---:|---:|---:|---:|
| 58fd52b3 | 3,964 + 128 | 1.401 | 0.449 | 8,837.82 | 133.40 | 135.62 |
| 58fd52b3 | 32,612 + 128 | 4.761 | 3.608 | 9,038.25 | 110.16 | 107.48 |
| 58fd52b3 | 63,362 + 128 | 7.723 | 6.655 | 9,521.62 | 118.89 | 113.93 |
| 58fd52b3 | 128,000 + 64 | 14.121 | 13.583 | 9,423.47 | 117.16 | 117.92 |

The longest benchmark session took 52.472 s including startup and cleanup. At 128K, 13.583 s of the 14.121 s request elapsed before the first token. That leaves 0.538 s (3.81%) for the remaining 63 intervals. On this short continuation, further decode optimization has little room to reduce total latency.

The independent 32K run fell from 114.72 to 110.16 decode tokens/s versus `01ffc174`. The fresh 32K request after cancellation also fell from 115.21 to 106.92 tokens/s, with TTFT nearly unchanged at 3.314 and 3.323 s. The [controlled comparisons](execution.md#single-row-bf16-projections) both favored the specialized kernels.

The two slower runs had different timing patterns. The packaged run lagged throughout. The post-cancellation slowdown appeared mainly in the second half. Each window below measures consecutive decode intervals in tokens/s, starting after the first token.

| 32K run | 1–32 | 33–64 | 65–96 | 97–127 |
|---|---:|---:|---:|---:|
| Prior package | 115.51 | 115.21 | 113.42 | 114.78 |
| BF16 package | 108.94 | 111.49 | 109.89 | 110.37 |
| Prior package after cancellation | 113.42 | 116.56 | 116.23 | 114.68 |
| BF16 package after cancellation | 116.58 | 114.32 | 97.55 | 101.53 |
| Release selector, one row | 120.91 | 119.67 | 121.38 | 119.56 |

The four packaged receipts use the same prompt and output IDs, the same prefill partitions, and zero measured expert transfers. The admission-to-retirement time rose across all four windows in the uncanceled package. The larger post-cancellation slowdown began in the third window, where mean admission-to-retirement rose to 10.219 ms from 8.570 ms in the earlier package. The gap between quanta stayed in the tens of microseconds. The added time was within individual quanta in both cases. No sampled hardware thermal slowdown flag was active. The two-second GPU samples cannot resolve timing changes inside a decode window.

The compared eager 32K runs had replay disabled. The optional resident GDN cache has one slot per eligible layer, so the current key layout cannot create capacity evictions.

A same-binary 32K screen also compared the promoted opt-in GDN replay in fresh and natural-prelude scenarios. Both pairs matched the output IDs and full-bank placement, with FP8 KV and zero expert transfers. The enabled arms verified admission of 30 graph-eligible GDN layers.

| History and order | Eager → replay decode tokens/s | Eager → replay request s |
|---|---:|---:|
| Fresh, eager first | 119.06 → 125.08 | 4.527 → 4.263 |
| Natural prelude, replay first | 117.33 → 124.83 | 4.412 → 4.492 |

Decode improved 5.06% and 6.39%. Complete request time improved in the first pair and regressed in the second as TTFT changed. The 32K screen establishes the admitted configuration and output parity. The separate 4K CUDA trace remains the direct replay-count evidence. Keep replay opt-in while request latency remains mixed.

#### Isolated fresh 32K on main

The promoted engine at `6b85a5a4` ran the 32,612-token prompt and 128-token continuation in a fresh process after the standard three-token warmup. The native package, archived IDs, automatic 7,936-row prefill, FP8 KV, eager GDN, and full expert bank were verified. Decode was **118.22 tokens/s**, TTFT was 3.435 s, and the request took 4.509 s. Admission-to-retirement means were 8.436, 8.449, 8.442, and 8.389 ms across the four windows. The corresponding decode rates were 118.13, 117.98, 118.07, and 118.73 tokens/s. Measured expert transfers were zero. The run took 44.656 s including startup and shutdown and retained at least 6,863 MiB free.

The isolated and preceding-4K arms did not reproduce the late slowdown. The first-chunk cancellation arm reproduced it more strongly on the same binary. Each arm uses a separate guarded grant. The two latter runs reproduced their respective archived histories. All three kept the same measured prompt partitions, output IDs, and zero expert transfers.

| Promoted 32K history | Decode tokens/s | Windows 1–32 / 33–64 / 65–96 / 97–127 in tokens/s | TTFT s | Request s | Guarded s |
|---|---:|---|---:|---:|---:|
| Fresh | 118.22 | 118.13 / 117.98 / 118.07 / 118.73 | 3.435 | 4.509 | 44.656 |
| After a 4K request and runtime restart | 120.83 | 120.17 / 121.92 / 121.43 / 119.79 | 3.350 | 4.401 | 52.505 |
| After cancellation on the same runtime | 70.78 | 87.08 / 64.28 / 68.93 / 66.69 | 3.297 | 5.091 | 44.082 |

The first 16 post-cancel intervals reached 110.06 tokens/s and the last 16 reached 69.04. Admission-to-retirement means were 11.446, 15.516, 14.431, and 14.945 ms across the four windows. These timings establish an association with the tested cancellation history. A separate unprofiled control naturally retired the same unscored 7,936-row step before the measured request. The prelude used the exact initial 7,936 IDs, requested zero output tokens, and ended with length after one retired quantum. The following 32K request decoded at **89.90 tokens/s** with windows of 108.04, 108.99, 106.60, and 59.30. The last 16 intervals fell to 53.09 tokens/s. TTFT was 3.308 s and request time 4.720 s. All output IDs and placement checks passed, with zero measured expert transfers. The full guarded session took 45.708 s and retained at least 6,860 MiB free. The late slowdown also occurred after a naturally completed unscored prelude.

The repeats showed a wide spread on the same frozen binary. All three passed the output, placement, and transfer checks.

| 32K repeat | Decode tokens/s | Windows 1–32 / 33–64 / 65–96 / 97–127 in tokens/s | Final 16 tokens/s | Guarded s |
|---|---:|---|---:|---:|
| After cancellation on the same runtime | 106.26 | 117.73 / 105.41 / 104.68 / 98.70 | 100.59 | 43.630 |
| Fresh with 150 ms telemetry | 120.32 | 119.71 / 121.01 / 122.63 / 117.93 | 116.27 | 43.137 |
| After natural prelude with 150 ms telemetry | 115.78 | 116.43 / 116.37 / 115.17 / 115.15 | 116.62 | 42.850 |

Seven telemetry samples fell inside the fresh decode span and eight after the natural prelude, aligned using the request-start log marker. Memory clocks held at 13,801 MHz. Graphics samples spanned 2,977–3,060 MHz fresh and 2,992–3,060 MHz after the prelude. The hardware thermal slowdown flag stayed inactive. A fresh sample just after the first token carried a software power-cap flag. Sensor update cadence and log delivery limit alignment to token boundaries. In reverse order the natural-prelude and fresh arms reached 118.86 and 114.81 tokens/s, with final-16 rates of 116.54 and 121.66. The telemetry runs leave the cause of the large late drop open.

A diagnostic CUDA trace joined all 127 embedding-to-argmax intervals after cancellation. Mean admission-to-retirement was 10.521 ms, with 6.728 ms in active kernels, 3.168 ms between kernels, and 0.625 ms outside that GPU span. Of the internal gaps, 2.178 ms elapsed before the next CUDA launch API entered. The largest gaps were around hyperconnection injection and the transition between split BF16 projections. The median vocabulary projection was 0.599 ms. Sampled memory clocks held at 13,801 MHz during decode and sampled graphics clocks were 2,977–3,052 MHz. The matched fresh trace averaged 6.734 ms active, 2.721 ms between kernels, and 0.739 ms outside the GPU span. Before-launch time was 1.826 ms. The profiled difference was 0.327 ms per token, with nearly identical active kernel time. The two profiled rates were 94.69 and 97.80 tokens/s. This pair did not reproduce the full unprofiled timing difference. Nsight overhead and the trigger for the much larger late slowdown remain separate measurement questions.

In a separate same-runtime diagnostic, two six-request grants alternated an extra naturally completed prelude with no added prelude. Both reused runtime allocations and matched the same outputs with zero transfers. Decode ranged from 114.16 to 120.81 tokens/s across the twelve requests. The lowest full rate was a no-prelude trial, whose last 16 intervals reached 102.76 tokens/s. These warmed trials leave the origin of the larger slowdown unresolved.

A lighter host-stage probe sampled four layer boundaries at 16 decode positions. The counterbalanced fresh runs had median periods of 8.427 ms with the probe off and 8.462 ms with it on, a 0.42% increase. The second enabled run slowed to 110.15 tokens/s in its third window. The three slowest quanta in that window fell between sampled positions. A separate sampled MoE readiness-to-entry interval reached 1.044 ms on a different quantum. The host records leave the cause of that window unresolved. The first natural-prelude pair on the same probe binary reached 119.53 tokens/s disabled and 119.34 enabled. In reverse order the enabled and disabled arms reached 120.35 and 118.02. All four natural-prelude runs retained stable late-window rates. None reproduced the largest slowdown.

With capture set to 1, a separate 4K profile verified all 128 IDs and joined 3,810 successful driver launches to 152,400 GPU nodes. Each of the 30 GDN layers replayed a stable 40-node sequence for 127 steps. Each sequence included four unsplit, four split-4 and seven split-8 specialized BF16 projections. The profiler combined two log writes, so the original checker missed the ready-time cache snapshot. A second audit verified the combined marker, original manifest, ten final entries and teardown. Use the trace for execution coverage only. It cannot establish a speedup or cache identity at readiness.

### Host fallback at 20 GiB

All three builds used a 7,704-slot bank at 20 GiB. Each reproduced both archived continuations with the same transfer counts. On `01ffc174` the host routed two fresh 3,964 + 128 requests in sequence with FP8 KV, a 4,096-row workspace and no cached prompt tokens. Each miss loaded one expert record.

| Request | Misses and transfers | TTFT s | Decode tokens/s | Request s |
|---|---:|---:|---:|---:|
| First | 10,704 | 2.928 | 31.80 | 6.922 |
| Second | 4,819 | 1.733 | 26.61 | 6.506 |

The second request reached its first token sooner but decoded more slowly. Whole-request transfer counts alone cannot explain the decode rate. The [host RAM comparison](#how-much-expert-traffic-can-host-ram-absorb) separates prefill and decode on an earlier build.

The follow-up at `58fd52b3` also matched both archived outputs and the same transfer counts. Its first and second requests took 7.383 and 5.519 s at 28.63 and 33.24 decode tokens/s respectively. The order of the decode rates reversed between builds. These checks establish correct fallback behavior under memory pressure.

The initial fallback verifier required a shutdown message emitted only by the fully resident path. A supplemental check validated the original host-route log, closed memory account, zero retained device bytes, exact outputs and transfer accounting. It rejected four altered logs. No rerun was needed.

At 20 GiB, both 32K scratch arms used FP8 KV, a 4,096-row workspace, 7,704 slots, per-span expert delivery and compact weighting. The first request in each process started with an empty expert cache. Each process then repeated the prompt without prefix reuse. Both arms matched the 128 archived IDs for each request and passed the shutdown checks.

| Pack path | Cold prefill s | Cold request s | Repeat prefill s | Repeat request s | Prefill transfers cold / repeat |
|---|---:|---:|---:|---:|---:|
| Per-span gather and pack | 15.183 | 19.563 | 13.100 | 17.492 | 44,039 / 35,100 |
| Shared pack and indexed gate/up | 15.273 | 20.170 | 12.979 | 17.830 | 44,107 / 35,218 |

The two arms issued the same number of expert requests. Indexed packing had 68 more cold and 118 more repeat prefill fills and evictions, plus three and one more during decode. The descriptive prefill difference was under 1% in each phase. The transfer counters measure device expert-cache fills. Hold the ordered fetch, arrival, lease release, and eviction sequence fixed on both arms before attributing a partial-bank timing change to packing.

#### How much expert traffic can host RAM absorb?

A separate 3,964 + 128 screen on `2573887a` used one instrumented executable. Both processes had 7,704 device slots at 20 GiB, FP8 KV, a 4,096-row workspace and file-backed n-grams. Each ran two fresh sequences with no prompt reuse. All four continuations matched at every token. The first sequence started with empty expert caches. The operating system could cache files in both arms.

Space-time framing — A host hit supplies the same record to the pinned transfer buffer. It avoids a file read while leaving GPU placement, transfer volume and miss handling intact.

| Host cap and expert tier | Request | Prefill file reads | Decode file reads | RAM hits in prefill / decode | GPU fills | TTFT (s) | Decode tokens/s | Request (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 GiB, file only | First | 9,392 | 1,312 | 0 / 0 | 10,704 | 2.878 | 24.60 | 8.040 |
| 16 GiB, 9,097 RAM slots | First | 9,392 | 116 | 0 / 1,196 | 10,704 | 3.061 | 26.86 | 7.789 |
| 12 GiB, file only | Repeat | 4,799 | 20 | 0 / 0 | 4,819 | 1.702 | 21.52 | 7.603 |
| 16 GiB, 9,097 RAM slots | Repeat | 196 | 0 | 4,603 / 20 | 4,819 | 0.954 | 22.46 | 6.608 |

The RAM tier delayed the first token by 183 ms on the initial request. From output 56 onward it stayed ahead and finished 251 ms earlier. On the repeat it saved 748 ms to the first token and 996 ms through completion. Process-group peak memory was 2.25 and 17.06 GiB under identical 22 GiB limits. Compilation cache state differed at startup, so this single pair describes the requests only.

The repeat already avoided all expert file reads during decode with 9,097 RAM slots. Covering all 10,240 records would add 1.89 GiB of payload. The remaining 196 prefill reads requested 331.52 MiB in total. Preloading the whole bank would also move work to startup. Count that cost separately before selecting full residency.

#### Sizing a demand-filled expert cache

The Flash planner at `a01ca51b` skips the expert RAM tier when all 10,240 records fit on the GPU. When only some fit, the host tier starts empty and fills on demand. It can hold up to 10,240 records. If it would cover no more records than the GPU cache, the runtime reads directly from the file.

A 42-case CPU check used the actual Qwen4 model index and synthetic budgets. The native profiles below used 4,096-row prefill, a device BF16 head, a 970 MiB mapped embedding, FP8 KV, eight concurrent reads, file-backed n-grams and no prefix checkpoint. The exact device budget for 7,704 slots was 21,473,205,664 bytes at 32K and 22,605,790,624 at 128K. Only the first fits a 20 GiB device cap.

| Upload ring (MiB) | RAM slots at 12 GiB | At 16 GiB, 32K | At 16 GiB, 128K | At 18 GiB | Host budget for 10,240 (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0 | 9,036 | 9,036 | 10,240 | 17.988 |
| 128 | 0 | 8,998 | 8,998 | 10,209 | 18.050 |
| 256 | 0 | 8,923 | 8,922 | 10,133 | 18.175 |

At 32K with a 64 MiB ring, the fixed host allowance is 1,152,627,728 bytes. Full coverage adds 18,161,336,320 bytes of records and 350,304 bytes of metadata. An 18 GiB host limit leaves 12.43 MiB for this plan. Increasing the ring to 128 MiB puts full coverage 51.57 MiB over the same limit. At 128K, KV table staging adds another 81,920 bytes.

**Space-time framing.** Returning a pinned buffer can leave it in the pool. A 4,096-row gather followed by 2,048 rows can retain both size classes. The revised bound includes 8,404,992 bytes for additional retained classes, 496,648 bytes for two permanent readbacks and per-layer KV table staging. It assumes no reuse between borrowers. The previous 9,041-slot estimate at 16 GiB with a 64 MiB ring omitted those charges. The earlier 9,097-slot serving measurement used another planner.

At the minimum device budget for all native experts, either a 512 MiB or a 970 MiB pinned ceiling moved the embedding onto the device and left 9,666 expert slots. The embedding alone would consume the entire 970 MiB ceiling. At 32K, a ceiling of 1,067,774,984 bytes admitted the mapped embedding, required transport and a 4 MiB ring. One byte less switched back to the device embedding.

For smaller device budgets the native planner can also map the BF16 output head, keeping the device head first when it fits. With a 12 GiB host cap and 64 MiB ring the 7 GiB / 32K profile admitted 408 GPU slots and the 8 GiB / 128K profile admitted 374. Both reserved 6,041 demand-filled RAM slots. The minimum 16-slot device plans required 6,820,896,160 and 7,953,481,120 bytes respectively. One byte less failed admission in each case. The PLE key and value projections still have to fit on the device. These figures come from CPU placement and loader checks. A separate device run exercised the 7 GiB case.

The [compact plan](quantization.md#optional-expert-companion) reuses its upload ring in two phases. The maximum-width profiles leave insufficient device memory for an additional prefix checkpoint.

#### Demand-filled banks at 16 and 18 GiB

The native path’s record checksum depends on placement. Full device routing checks the CRC as it prepares the bank at startup. The partial host-routed path doesn’t run that check on each demand. Removing a per-miss CRC would save no time in this configuration. This behavior dates to `f136d585` and holds through `763eb409`. A [separate test](#native-bank-checksums-and-runtime-readiness) measured the effect of skipping the startup scan on a full bank.

The installed release driver at `8edaa2a3` ran the same 3,964-token prompt twice per process with 128 outputs each time. At 20 GiB of device memory both runs used 7,704 device slots, 4,096-row prefill, FP8 KV, a 64 MiB upload ring and host routing. The host limit was the only setting that changed. Prompt reuse was off. All four requests matched all 128 archived IDs.

| Host limit | RAM slots | Request | Expert uploads to GPU | Process storage reads (bytes) | First output (s) | Decode (tokens/s) | Request (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 GiB | 9,036 | First | 10,704 | 16,869,281,792 | 3.136 | 26.96 | 7.847 |
| 16 GiB | 9,036 | Repeat | 4,819 | 393,732,096 | 0.935 | 31.07 | 5.023 |
| 18 GiB | 10,240 | First | 10,704 | 16,793,108,480 | 3.102 | 33.19 | 6.929 |
| 18 GiB | 10,240 | Repeat | 4,819 | 0 | 0.918 | 25.84 | 5.832 |

Neither process uploaded an expert before readiness. At 18 GiB, the entire bank could be cached on the host and the repeat recorded no storage bytes. The GPU still needed 8,546,824,192 bytes of expert uploads on each repeat. Linux `/proc/self/io` reports storage reads for the whole process. The OS page cache can satisfy file requests without increasing that counter. This run cannot establish how many logical expert reads reached the file layer.

**Space-time framing.** The host cache fills records on demand but reserves their memory up front. At readiness, the anonymous mappings matching the expected arena sizes already had 16,025,964,544 and 18,161,340,416 bytes resident. Those sizes alone cannot establish which records are valid. The processes peaked at 17,773,346,816 and 19,872,407,552 bytes, below the 24 GiB process limit. Both released all claims.

Readiness took 12.097 and 12.340 s. Total time through cleanup was 25.821 and 25.885 s in one pair. Each arm won a different request. The evidence supports the change in host capacity and storage activity. It gives no repeatable speed advantage for 18 GiB.

#### Running with a 7 GiB device budget

The installed candidate at `8edaa2a3` served a 51-token Spanish prompt and matched all 60 reference IDs through the stop token (248046) at a 64-token ceiling. The 32K setting was the context capacity. This used an RTX 5090 with a software budget of 7 GiB and at least 25,482 MiB physically free. It does not establish support on a different GPU with 7 GiB of physical memory.

Both BF16 embedding and output tables were host mapped. The planner kept the PLE projections on the device and admitted 408 native expert slots, 6,041 RAM slots, FP8 KV, a 64 MiB upload ring and a 4,096-row prefill limit. The device plan used 7,516,134,816 bytes including reserves, leaving 57,952 bytes of budget. The 12 GiB host plan used 2,147,808,264 pinned and 10,736,303,602 pageable bytes. The entire process group peaked at 14,763,847,680 bytes including file cache, with no limit or out-of-memory events under a separate 22 GiB ceiling.

**Space-time framing.** Mapping the head removes 970 MiB from fixed device storage. The smaller bank has to replace experts frequently. Both the device miss count and upload bytes were zero at readiness. During the request, 11,093 expert uploads moved 19,674,189,824 bytes and caused 10,685 evictions. These counters cannot distinguish RAM hits from file reads. Readiness took 42.557 s including 32.62 s for the host-routing kernel catalog. First output took 1.149 s from submission, decode ran at 10.96 tokens/s and the whole request took 6.530 s. Tracked live device bytes reached 5,176,574,904 at completion and returned to zero after cleanup.

#### Smaller device budgets with 2,048-row prefill

With the actual Qwen4 index, a 12 GiB host budget, a 64 MiB upload ring and FP8 KV, reducing prefill from 4,096 to 2,048 rows cuts workspace from 926,362,688 to 469,052,480 bytes. Both the embedding and BF16 output head stay mapped. The key and value projections for the per-layer embeddings (PLE) stay on device.

| Device budget | Context | Minimum plan with 16 slots (bytes) | Expert slots at 2,048 rows | Device slack (bytes) |
| --- | ---: | ---: | ---: | ---: |
| 6 GiB | 32K | 6,363,585,952 | 60 | 828,000 |
| 7 GiB | 128K | 7,496,170,912 | 27 | 512,608 |

These are CPU placement and loader checks. With 4,096 rows both budgets lead to staged fixed weights, which the loader refuses. A hypothetical extra 40 MiB charge at 2,048 rows leaves 36 slots at 32K and puts the 128K plan 21,921,184 bytes below its minimum.

**Space-time framing.** The two PLE projections occupy 32 and 8 MiB. A staging ring with four 32 MiB slots would use 88 MiB more than keeping both resident. A one-slot ring could save 8 MiB. At exactly 6,355,197,344 bytes that alternative suggested staging both projections with 16 expert slots. The loader rejected it. The n-gram tables still used file access with a 48 GiB host budget.

The same installed release then served the 51-token Spanish prompt at both 2,048-row settings on an RTX 5090. Both matched all 60 output IDs through EOS. The context lengths below are configured capacities. Both runs had at least 26,425 MiB of free memory on the physical card.

| GPU budget and capacity | GPU slots | Host slots | Ready (s) | First output (s) | Decode (tokens/s) | Request (s) | Evictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 GiB at 32K | 60 | 6,052 | 14.524 | 1.088 | 9.98 | 7.002 | 22,428 |
| 7 GiB at 128K | 27 | 6,052 | 11.297 | 1.070 | 10.12 | 6.899 | 22,461 |

Both runs started with zero uploads, then counted 22,488 device misses, zero device hits and 39,883,997,184 bytes uploaded. The [408-slot run](#running-with-a-7-gib-device-budget) on the same prompt needed only 11,093 uploads. The counters do not measure expert file reads. Kernel loading took 1.45 and 1.49 s. The 22 GiB process groups peaked at 16,807,481,344 and 14,365,724,672 bytes, including file cache, with no limit events. Tracked device allocations returned to zero after the final reader retired.

#### Which expert reads can previous routes predict?

An independent replay of the `b5ff035a` file-backed trace joined each ordered eight-expert demand to its resident or absent result. It covered the 384 decode steps after the initial output on the 3,964 + 385 fixture, with 7,704 device slots, FP8 KV and no expert RAM tier. A key identifies both the layer and the expert.

**Every one of the 2,002 misses was the first use of its key in this decode.** Of 6,084 distinct keys, 4,082 hit on first use. All 116,796 later demands hit, including 34,083 repeat demands for the initially missing keys. First use here excludes prefill. This observation holds even where the initial slot contents are unknown.

| Decode steps | Steps with a miss | Layer groups with a miss | Missing records |
| --- | ---: | ---: | ---: |
| 1–32 | 32 | 311 | 587 |
| 33–128 | 96 | 549 | 703 |
| 129–256 | 116 | 432 | 468 |
| 257–352 | 73 | 189 | 197 |
| 353–384 | 24 | 45 | 47 |
| All 384 | 341 | 1,526 | 2,002 |

Replaying the preceding token's choices generated 119,496 candidates. An online top-ten co-occurrence predictor generated 149,208. Both drew only from previously seen keys. Neither could cover a miss in this trace. The [activation-based predictor](#predicting-the-next-layer-from-the-current-input) can also name unseen keys.

**Space-time framing.** Earlier reads can remove an exposed wait only if the record is absent and arrives before demand. With perfect advance knowledge, one candidate per layer and four reads outstanding, four host slots cost 7,094,272 bytes. The recorded service intervals allowed 1,024 timely reads. The modeled idle saving was at most 1.808 ms/token overall and 0.585 ms/token in the last 32, before prediction overhead and the ordinary device upload. No prefetch ran during the recorded request.

#### Time available for next-layer reads

The replay joined each miss to its own file read and GPU copy. For each token, time starts at the last recorded expert demand of the preceding layer and ends at the missing expert’s first demand. There were 98 misses in layer zero with no such opportunity. Among the other 1,904 misses, 1,807 keys were known to be evicted at the decision point. The earlier events left the other 97 unknown.

| Decode steps | Misses with a predecessor | Median lead (µs) | Median read (µs) | Median read through copy retirement (µs) | Reads finished in time | Reads and copies finished in time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–32 | 544 | 1,250 | 605 | 741 | 437 | 419 |
| 33–128 | 668 | 1,018 | 588 | 809 | 498 | 383 |
| 129–256 | 455 | 697 | 549 | 773 | 291 | 192 |
| 257–352 | 191 | 678 | 519 | 739 | 141 | 80 |
| 353–384 | 46 | 643 | 511 | 751 | 34 | 18 |
| All 384 | 1,904 | 996 | 567 | 769 | 1,401 | 1,092 |

These counts assume perfect knowledge, the observed service time per record, unlimited parallel reads and no contention from moving work earlier. They count timely completion even when the GPU was already busy. Excluding keys with unknown residency leaves 1,341 reads and 1,046 completed copies. With a hypothetical 100 µs delay before issuing each read, those counts fall to 1,181 and 961.

**Space-time framing.** Read times changed less than available lead. Even with perfect predictions, only 18 of 46 eligible reads in the last 32 steps could complete the upload before demand. A late transfer may still hide some work. The counts alone cannot predict elapsed time.

#### Predicting the next layer from the current input

A private observer on the same `b5ff035a` workload saved the 2,048 BF16 inputs to each of 40 expert routers across 384 decode steps. An offline projection with the same layer's router reproduced all 122,880 ordered top-eight choices, including tie order. The predictor then applied the **next** layer's router to each current input. That yields 14,976 predictions for layers 1–39 with no training on the continuation.

The observer reproduced all 385 emitted IDs and the entire ordered cache demand sequence. The cache comparison failed a stricter check. Among the 2,002 common misses, 424 chose different victims. Layer 13 expert 6 at position 3,986 also missed in the observer run after an eviction 1.994 ms earlier. It hit in the original. The tables use the original history and its own intervals. The observer history is a separate sensitivity check. No timing comparison between runs is valid. The first capture exceeded its guard during the measured request. Precompiling the same catalog and removing duplicate route readbacks allowed the second capture to finish under the original limits.

**From predictions to useful reads.** The top ten covered 76,580 of 119,808 actual expert choices, but only 921 of 1,904 misses with a predecessor. For each prediction, scan the ten in rank order and choose the first expert known to be evicted at the preceding layer's last demand. Skip unknown states. At most one hint per layer survived, giving 4,294 proposed reads and 611 matches to the immediate next layer. Using the recorded time of each matched miss, 457 file reads could finish before demand. Of these, 355 could also complete a GPU upload.

| Prediction rule | Shared slots | Uploads in time | Matches arriving late | Other hints |
| --- | ---: | ---: | ---: | ---: |
| First known eviction in top 10 | 1 | 269 | 199 | 2,909 |
| First known eviction in top 10 | 2 | 355 | 254 | 3,680 |
| First known eviction in top 10 | 4 | 355 | 256 | 3,683 |
| Up to two known evictions in all 256 | 4 | 531 | 416 | 20,920 |
| Up to four known evictions in all 256 | 4 | 486 | 333 | 25,850 |

The slot model uses the recording's median service interval for a hint with no corresponding immediate miss. It holds the original device cache and demand sequence fixed. The two-slot top-ten rule adds 6.53 GB of such traffic at 1,773,568 bytes per record, versus 3.55 GB for all original misses. The independent observer history gave 394 timely uploads, 217 late matches and 3,679 other hints out of 4,290 admissions. The historical policy reads into host memory. The upload counts model what a subsequent transfer could cover.

#### Can a later demand use the predicted record?

A second replay holds the 4,294 top-ten hints fixed and allows the host to retain their payloads. It coalesces duplicate hints, removes each record at first demand and drops the oldest when capacity is exhausted. The clock starts at the first retained hint. A matched read counts as timely when the recorded read duration fits before demand. This optimistic calculation ignores contention and the time to reclaim a slot with a read still in flight.

| Host records retained | Reads issued | Later or immediate matches | Reads in time | Reads without a match before removal |
| ---: | ---: | ---: | ---: | ---: |
| Immediate use only | 4,294 | 611 | 457 | 3,683 |
| 16 | 3,696 | 632 | 503 | 3,064 |
| 64 | 2,704 | 688 | 576 | 2,016 |
| 256 | 1,515 | 783 | 687 | 732 |
| 424 | 1,239 | 816 | 727 | 423 |

At 424 records the replay retained every unique hint until use or the end of the request. It needed 717.16 MiB for record bodies, and 423 records totaling 750,219,264 bytes were never used. The separate observer history gave 728 timely reads with the same 423 unused records. In both histories, repeated hints for a retained record consumed no new slot.

**Space-time framing.** On the original history, all 816 matched reads together occupied 1.302 ms of service per decode step, even counting overlapping intervals in full. Only 1.262 ms per step fit inside the available lead. For scale, raising the diagnostic rate of 30.92 tokens/s by 5% would take 1.540 ms less per step. This model omits the cost of running 39 extra routers per step, handling wrong hints and uploading the records. Leave this policy off for the measured file-backed placement. The measured runtime made no speculative reads.

### Flash-Next prefix checkpoint sizing

The promoted Flash-Next path starts a fresh sequence for each request and reports zero cached prompt tokens. The generic host prefix cache is opened by a different generation path. A Flash-Next checkpoint must restore the GDN recurrence and convolution for all 30 GDN layers, PLE convolution and n-gram history, the QSA compressed keys and partial block tails, and the ten FP8 KV frontiers together.

| Checkpoint position | FP8 KV MiB | QSA index MiB | GDN and PLE device state MiB | Standalone payload MiB |
|---:|---:|---:|---:|---:|
| 2,048 | 21.25 | 1.26 | 61.55 | 84.06 |
| 7,936 | 82.34 | 4.86 | 61.55 | 148.75 |
| 32,768 | 340.00 | 20.01 | 61.55 | 421.56 |

These are payload estimates using the promoted planner geometry, with full KV pages and space for both QSA tails. The 32K KV, QSA and GDN terms match the standalone planner receipt. The estimates exclude serialization, alignment beyond KV page rounding, allocator overhead and host metadata. Sharing immutable prefix pages can avoid copying that portion for every branch. Each independent state checkpoint still needs the recurrent and convolution payload. A first branch replay should compare full and restored paths across a QSA block boundary, a KV page boundary and a changed suffix, then measure restore and save costs against skipped prefill time.

A minimal CPU restore model used a 255-token checkpoint with two ordered suffixes, crossing a QSA block at 256 and a KV page at 257. Its exact private-buffer layout needs 67,480,576 padded bytes plus metadata. Four controls exercised extracted sequence-frontier methods with simulated payload, page and marker events. Restore needs an independently checked destination page table and publication after copy-marker confirmation.

The live fixed-owner witness used a 3,839-token prefix, captured in 381 spans totaling 108,768,256 aligned bytes. It replayed forced suffixes A, B and A again against fresh serial A and B on the same owner. All compared BF16 logits and live state matched, including GDN and PLE history, the QSA tail in a different physical slot, completion of QSA block 960, and the first FP8 KV row in page 16. The verifier checked source KV was populated and the destination was cleared before restore. It interrupted a separate restore after 2,293,760 bytes and required refusal of nonfresh continuation before a complete retry. The guarded proof completed in 43.713 s including startup, repeated prefills and diagnostic state reads.

The timing witness ran eight matched fresh and restored rounds on the same owner with warm pages, alternating family order. Each family includes its first prefix, and the cached times below include the measured one-time checkpoint allocation. The timed restore copies every committed span, waits for its marker and publishes the restored context. Separate checks verified exact logits and state after the timing.

| Branches | Median fresh ms | Median cached ms |
|---|---:|---:|
| A | 461.681 | 467.596 |
| A/B | 927.249 | 486.364 |
| A/B/A | 1,397.129 | 506.672 |

Median checkpoint allocation, capture and restore took 0.099, 2.249 and 1.532 ms respectively. Every paired two- and three-branch round improved. The proof grant took 61.448 s including startup, warmup and correctness checks. It covers one serialized owner and one reusable prefix. Cache admission, cancellation and concurrent serving need separate checks.

The 3,839-token witness uses a forced split. A separate live control repeated the exact natural 3,964-token serving prompt as a single scored chunk on the 7,936-row plan. A private 110,204,416-byte checkpoint reproduced the first two archived choices, next-row BF16 logits and the state frontier across restore. It refused both artificial split schedules and a key with altered IDs. An interrupted copy refused continuation. The one-owner correctness grant took 43.678 s including startup. That run covered one owner. The two-owner relay trial below covers concurrent requests.

An unconditional greedy repeat can reuse the saved first choice under an exact owner and prompt key. Sampling or constraints require an immutable, unfiltered 496,640-byte BF16 score row and each request's own sampler. The same Rust sampler matched fresh selection and its reference on a synthetic full-width row across 20 configurations. The restored first draw uses committed position 3,964. Using zero changed three of four tested choices. The live follow-up retained the raw host-scored BF16 row and restored device state for the same natural 3,964-token prefix. Fresh and restored runs matched both selected IDs, next logits and state for two sampling seeds and a synthetic constraint exercised through the actual sampler. The seeds selected distinct first IDs, and the second seed exercised a zero draw. Cancellation before selection used zero draws and made zero constraint calls. The guarded single-owner run completed in 54.086 s with 7,035 MiB minimum free device memory. Later serving probes below cover cancellation during a transfer and relay delivery. A full hit needs explicit progress and cached-token reporting because no new prefill quantum is submitted.

A CPU prototype exercises the Flash serving owner and the API generation relay through their normal request entry points, with a mock copy backend. After retiring a full restore it credits cached prompt tokens before the first token and uses the request's sampler at the restored position. The checks cover key and score mismatches, cancellation before and during restore, lease retention through retirement and copy failure. The relay reports the same cached count in live and final usage. The live device stepper still follows the miss path. Enabling it requires trusted cache scope, charged storage and a real device retirement tied to each lease. A follow-up CPU cache prototype tested private capability sharing across independently admitted owners. Cache lookup binds the loaded model identity, numerical launch geometry, exact tokens and score transport. Eviction removes the key immediately while the restore lease keeps the allocation and its planner charge live. The Flash CPU suite passed 335 cases, with three device cases ignored. An actual sampled device retry reached the startup ledger and exposed a refused 528,144-byte host checkpoint claim. Runtime host capacity equaled the named plan consumers, leaving no allowance for that late claim. A CPU follow-up reserves 528,144 host bytes and the 110,204,416-byte device slot at startup after choosing the ordinary resident plan. The exact-budget, missing and one-byte-short controls passed, as did retaining the real host charge through eviction and directory stop until the restore lease retired. The guarded sampled device retest passed with the planned reservation, the full resident bank, FP8 KV and automatic 7,936-row capacity. The restored BF16 prefix scores and next logits matched the fresh pass and produced the same archived two-token sample. The 46.776 s guard left at least 7,041 MiB free. A separate 49.684 s greedy device grant reproduced IDs 2 and 16,107 with the same FP8 KV and 7,936-row capacity. It left at least 7,045 MiB free. Both grants used a single live seat. Seven mock-owner controls passed, including shared capability lookup, retirement after eviction and cancellation while a second owner holds a restore lease. Separate sampled and greedy witnesses ran two live owners on the device with a 1,578,731,800-byte second seat. Submissions were serialized. In the sampled witness, cancellation followed device copy confirmation. In the greedy witness, cancellation preceded it. Both kept the second restore lease across eviction and reproduced the exact corresponding continuations on both seats. This CPU check used a synthetic grant. Separate tests measured physical overlap and the [single-tenant server setting](#single-tenant-prompt-reuse).

The HTTP generation path in the original two-seat experiment had no trusted prefix-sharing grant. A synthetic policy check passed 13 eligibility cases with an out-of-band test grant. A guarded private two-seat trial on integration `4bb201c2` then ran a 7,936-row prefill on seat A and restored a 3,964-row checkpoint on seat B. It used independent allocations, pre-reserved pages and tables, and separate compute and copy streams. The sampled continuation reproduced IDs 4,277 and 271. Seat A matched serial logits and continuation. Cancellation reached the still-pending B marker, reported zero cached tokens and retained the copy lease through retirement. The subsequent successful B restore credited all 3,964 cached tokens.

Correlated CUDA activity recorded 391 checkpoint copies totaling 110,201,856 bytes. All 0.707 ms of observed checkpoint copy activity intersected one kernel from the independent prefill. The longest individual intersection was 4.320 µs. The startup-inclusive guard completed in 49.213 s with 5,483 MiB free at minimum. This establishes physical overlap for the private two-seat fixture. That revision’s HTTP path could not identify callers. The later [server check](#single-tenant-prompt-reuse) shares only with an explicit opt-in for an entire single-tenant server and one loaded model lifetime. Neither experiment establishes isolation between different tenants.

A separate private exact-repeat comparison measured the real sequence owner from admission to final response, excluding the diagnostic state readback. The two fresh requests took 441.043 and 449.231 ms. Their matching restores took 11.300 and 14.554 ms. First-token time fell from 427.958 and 441.324 ms to 2.416 and 1.596 ms. All four produced the same two sampled IDs with matching BF16 logit and terminal state digests. Fresh requests included the unrelated and unscoped owners. Edits, shorter inputs and a different score path missed. The seed prefill took 502.285 ms and checkpoint capture confirmation took 1.102 ms. The guarded process took 41.600 s with 5,545 MiB free at minimum.

A guarded private appended-turn comparison restored the same 3,964-token prefix and submitted a real 20-token suffix through the sequence owner. The corresponding fresh arms split the prompt at the same boundary. An initial audit used a linear QSA estimate and refused the first arm before comparison. The corrected audit checked all 401 device spans and the full 110,445,696-byte state at the resulting frontier. Restored and fresh sampled IDs, both raw BF16 score rows, and the GDN, convolution, PLE, QSA, and FP8 KV state all matched. An unrelated or unscoped owner and an edited prefix used fresh prefill. Cancellation retired its pending restore with no committed cache hit or suffix. Eviction kept a held lease valid through retirement.

The two fresh arms spent 46.736 and 77.757 ms on the suffix. The corresponding restored arms spent 45.918 and 76.207 ms on it, plus 4.770 and 1.763 ms on restoration. The seed prefix took 465.926 ms and capture confirmation took 1.058 ms. These timings isolate the measured work and do not include complete HTTP request handling. The guard completed in 46.445 s with at least 5,545 MiB free and zero expert transfers. The private owner path proves appended work and scoped reuse at the forced 3,964+20 split. At a 7,936-row limit the ordinary planner uses one chunk for 3,984 tokens. A natural-boundary control can seed 4,096 tokens and append eight, which the ordinary planner also serves as 4,096+8. A private CPU proof used the real FlashEngine mailbox and one charged cache slot. At a 7,936-row limit, its inline 4,096+8 and deferred 7,936+20 cases restored the first natural chunk and matched the ordinary host-scored suffix and synthetic continuation. A 3,964-token frontier inside the natural 3,984-token chunk stayed on the ordinary path. The 39 focused checks include a one-byte-short claim, cancellation before confirmed retirement, and teardown with a held lease. A private CUDA comparison then used 4,104 raw IDs in the actual 4,096+8 partition. The seed appended the first 132 IDs of the frozen 3,964-token input to that input, and the next eight IDs supplied the suffix. The normal owner retired the unscored 4,096-row chunk before emitting a token. A restored prefix reused the 391 device spans through one covering copy marker, then admitted the same eight-row suffix. Fresh and restored paths matched both sampled IDs, both full BF16 score rows and the packed terminal state at 4,105. The outsider and edited-prefix controls ran ordinary prefill. The guard completed in 48.442 s with at least 6,977 MiB free. One slot charged 111,722,496 device bytes and 120,253,216 host bytes including diagnostic readback. This is one private seat. A separate device test set the real request's cancel flag after submitting a restore and before the host consumed copy confirmation. It evicted the key and proved the slot stayed leased until that confirmation. The canceled request committed zero tokens, submitted no suffix, and emitted no output. The ordinary retry matched both archived sampled IDs and full BF16 score rows and the terminal state. The guarded process took 48.045 s with at least 6,977 MiB free. The private test covers cancellation before owner admission and does not establish when the GPU finished the copy.

The HTTP API supplies no trusted caller identity. An early test explored a server-issued grant for a group of callers. The later [single-tenant candidate](#single-tenant-prompt-reuse) lets the operator opt in for one server and loaded model. In either case the owner credits reuse only after confirming the copy for the current snapshot lease and restore ticket. A private CPU fixture passed through the real serving backend and response relay to a shared Flash owner with a deterministic stepper. Two distinct principals in one grant group shared the natural 4,096 + 8 partition, and live and final usage both reported 4,096 cached tokens. Missing grants, a different group, and a different model epoch took the ordinary path. Eviction, replacement, stale and duplicate tickets, cancellation, and a held slot all preserved the expected admission and retirement behavior. The fixture constructs each adapter with a trusted grant.

A private single-seat device witness passed the natural 7,936+20 partition through the real serving backend, generation relay and Flash owner. It used a raw-token fixture formed from the archived tokens and seeded the checkpoint through the earlier device capture adapter. An in-process grant authorized the restored request. Fresh, restored and ordinary retry matched both full BF16 score rows, both generated IDs and the packed terminal state. Live and final usage credited 7,936 cached tokens only for the restored request. Cancellation through the generation handle evicted the key while retaining the slot until the host consumed copy confirmation. The canceled request committed no frontier and emitted no output. The startup plan charged 155,959,296 device bytes and 164,653,056 host bytes, including test metadata and staging. The guard took 46.557 s with at least 6,907 MiB free. This device check covers one private serving seat.

A guarded follow-up used two independently charged Flash owners on the same resident model and the real serving relay with a private grant. The natural 4,096+8 prompt produced the same two greedy IDs in the fresh, seed, restore, outside-scope, concurrent-owner, and retry requests. The authorized restore credited 4,096 cached tokens and submitted one prefill quantum. The outside-scope request credited zero and submitted both quanta. While the second owner's host copy confirmation was held, the first owner completed a fresh request. Canceling and evicting the held restore credited zero, submitted no suffix and emitted no output. Releasing the confirmation let the held lease retire. The run moved zero experts during the requests and tracked device bytes returned to zero. The guard took 44.948 s with 5,480 MiB free at minimum. This proves owner progress while host confirmation is pending. Physical CUDA overlap was measured in the earlier two-seat test. This relay experiment measured owner progress.

#### Single-tenant prompt reuse

Single-tenant prompt reuse reached `rust/next-21` at `763eb409`. Requests are isolated by default. Setting `prefix-cache.flash: single-tenant` permits prompt sharing across callers on one server for the lifetime of its loaded model. Use it only where all callers may see the same prompt history. Request fields cannot grant sharing. The server checks the first prefill cut and the owner credits a restore only after copy confirmation.

A device test on `7ba02818` used complete chat turns and changed a single digit in the user message after the saved prefix. The fresh reply to `1+1` was `2`. Both fresh and restored replies to `1+2` were `3`. All three ended with the same stop token. At 259 of 522 prompt tokens, the run copied a nonempty raw QSA tail, confirmed one capture and one restore of that tail and credited precisely 259 tokens in both live and final usage on the edit. Cancellation, recovery after failed preparation, and a second server on the same runtime passed their controls. This checks generation through the actual server backend. It does not measure HTTP latency.

| First cut | Prompt tokens | Shared tokens on edit, live and final | Minimum free GPU memory (MiB) |
| --- | ---: | ---: | ---: |
| Explicit 259 | 522 | 259 | 8,489 |
| Explicit 4,096 | 4,113 | 4,096 | 7,755 |
| Automatic 7,936 | 7,953 | 7,936 | 7,015 |

Each run used the same test binary, model generation and stop rule. Both the 4,096-row case and the automatic 7,936-row case restored the checkpoint and processed the remaining 17 tokens. The different cold answers guard against a false pass where the server always returns the earlier answer.

An earlier fixture overwrote a chat delimiter and reached an unexpected output control token on the ordinary edited request. A labeled repeat localized the failure before the edited restore. The corrected fixture preserves the response filter and requires the edited answer to differ.

#### Prompt reuse with a compact bank

A private test of the same server path at `7ba02818` used the matching installed CUDA package, the lossless companion, FP8 KV and a 24 GiB device budget at 32K context capacity. The explicit 6,400-row first cut made space for [both allocations](quantization.md#optional-expert-companion). The server uploaded 17,288,704,000 bytes for all 10,240 experts, with zero host expert slots. The checkpoint used 138,264,576 device bytes and 66,880 host bytes. The total plan admitted 25,763,786,400 device bytes and 1,156,253,008 host bytes, leaving 6,017,376 device bytes beyond reserves.

The 6,417-token prompt changed one digit after the checkpoint. A fresh original request returned `2`, and the fresh and restored edits both returned `3` followed by EOS. The restored request reported 6,400 cached tokens live and at completion. Across the test, three captures and five lookups yielded two hits and 12,800 restored tokens. The server retired all claims before shutdown.

**Space-time framing.** Saving one full cut leaves a 17-token tail to compute for the edit. In this correctness process the ordinary edit took 1,177.338 ms from submission through response and the restored edit took 92.971 ms. These single observations used a primed module cache. An earlier fixture selected an older native package lacking the compact prefill source and failed before admission. The retry kept the test executable unchanged and verified the complete installed package before launch.

#### Prompt reuse with a mapped BF16 head

At 24 GiB and 128K context capacity, the [mapped head placement](quantization.md#mapped-bf16-head-at-24-gib-and-128k) fits the compact bank and a checkpoint with explicit 5,888-row prefill. The local follow-up at `c8e165ce` admitted 25,759,026,848 device bytes and 2,170,709,328 host bytes. This includes 132,366,336 device and 64,832 host bytes for the checkpoint. All 10,240 compact experts and both PLE projections stayed on the GPU. The embedding and output head used mapped memory. There were no host expert slots.

The 5,905-token chat changed one digit in the final 17 tokens. The original question produced `2` and EOS. The fresh and restored edits both produced `3` and EOS. The restore credited 5,888 tokens during generation and at completion. Fresh requests and an independent server scope got no credit. Refusing a preparation and recovering also passed. Three captures and five lookups produced two hits. Shutdown released all tracked claims.

**Space-time framing.** Restoring the first 5,888 rows left only 17 to process. The edited request took 1,213 ms fresh and 216 ms restored in this backend correctness test. These are single observations. The process group, which includes file cache, reached its 22 GiB limit with 55 limit events and no OOM. Minimum free memory on the physical RTX 5090 was 9,149 MiB. The 24 GiB budget is a planner limit.

#### Restoring before another full prefill chunk

A separate compact-bank test on the same server revision admitted a 12,305-token prompt at 25 GiB with 128K context capacity and 6,144-row prefill. The 26,836,258,464-byte device plan included a 135,315,456-byte checkpoint and left 7,287,136 bytes beyond reserves. The 1,154,962,768-byte host plan included 65,856 checkpoint bytes. The 22 GiB process group, which also counted file cache, reached its limit with 275 maximum-limit events and no out-of-memory event.

The original question returned `2` and EOS. Both the fresh and restored edits returned `3` and EOS. The restore credited 6,144 tokens during the request and at completion. A separate cancellation after the resumed full chunk emitted no tokens. Three captures and six lookups yielded three hits and 18,432 restored tokens. Shutdown released every claim.

**Space-time framing.** The fresh edit computed two 6,144-row chunks and a 17-row tail. Restoring the first cut still left one full chunk and the tail. In this correctness run the fresh edit took 2,194.011 ms and the restored edit took 1,149.422 ms. These are single observations. This compact path does not start the native bank's prepared n-gram reads.

#### Native lookahead after a restore

A private observer on the same server revision followed a native request through a 23,825-token prompt. The first 7,936 tokens came from the checkpoint. The next 7,936 triggered a real [prepared n-gram read](#one-span-n-gram-read-lookahead) for the chunk starting at 15,872. The server consumed it, processed the remaining 17 tokens and credited 7,936 reused tokens both live and at completion. The original reply was `2`. Fresh and restored edits both produced `3` and EOS.

On a separate restored edit, the observer requested cancellation after the prepared upload was accepted and before retirement. No tokens were emitted. Each request had a different owner and epoch. Both the ordinary and canceled uploads retired under their own queue markers, and each released its gather buffers. A subsequent request passed the isolation check.

**Space-time framing.** At 28 GiB and 32K context the native plan held all 10,240 experts. The checkpoint cost 155,959,296 device and 73,024 host bytes. Preparing one more chunk used a 58,493,736-byte host allowance including 16,777,216 pinned bytes. The GPU retained at least 6,844 MiB free. This test verified ownership and reuse through a second full chunk. The cancellation observer makes it unsuitable for a speed comparison.

### One-span n-gram read lookahead

The current Flash owner admits each prefill quantum after predecessor retirement. The n-gram ID calculation and file gather run inside the admitted graph. For a mapped-file prefill, a request already owns the next immutable prompt span and the two preceding token IDs. Those inputs determine the next gather without reading or changing device sequence state. The CPU proof prepares one following span after current gather publication. Each part can retire independently, and the actual next quantum can consume the complete loans only after the predecessor commits and the request, partition, and prior-token context match. Cancellation and a failed predecessor drain accepted work without publishing an eligible gather. The proof used the current pure n-gram calculation and distinct planner with synthetic completion. The actual owner advance and retirement hooks passed 28 CPU tests, including refusal of a late preparation from the previous request. The live graph needs a gate for partial readiness to prevent duplicate reads.

A separate file-backed shadow ran the landed FileShard and 32/16 burst path on two 384-output slices from adjacent spans of the accepted 64K archive. The next slice required 368 reads. With an external 4 ms retirement gate and retention off, both early arms had all 49,152 ordered bytes ready before the gate. The two later-starting arms waited 5.311 and 2.146 ms after the gate. The first trial also started before either early arm warmed the sample. All output bytes matched independent positional reads. This is a CPU Vec-loan witness with an imposed retirement schedule. The real publication callbacks now pass 104 focused CPU checks on release before notification, one-shot launch arming, and both already-ready and late-final part completion. They wake the owner without retaining the predecessor's rows. The following serving trials extend this callback proof to the live path.

Across six accepted 64K burst traces, clipping each later gather's measured publication window by its predecessor's whole-quantum wall time bounds the potential overlap at 264.851–515.624 ms, or 3.77–6.98% of request wall. The measurements lack a timestamp for the remainder of the predecessor after its own gather published. The available 128K trace gives only a whole-quantum envelope. A device gain requires measuring these windows on the same binary.

One full next span reserves another 16,777,216 pinned bytes in eight existing loan classes. The existing conservative planner allowance adds 41,648,128 ordinary host bytes, covering the 5,079,040-byte peak ID, address, and index arrays. An owner needs to charge its frame and metadata separately and refuse lookahead without the required pin capacity. Keep previous-span retention off for this first comparison because its snapshot becomes eligible at predecessor retirement. PLE apply and all recurrent and KV updates follow the existing retirement gate.

A subsequent private CPU witness reserved 58,492,848 bytes through startup, including 16,777,216 pinned bytes. Its 108 focused tests covered ordered publication from real burst callbacks using controlled disk completions, two successive exact-slice handoffs through FlashOwner with a fake stepper, and cancellation drain. It carries the same prepared rows into the accepted next graph and makes the extra seat available after the predecessor retires and the next launch accepts those rows. The guarded 64K device pair matched all 128 archived continuation IDs, 64 payload digests and 689,987 physical reads in both arms. The enabled run measured a 32 MiB pinned high-water mark versus 16 MiB off, with unchanged expert placement and zero measured transfers. At all seven handoffs, at least one accepted-read interval overlapped the predecessor graph before its retirement. The longest overlapping part in each span ranged from 31.798 to 62.318 ms. The witnessed host reservation added 58,493,368 bytes. Both arms closed the memory account without a live claim. The audit requests took 7.149 s off and 6.845 s on while hashing every payload.

| Process order | Prefill off → on (s) | Complete request off → on (s) | Request throughput gain |
|---|---:|---:|---:|
| Off, then on | 5.980 → 5.796 | 7.112 → 6.910 | 2.93% |
| On, then off | 6.013 → 5.790 | 7.115 → 6.883 | 3.37% |

Both hash-free orders retained the exact continuation, placement and file-read count. All seven prepared spans had published their last part by graph admission in each enabled run. Summing admission-to-last-publication intervals over the eight spans gave 461.802→57.661 ms in the first order and 458.695→72.954 ms in reverse. These are host publication markers. Complete request time includes the other work and saved 202–232 ms. Keep the candidate on the research branch. Promotion requires request cancellation to reach accepted read refills, loan accounting to follow any outstanding I/O owner, and stale prepared results to be refused after successor admission.

The hardened overlay adds those checks and waits for part settlement before a prepared graph can use the data. Its 113 focused CPU checks cover cancellation, late publication, a retained disk slot and teardown. The hardened 64K device audits reproduced all 128 output IDs, every archived payload digest, 689,987 reads and the same 16 and 32 MiB pinned high-water marks. Accepted file reads again overlapped the preceding graph at all seven handoffs. It reserved an extra 58,493,592 host bytes. Both audits drained and closed their accounts.

| Hardened process order | Prefill off → on (s) | Complete request off → on (s) | Request throughput gain |
|---|---:|---:|---:|
| Off, then on | 5.883 → 5.705 | 6.966 → 6.789 | 2.60% |
| On, then off | 5.881 → 5.735 | 6.974 → 6.808 | 2.45% |

Both runs preserved the archived outputs, FP8 placement and read count. Median complete-request saving was 171.625 ms. The product patch shares startup and graph capability checks, so an older native library or an exhausted host budget keeps the ordinary gather. Its 119 focused CPU checks covered handoff, cancellation, admission and teardown. The reviewed build used the normal request path and reproduced every archived continuation with FP8 KV, 7,936-row automatic chunks, all 10,240 experts and zero transfers.

| README context | Time to first token (s) | Request (s) | Decode (tokens/s) |
|---|---:|---:|---:|
| 4K | 0.437 | 1.386 | 133.76 |
| 32K | 2.988 | 4.070 | 117.34 |
| 64K | 5.711 | 6.808 | 115.79 |
| 128K | 11.506 | 12.048 | 116.03 |

These single-run measurements check the reviewed build across contexts. The longest startup-inclusive guard was 54.101 s, and all four runs returned tracked device memory to baseline.

The measurements preceded the final test and portability changes. The integrated revision `caa3e3ed` has the same tree as `32fb02a8`. The regression tests exercise two successive handoffs, an unsupported tail, cancellation followed by an identical prompt, and release of the previous rows before notifying the owner. Suppressing preparation and notifying the owner before releasing the rows caused all three targeted regressions to fail.

A replay of the hash-free 64K part timestamps found all 14 successor gathers published before predecessor retirement, with minimum headroom of 534.634 and 593.303 ms. The first gather still occupied 51.453 and 87.710 ms from admission to publication. Eliminating that interval entirely would save at most 0.76–1.29% of request time with other work fixed. Process CPU time rose from 37.790 to 41.013 core-seconds in the first order and from 39.740 to 41.094 in reverse. A two-part concurrency cap for prepared gathers has over 398 ms of modeled headroom when the observed issue gaps and part durations are held fixed. That replay excludes storage and scheduler feedback. A CPU transport replay preserved the original first wave and tested two against eight concurrent prepared parts on the next two archived address spans. It used the existing native burst refill, private warmed memory files, and CPU test loans. All arms preserved the ordered bytes and request counts, and the timed arms had zero Busy retries. The two-part arms used a median 131.197 ms more process CPU and 86.774 ms more wall time per span. Keep eight concurrent parts. This result covers the CPU transport fixture.

A guarded 128K observer compared trace-off and trace-on processes at the reviewed read-lookahead revision. Both reproduced all 64 archived IDs, FP8 KV, full expert residency, and the same prefill partition. Request time was 12.121 s with tracing off and 12.135 s with tracing on. In the traced request, host timestamps recorded the start of each read part, transport submission return, the last callback, and publication.

| Prefill start | Rows | Read path | Last part publication relative to admission (ms) |
| ---: | ---: | --- | ---: |
| 0 | 7,936 | Ordinary | +99.047 |
| 7,936 | 7,936 | Prepared | −593.606 |
| 15,872 | 7,936 | Prepared | −608.073 |
| 119,040 | 7,936 | Prepared | −635.106 |
| 126,976 | 1,024 | Ordinary | +16.137 |

At the first span and tail, the earliest and latest part setup times were about 10 ms apart. The last-publishing part spent 86.361 ms from its first accepted submission return to its last on the first span, and 5.512 ms on the tail. The ordinary tail issued 16,384 logical reads. Its exposed publication interval was 0.13% of request time. This comparison covers one process order and five selected spans. The timestamps describe host submission and publication. On the three prepared spans, host upload began 14.583–15.232 ms after admission, long after all eight gather parts had published. The upload joins those publications with the layer-zero predecessor. The trace leaves the predecessor completion time and host scheduling delay unmeasured. The first ordinary gather is the larger remaining exposed read interval in this request.

#### Short first gather

Integration revision `eccc63de` includes the direct path for eligible 2,049–4,096-row FP8 first spans. Each ordered destination uses the loan already owned by the gather. A cancellation drains accepted reads, and the Flash owner tracks the submitted request through retirement. The reviewed branch at `91d7bd7d` passed all seven required checks. The measurements below identify the earlier candidate builds used for performance and parity.

A private 3,964+128 comparison on the reviewed read-lookahead head reused the eight existing 1 MiB loans. The candidate wrote directly into the pinned destination and kept every keyed read, including duplicates, in its original output position. Both arms reproduced all 128 archived IDs, the same placement and quanta, 7,928 reads per part and all eight ordered payload checksums. The audit observed zero pinned dispatches in the ordinary arm and eight in the candidate.

In the instrumented process order, gather publication moved from 112.043 to 48.205 ms after admission. Part setup spread narrowed from 84.985 to 3.629 ms. The ordinary path issues the full list from each part frame. The owned path starts a bounded window and refills it as credits return, so both submission cadence and pageable copies changed.

Both trace-off orders reproduced the archived IDs and exact quanta. Measured device allocations and charged placement matched in both pairs. The observed free memory and unused planner slack were each 64 KiB higher in the pinned processes.

| First arm | Ordinary → pinned TTFT (ms) | Ordinary → pinned request (s) | Request time reduction | Ordinary → pinned decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 504.015 → 432.822 | 1.443 → 1.369 | 5.10% | 135.25 → 135.60 |
| Pinned | 451.997 → 424.340 | 1.399 → 1.358 | 2.94% | 134.16 → 136.09 |

Keep direct-to-pinned reads for the tested candidate. The timing evidence covers the 3,964-row request. Instrumented checks at 2,049 and 4,096 rows matched all 64 outputs from each ordinary control and all eight ordered payload checksums. Both endpoints used eight 1 MiB loans and kept device placement fixed. Each part completed 4,098 or 8,192 logical reads, respectively. Pinned dispatches changed from zero to eight. A separate 4,096-row audit used the actual owner’s eligibility policy with no dispatch override. The candidate completed eight owned parts, and the parent completed eight ordinary parts. All 64 output IDs, ordered payload checksums, and device placement matched. A fresh parent rollback restored all eight ordinary reads and again matched every output, payload checksum, and device allocation. All three processes retired cleanly.

A local 4,096-row candidate at `aa667570` included the merged lookahead path. All eight parts wrote directly to the pinned destination, for 65,536 logical records and 8 MiB of output. The checksums, placement and all 64 IDs matched the ordinary control. All 10,240 expert slots stayed resident with zero request transfers or forced leases. The guard recorded 6,912 MiB minimum free and 44.59 °C peak. This instrumented run checks correctness. The paired request times above are from the earlier 3,964-row build.

#### Remaining n-gram read exposure

In the private 4K pinned audit, 48.205 ms elapsed from admission to publication. Deleting the entire interval would save at most 3.52% of that request. The last part to publish spent 44.837 ms from its first to last accepted submission return. Worker entry to the first return took at most 0.060 ms, and publication to upload took 0.096 ms. The timing leaves little evidence for another setup-only optimization.

Two older full-bank 32K CUDA traces measured 43.520–66.908 ms across the first and tail spans between the preceding layer-zero kernel and the first PLE upload. Those intervals represented 0.94–1.38% of their requests. Each interior span exposed under 8 µs at that boundary. At 128K on the reviewed read-lookahead head, first and tail admission-to-publication intervals together accounted for at most 0.95% of request time. All three sampled prepared successors published at least 593 ms before admission. Historical 32K decode spent 2.401 ms of a 4.742 s request waiting for late n-gram callbacks. The traces use different revisions and boundaries. The 32K host measurements below separate publication from the handoff to upload.

A later private 32K comparison ran the same binary with observation disabled and enabled in separate whole-machine grants. Both runs used 32,612 input tokens, 128 natural outputs, four 7,936-row chunks and an 868-row tail. FP8 KV and all 10,240 resident experts stayed fixed. All 128 output IDs matched with zero expert transfers. The two requests took 4.354 and 4.064 s respectively, including 3.206 and 2.972 s to first token. One run per setting cannot establish the cost of observing the host.

| Observed chunk | Read completions | Admission to final publication (ms) | Predecessor submission to final publication (ms) | Final publication to upload entry (ms) |
| --- | ---: | ---: | ---: | ---: |
| First, 7,936 rows | 105,941 | 56.829 | 29.428 | 51.246 |
| Tail, 868 rows | 13,888 | 9.345 | 3.447 | 0.009 |

The first two timing columns overlap. The last part of each gather published a combined 32.875 ms after the respective predecessor submissions, 0.81% of the observed request. During the next 51.246 ms on the first chunk, all eight parts had already published. Reducing their read time alone would not explain that interval. The markers run on the host and cannot establish how much GPU work overlapped either interval. Keep the current transport.

### Precomputed GDN inverse norms

C8 recurrence occupied 457.18 ms in the grouped trace. A scratch operator precomputed query and key inverse norms for reuse across value columns. Its first supervisor stopped before CUDA initialization on a stale manifest name. The corrected run matched all BF16 output and FP32 recurrent-state bytes at each size. Zeroed inverse norms changed the output as expected.

| Rows | Standard ms | Precompute and consume ms | Time change |
|---:|---:|---:|---:|
| 1 | 0.01330 | 0.02048 | +54.03% |
| 3,964 | 1.79661 | 1.91797 | +6.75% |
| 7,936 | 3.78267 | 4.01973 | +6.27% |
| 16,384 | 7.86176 | 8.68866 | +10.52% |

Reject this implementation. Median CUDA event time increased at every shape when both launches were counted.

### Larger prefill prototype

The product planner applies the 65,535-pair bound to aggregate scratch. Eight experts per token put 8,192 rows one pair over this limit, leaving 7,936 as the largest whole-page choice. A separate prototype checked aggregate bytes independently and retained the 65,535 limit for each expert launch. It reached 16,384 rows after [repairing a boundary mismatch](quantization.md#wide-prompt-boundaries).

| 128,000 + 64 on `56cc69bd` | Maximum rows | Chunks | Prefill tokens/s | TTFT s | Decode tokens/s | Request s |
|---|---:|---:|---:|---:|---:|---:|
| Automatic | 16,384 | 8 | 6,300.42 | 20.316 | 91.44 | 21.005 |
| Capped | 7,936 | 17 | 6,139.89 | 20.847 | 97.05 | 21.496 |

Both FP8 KV arms retained the full bank, reproduced all 64 IDs and had zero measured expert transfers. Cache claims fell from 163,231 to 79,758, and the extra 1,799.02 MiB of planned device memory yielded 2.34% higher request throughput. This earlier pair predates grouped prefill.

**After grouped prefill.** Revision `1920bd4c` passed the two boundary continuations with FP8 KV. The first harness rejected every expert cache hit. At 16,385 tokens the retained singleton actually uses the host route and hits eight published records in each of 40 layers. The corrected test required all 320 hits on that row alone. The 16,401-token case had no hits. Neither moved any experts.

| 128,000 + 64 run order | Maximum rows | Chunks | TTFT s | Decode tokens/s | Request s |
|---|---:|---:|---:|---:|---:|
| Wide first, first arm | 16,384 | 8 | 18.164 | 95.70 | 18.822 |
| Wide first, second arm | 7,936 | 17 | 16.774 | 98.81 | 17.411 |
| Narrow first, first arm | 7,936 | 17 | 17.422 | 97.97 | 18.065 |
| Narrow first, second arm | 16,384 | 8 | 16.583 | 96.70 | 17.234 |

All four arms reproduced the archived 64 output IDs with full residency and zero measured transfers. The wider plan changed throughput by −7.49% and +4.82% respectively, a geometric mean change of −1.53%. The second arm finished sooner in both processes. The wider workspace still used another 1,799.02 MiB, so retain 7,936. Require a repeatable request gain with parallel n-gram reads and full residency before increasing that ceiling.

### Partial bank coverage

With 7,704 slots, rank experts by frequency separately in each layer over the first 192 decode steps and freeze that subset. Score the next 192 steps of the same 3,964 + 385 trace. A layer needs all eight selected experts. A token needs all 40 layers. This offline replay models the fixed subset alone, before any demand fills.

| Fixed per layer | Slots left for fills | Demands covered | Layers fully covered | Tokens fully covered |
|---:|---:|---:|---:|---:|
| 128 | 2,584 | 95.57% | 72.90% | 0/192 |
| 160 | 1,304 | 97.19% | 80.99% | 2/192 |
| 192 | 24 | 98.19% | 86.85% | 6/192 |

Ranking on just 64 steps gave zero fully covered tokens in the remaining 320 at every tested width. Avoid a strategy that restarts the whole token on any miss. Test fallback within a layer, protect slots from eviction until the device finishes reading them and measure remaining host work. The replay gives no speed or quality measurement.

A separate audit of the same archived 4K decode found 13,834 fully ready layer groups out of 15,360. The ledger recovered the identities of 6,914 of 7,704 initial slots. The remaining slot identities and the initial eviction queue state were unavailable. A CPU replay using the current S3-FIFO implementation modeled these slots as evictable placeholders. Its 7,704-slot cold arm produced 1,862 misses versus 2,002 in the archive.

With 10,126 modeled slots, repeating that 4K decode produced no misses and no provably complete layers. Filling 96 records made six complete layers eligible and removed 2,304 modeled host dependencies. Spending 2,256 records on eager fills in the cold control made 35 layers eligible and caused 462 evictions during decode. These are offline 4K cases. The separate 32K native repeat recorded no request-time expert transfers and still decoded at 26.93 tokens/s. Its cache counters do not identify complete layers.

A private CPU control accepted only complete layers with all 256 records retired and protected each pinned slot from disjoint misses until its reader fence. The current device graph selects a route for the entire quantum. A mixed graph needs per-layer selection and independent status handling. Partial layers continue through the ordinary host route. A live 32K inventory then sampled the actual owner after both terminal requests. Both inventories were quiescent and identical. They found 10,012 ready records, 228 missing logical records and 114 free physical slots. Every layer had at least one hole, so a complete-layer route would admit zero layers at that boundary without additional fills. The second request had 116,355 cache hits and zero transfers. Both requests matched all 128 archived IDs.

The cheapest complete-layer sets follow directly from the measured hole counts. Ties use layer order. Record fills and the possible device layer visits are planning counts.

| Layers completed | Additional records | Free slots left | Decode layer visits eligible over 127 steps |
| ---: | ---: | ---: | ---: |
| 15 | 30 | 84 | 1,905 |
| 20 | 52 | 62 | 2,540 |
| 27 | 92 | 22 | 3,429 |
| 30 | 112 | 2 | 3,810 |

The 20-layer option would read 92,225,536 bytes and leave 62 free slots without evicting a resident record on this fixture. The largest set leaves two free slots. A private CPU gate used the live logical IDs with simulated physical slots, fills and reader markers. It reproduced the mixed node plan for one and 20 selected layers. Host route completions fell from 40 to 39 or 20 per singleton in the simulated plan. A host build of the checked route accepted 21 selected-layer descriptors and refused 147 malformed cases. A layer-one-only mask checked that status initialization must precede the first selected layer. Nine Rust controls checked completeness, slot ownership, wire layout, cancellation and retention through the covering reader marker. Live cache fill, publication and CUDA dispatch remain separate checks before timing a mixed graph.

A second offline replay started at that same measured 32K cache boundary. It applied retained coding verifier routes and archived 4K singleton routes with both prefills excluded. After filling the cheapest 20 layers, the first 128 retained coding rows reached 16 initially absent dynamic records. Across 894 retained and singleton rows in the two traces, they reached 54 distinct missing records with 62 slots free. At 29 pinned layers, the first 128 coding rows reached 15 initially absent dynamic records with nine slots free. Loading each distinct record requires at least six evictions in that model. Across both traces the modeled lower bound rises to 34 evictions. The 20-layer case provides a miss-path fixture. The 29-layer case provides a separate eviction and reader-retirement stress fixture.

#### Pinning complete layers and batching claims

The one-layer live native control matched both 128-output continuations with zero warm transfers. The first hybrid process refused its slot identity check before publishing the table and released all tracked device allocations. The check assumed that cache slot ordinals equal physical arena offsets. The allocator maps cache ordinals through its leased pool indices. The corrected owner checks the pinned key and generation before resolving the physical slot through its live pool lease. Seventy-three focused Rust tests passed, including reordered pool slots and a stale lease after same-key refill.

The corrected one-layer run filled one 1,773,568-byte record and held all 256 leases through the last selected reader. Both 128-output continuations matched the archive. All 127 device route checks passed, the warm request made zero expert transfers, and host hits fell by 1,016 as expected. Cleanup returned tracked allocations to zero.

The 20-layer successor fills 52 records, pins 5,120 slots and leaves 62 free. A deterministic CPU check requested 63 absent keys on unselected layers. It forced one eviction while preserving every parked generation and reader fence.

A live 20-layer run matched both 128-output continuations and checked 2,540 selected layer steps. It filled exactly 52 records and retained all 5,120 leases until the final reader retired. The warm request used 96,035 host hits with zero transfers, and cleanup freed all tracked allocations. Fill and pin took 127 ms and 3.237 s. The shared-GPU receipt establishes parity and retirement.

The two matched whole-machine orders used the same binary and kept both exact continuations with zero warm expert transfers. The matched timing fixture used greedy sampling with an unrestricted constraint, which selects the host score path. A separate driver on the same batched engine selected unconstrained device argmax. It matched both 128-output continuations, passed all 2,540 mixed-layer checks, moved zero experts during the warm request, and confirmed the final reader and all 5,120 leases at teardown. This run qualifies parity for these requests. It used shared GPU admission and is outside the whole-machine timing comparison.

Warm decode for off, parked and hybrid was 25.18, 24.49 and 41.12 tokens/s in the forward order and 26.35, 26.36 and 40.82 in reverse. The warm hybrid request saved 2.003 and 1.666 s against off. Serial activation added 4.017 and 3.947 s between requests. Startup through cleanup took 61.372 / 62.984 / 61.014 s in the first order and 59.018 / 62.542 / 63.122 s in reverse for off, parked and hybrid respectively.

The sealed pin loop makes 5,068 single-key owner calls and waits after each. A type-checked batched candidate uses the existing eight-key API in 20 windows, reducing that to 634 owner messages and 20 caller waits. CPU controls with simulated callback delivery preserved all 5,120 leases and their final reader fences across an eviction and verified cleanup after injected refusals.

The optimized candidate passed 75 focused Rust tests and five receipt checks. Both whole-machine runs held all 5,120 leases through confirmed final retirement and matched both 128-output continuations. Pinning fell from 3.833–3.884 s in the serial hybrid orders to 23.342–27.465 ms. Claim callbacks took 21.699–23.792 ms and final inventory took 1.644–3.673 ms.

Activation gaps fell to 145.927–151.587 ms. Warm requests took 8.902–8.922 s at 40.18–40.62 tokens/s and moved zero expert records. Time from readiness through cleanup was 22.178–22.951 s, versus 23.953–24.186 s with routing off and 26.045–26.217 s with serial hybrid activation. Process startup varied across these builds. Keep batched activation for this fixture.

A held-out run followed canonical activation with a separate 512-token coding prompt and 512 natural outputs. The ordinary and parked arms each matched all 512 archived outputs. At the owner’s committed prefill boundary, the ordinary arm recorded 19 prefill misses and 42 decode misses. The parked arm recorded 13 and 39 respectively and retired the same 5,120 pins. Both accounted for every corresponding transfer and carried zero evictions. The same-binary hybrid arm matched all 512 outputs, also recording 13 prefill and 39 genuine unselected decode misses. It verified 10,220 selected layer steps across the 511 mixed decode quanta, returned all 5,120 leases after the final reader, and released all tracked allocations. This extends the parity result to a request with measured dynamic misses at the tested profile.

#### Activating a plan for a coding request

A private CPU gate selected layers from the retired owner's logical inventory using explicit fill, pin and free-slot limits. It recovered the 20-layer, 52-fill plan from the canonical inventory without a fixed layer mask. The replay reconstructed physical slot order and generations. At 20 GiB the archive establishes only that all 7,704 slots were occupied. A synthetic spread of those records could not fill a layer when no slot was free. A later [owner query at 20 GiB](#complete-layers-at-20-gib) checked the actual logical keys after two requests.

In the same mutable shard turn, the gate checks the current free-list head and owner and slot identities before reserving a fill. Twelve new controls and 15 existing shard tests passed. They covered ordinary demand taking the last free slot, stale ownership, cancellation after partial progress and a submitted copy awaiting retirement. One 20-layer plan used 162,928 bytes of host vector payload before transient allocations.

A private CPU integration then drove the actual owner inbox, store CRC, copy submission and retirement, and ready claims with deterministic fake file and device backends. It reproduced 52 fills, 5,068 ready hits and zero evictions, leaving 62 free slots. All 5,120 unpublished leases drained on close. Forty-three tests covered cancellation, stale receipts, queue refusal, quarantine and lost copy retirement. A lost copy retirement poisoned the cache and kept its destination out of reuse. The caller-side gate passed with 4,490,864 host bytes and refused one byte less.

A linked private engine extended the startup host allowance to 4,572,784 bytes including the mapped pairs and pinned memory. It binds the dynamically selected mask and mapped table to a retained owner epoch, then confirms descriptor upload on the owner lane before exposure. Separate retirement on the compute reader lane gates pin release. Fifty CPU lifecycle controls and five modeled receipt controls passed, covering delayed or failed publication, close racing admission and uncertain reader ownership. The private graph accepts only the prebuilt 20-layer mask.

The live ordinary control matched all 512 coding IDs with 42 decode misses. The same-binary parked arm matched all 512 with 39 decode misses. It filled 52 records and confirmed publication of all 5,120 mapped pins on the owner lane. That arm retained host routing. The live mixed-graph arm reproduced all 512 coding IDs and the 39 decode misses with the same 52 fills and 5,120 mapped pins. It checked all 10,220 selected layer steps across 511 decode quanta, confirmed the final reader for all pins and released every tracked allocation. The guard completed in 69.868 s. That first run shared the GPU.

A later exclusive host-score comparison used the same binary and 24 GiB placement in fresh processes, in off, hybrid, hybrid, off order. All four arms matched all 512 archived coding outputs. Ordinary decode ran at 26.23 and 26.38 tokens/s. Hybrid ran at 41.82 and 41.67 tokens/s. The canonical-terminal to coding-terminal interval fell from 19.807 to 12.649 s in the first comparison and 19.688 to 12.701 s in the reverse order, including 109–111 ms of activation. The explicit 52 promotion records were charged separately. Coding transfers fell from 61 to 52, and decode transfers from 42 to 39. Time through cleanup fell by 8.493 and 10.435 s, which also includes startup variation. Keep the fixed hybrid candidate for this placement.

A separate device-scored off and hybrid comparison matched all 512 coding output IDs and the expected retirement and placement checks. Decode misses again fell from 42 to 39. These shared-GPU trials qualify scoring parity. The measured speed comparison uses the separate exclusive host-score runs.

#### Replanning after coding

A subsequent private Rust build type-checked the graph and owner binding with warnings denied. Fifty-four CPU controls exercised its one-shot lifetime around two real logical inventories with simulated copies and retirement. The canonical inventory selected mask `0x804a15e5ff`, required 52 fills and left 62 slots free. After an ordinary coding request, the new inventory selected mask `0xc885f5ff`, required 37 fills and left 16 slots free. Each plan constructed 553 nodes with 20 host completions. Empty selection, insufficient reserves and insufficient fill budgets refused before traffic. Stale epochs refused reads and replacement.

The same-binary ordinary device control matched all 768 archived token IDs across three requests and captured every BF16 score row for the graph comparisons. It completed the guard in 79.899 s and recorded at least 7,660 MiB free. The coding request also matched its independent 512-row score archive. The first parked arm constructed and installed the canonical 553-node graph, published the 20-layer descriptor table after its owner upload marker, and drained the graph once at shutdown. It filled 52 records, held the 5,120 selected keys and left 62 slots free. It matched all 640 ordinary score rows across the first two prompts. The 72.743 s guard sampled at least 7,660 MiB free.

A separate live hybrid arm used the same newly constructed graph for decode. It matched all 640 ordinary score rows, checked all 10,220 selected layer steps, and drained once after confirming the reader. The coding request moved 13 records in prefill and 39 during decode. The 73.066 s shared-GPU guard sampled at least 7,660 MiB free.

Two more live processes waited until the coding request retired before selecting a graph. Both selected the distinct mask `0xc885f5ff`, filled 37 records and left 16 slots free. Both matched all 768 output IDs and BF16 score rows across the three archived requests. In the hybrid arm, every one of the 127 follow-up decode quanta passed the 20 selected-layer checks. The final reader covered all 5,120 pins before the single graph drain. The follow-up required one decode transfer and zero prefill transfers in each post-coding arm. The hybrid guard completed in 81.814 s with 7,589 MiB minimum sampled free.

The shared-GPU follow-up took 6.019 s off and 5.107 s hybrid, while the preceding two requests together took about 3.39 s longer in the hybrid process before activation. Both same-binary exclusive orders at 24 GiB matched all 768 IDs and BF16 score rows. They used unrestricted host scoring. The 4K follow-up had one decode transfer in every arm.

| Exclusive order | Off decode | Hybrid decode | Off coding completion to follow-up completion | Hybrid coding completion to follow-up completion |
| --- | ---: | ---: | ---: | ---: |
| Off first | 26.05 tokens/s | 40.38 tokens/s | 5.566 s | 3.971 s |
| Hybrid first | 26.14 tokens/s | 40.05 tokens/s | 5.581 s | 4.005 s |

The follow-up timing includes activation. Across all three requests, hybrid saved 1.534 and 2.572 s from the first request's start. Including runtime startup and cleanup, hybrid saved 5.164 s in the first order and took 2.397 s longer in reverse. Keep inventory-derived activation for the measured follow-up. A separate same-binary comparison selected unconstrained device argmax throughout the same three-request sequence. Both runs matched all 768 output IDs and their expected inventories, with zero host score rows. After coding, the hybrid run filled 37 records, retained 5,120 pins and checked all 2,540 selected layer steps. The graph drained after its final reader and both owners cleaned up. Each follow-up had one decode transfer. These runs used shared GPU admission and verified IDs and ownership. The device selection path returns IDs without copying full score rows.

Two whole-machine comparisons used the same executable and a fresh local cache in each of four processes. Each served a 32,612 + 128 request, a 512 + 512 coding request and a 3,964 + 128 follow-up, all with 4,096-row prefill, FP8 KV and the 24 GiB device cap. Each hybrid process activated the same 20-layer plan after coding. The 37 fills added 65,622,016 bytes of traffic. All four processes matched all 768 IDs, copied zero host score rows, and needed one further expert transfer during the last request. The device selected greedy IDs directly. Full score equality was checked separately in the host-score trials above.

| Device selection order | Follow-up decode (tokens/s) | From coding completion to follow-up completion (s) | Three requests including gaps (s) | Startup through cleanup (s) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary first, ordinary → hybrid | 26.23 → 39.13 | 5.610 → 4.083 | 39.214 → 38.174 | 76.214 → 74.798 |
| Hybrid first, ordinary → hybrid | 25.91 → 40.70 | 5.667 → 3.905 | 39.417 → 36.619 | 78.717 → 72.321 |

From coding completion through the last response, the hybrid saved 1.528 and 1.762 s after charging activation. Decode throughput improved by 49.2% and 57.0%. Startup varied by 3.592 s in the second pair before either process could activate the plan, so use the follow-up intervals for the effect of routing. Both comparisons used the same three requests and the same post-coding inventory.

The gain has a first-token cost. Measuring from the end of coding includes the inventory scan, fills and graph activation. The gap before admitting the follow-up grew by 71.84 and 76.11 ms. From the same starting point, the hybrid delivered its first token 68.94 and 18.44 ms later. It then shortened each of the 127 matched decode intervals in both orders.

| Process order | First output from which hybrid stayed ahead | Time saved at output 8 (ms) | At output 32 (ms) | At output 128 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary first | 8 | 14.35 | 318.29 | 1,527.93 |
| Hybrid first | 2 | 86.36 | 449.18 | 1,761.66 |

In the second order, faster prefill offset much of the activation cost. Holding admission-to-first-token time equal and keeping the measured gaps and decode intervals would move the two crossover points to outputs 8 and 6. These are prefix times within the 128-output runs. A policy for short requests would need to account for unknown reply length and earlier stops.

The post-coding inventory has 16 free slots and 130 missing keys outside the 20 pinned layers. A replay counted distinct missing keys independently for each available route trace. It found zero on the 510 captured coding rows, one on the first 127 follow-up rows, three over the longer 384-row trace, one on 46 retained technical rows and two on a separate 33-row prefill. The first 127 rows explain the single live transfer. The other traces are offline comparisons with the same starting inventory. A trace needs at least 17 distinct missing keys to force an eviction solely from this starting capacity. None of the five establishes behavior under that pressure.

#### Longer technical follow-up

The first two requests and the 24 GiB placement stayed fixed. The third request used a 512-token technical prompt and generated 512 tokens with device argmax. Its first 479 input IDs matched the opening 32K prompt. It shared only 16 leading IDs with the immediately preceding coding prompt. Prompt checkpoints were off. This changes the continuation and length while retaining substantial input overlap with the first request.

| Ordinary → hybrid, 20 layers | Ordinary first | Hybrid first |
| --- | ---: | ---: |
| Decode (tokens/s) | 27.28 → 40.65 | 27.29 → 42.57 |
| Coding completion to first output (s) | 0.312 → 0.392 | 0.317 → 0.387 |
| Coding completion to technical completion (s) | 19.044 → 12.964 | 19.041 → 12.393 |
| All three requests with gaps (s) | 51.836 → 45.716 | 51.738 → 45.126 |
| Startup through cleanup (s) | 84.892 → 79.963 | 94.176 → 80.775 |

All four processes matched the 1,152 reference IDs without reading full score rows back to the host. Hybrid activation filled 37 records in the same 20-layer plan and took 77.51 and 80.80 ms. The first output arrived 80.50 and 69.78 ms later. Hybrid led continuously from outputs seven and six, saving 6.080 and 6.648 s by completion. The larger process difference in the second order includes variation before the first request.

Each run transferred five records during the last decode and none during the last prefill. None of those five was among the 37 optional fills. Hybrid spent 65,622,016 bytes on fills to keep 5,120 experts pinned, including the ones that never ran in this request. Both hybrid runs retained 11 free slots and confirmed all pins at the final reader after 511 decode steps. Neither exercised eviction.

**Space-time framing.** Completing whole layers moves 20 routing decisions per step onto the GPU. Activation pays for fills and graph installation before the first output. The technical continuation recovered that cost early in both orders. The same prompt in reverse order still shares 479 tokens with the opener.

#### Coverage after the technical response

A CPU replay ranked the end-of-request inventories by missing record count, then layer index. Both ordinary technical runs ended with one complete layer and 48 free slots. Completing 18 layers would use 31 fills, leaving 17 slots. Completing 20 would use 37 fills, leaving 11 slots and changing one selected layer relative to the post-coding plan. Both hybrid runs instead ended with all 20 selected layers present and 11 slots free.

The free-slot allowance for new fills and the capacity needed for ordinary misses are separate decisions. A policy that never spends the last 16 free slots on fills could use the 20 already complete layers without another fill. It would still need enough evictable unpinned records for mandatory misses. This replay estimates coverage only. A later request needs fresh leases, checked slot generations and confirmation of its own final reader.

#### A follow-up with little prompt overlap

A 40-token lighthouse story prompt shared just 16 leading IDs with the 32K opening request and 18 with the coding request. Every run generated 512 tokens for the story. All 1,152 output IDs across the three requests matched their references with device argmax. Both orders used the same 20-layer hybrid at 24 GiB.

| Ordinary → hybrid | Ordinary first | Hybrid first |
| --- | ---: | ---: |
| First output after coding (s) | 0.179 → 0.245 | 0.168 → 0.255 |
| Completion after coding (s) | 19.129 → 12.168 | 18.477 → 12.888 |
| Decode (tokens/s) | 26.97 → 42.86 | 27.91 → 40.45 |
| All three requests with gaps (s) | 52.170 → 44.551 | 50.788 → 44.888 |
| Startup through cleanup (s) | 87.841 → 82.642 | 89.332 → 80.221 |

Hybrid delivered its first output 66.10 and 86.83 ms later, led from outputs six and eight and saved 6.961 and 5.590 s through request completion. Both orders gave the same load counts. Ordinary needed six expert loads during story prefill and eight during decode. Hybrid needed five in each phase after activation.

**Space-time framing.** Activation loaded 37 records before the story. Only four of those records appeared among the 14 additional demands of the ordinary control. Hybrid then fetched ten more records, leaving six free slots and 5,120 records pinned. Neither arm evicted anything. The speedup came with 33 extra loads while the GPU handled route decisions for 20 layers on each of 511 decode steps. After the story, the same 20 layers were complete. Their availability for a later request still depends on fresh checks and leases.

A separate pressure check repeated the three requests with 10,110 device slots. All 1,152 output IDs matched. The first two requests and the 37 activation fills left zero slots free. The ten missing keys from the larger hybrid run now required ten replacements, five in prefill and five in decode. All ten victims were unpinned, each at a distinct slot that advanced from generation one to two. No displaced key was needed again. The live set obtained by applying those replacements exactly reproduced the final inventory.

The final reader check confirmed the same 5,120 pinned keys, slots, generations and addresses after 511 decode steps. This check did not stress successive replacements of the same physical slot. The extra recording excludes the run from timing comparisons.

#### How much can a fill budget buy?

The four 24 GiB device-argmax runs recorded identical layer inventories after the 32K request and again after coding. An offline replay ranked layers by missing records, breaking ties by layer number. It chose at most 20 layers and filled only free slots. The earlier inventory started with 114 free slots and the later one with 53.

| Maximum fills | Layers after 32K | Fills used | Free slots left | Layers after coding | Fills used | Free slots left |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 114 | 1 | 0 | 53 |
| 8 | 6 | 7 | 107 | 7 | 8 | 45 |
| 16 | 10 | 15 | 99 | 11 | 16 | 37 |
| 24 | 13 | 24 | 90 | 15 | 24 | 29 |
| 37 | 16 | 34 | 80 | 20 | 37 | 16 |
| 52 | 20 | 52 | 62 | 20 | 37 | 16 |

Only 17 of the two 20-layer selections overlapped. Reusing the earlier layer list on the later inventory would require 43 fills instead of 37 and leave ten free slots. Applying the later list to the earlier inventory would require 64 fills instead of 52. At a fixed layer count, choosing from the current inventory reduces activation traffic. The replay ranks feasible layer counts. The timing results above cover the 20-layer plans.

#### How many slots remain after three follow-ups?

The 12 ordinary and hybrid processes for the 4K, technical and story follow-ups reached the same 10,073-key inventory after coding. No arm evicted a record at 10,126 slots. The new keys in each ordinary run therefore give the full set of missing records for its follow-up. Each hybrid inventory matched the union of that set, the post-coding inventory and the 37 activation fills.

The 4K follow-up needed one new key. The technical request needed five, including that one. The story needed 14 others. Four of the 19 distinct keys were among the 37 fills. A CPU replay tried all six request orders, retaining the loaded records and ranking the layers again at each boundary. It allowed new fills only while leaving 16 free slots, with up to 20 complete layers.

| Slots left untouched by new fills | Complete layers per turn | Activation fills across three turns | Free slots after all demands |
| ---: | ---: | ---: | ---: |
| 16 | 20 | 37 | 1 |
| 17 | 19 | 34 | 4 |
| 20 | 18 | 31 | 6 |
| 32 | 13 | 20 | 16 |

All orders produced the same counts. With 20 layers the replay chose the same layers at every boundary, with no more fills after the first turn. This assumes identical routes for each independent request. The 12 source processes each executed only one follow-up. A [separate live sequence](#three-successive-partial-routing-requests) checked repeated retirement with shorter replies.

**Space-time framing.** Even with advance knowledge, retaining the original inventory and all 19 demanded records leaves 34 slots. Summing the 20 smallest remaining layer deficits requires 33 of those slots. Changing the layer choices alone cannot make more than one spare slot available at that coverage. Keeping 16 slots free after these demands allows at most 13 complete layers, since 14 would need 19 more records. A policy can instead let ordinary misses use the space and reserve enough unpinned records for replacement.

#### Three successive partial-routing requests

A separate private build served all five requests in one process. The 32,612 + 128 retrieval and 512 + 512 coding requests established the same 10,073-record inventory on both paths. They were followed by 3,964-token, 512-token technical and 40-token story prompts with **128 outputs each**. The last two replies were shorter than the 512-output traces in the replay above. Each request began with an empty prompt cache. All 1,024 output IDs matched in both processes.

The partial path kept one graph and one routing table. It bound the same 20 layers from the live cache at each quiet boundary. The first binding used 37 fills and left 16 free slots. Subsequent bindings required the complete layer set to be ready already. They loaded no extra experts. Each binding protected 5,120 records until all 127 decode readers had retired. The next binding checked current slot addresses and generations again. The final graph drain and both process cleanups released their resources.

| Follow-up | Ordinary free slots after | Partial free slots after | Ordinary to first token / completion (s) | Partial to first token / completion (s) | Ordinary / partial decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,964 tokens | 52 | 15 | 0.719 / 5.505 | 0.800 / 3.844 | 26.54 / 41.73 |
| Technical | 50 | 13 | 0.317 / 4.997 | 0.333 / 3.308 | 27.14 / 42.70 |
| Story | 40 | 5 | 0.175 / 4.921 | 0.184 / 3.176 | 26.76 / 42.46 |

The clocks start at completion of the preceding request and include inventory checks, binding and publication. Completion includes request retirement. The three follow-ups took 15.423 s and 10.328 s in the ordinary and partial processes respectively. These are diagnostics from one run of each path. Neither process evicted any record. This run does not test changing the layer set or replacing a protected record.

**Space-time framing.** The 24 GiB plan used 10,126 slots. The private path charged 909,568 device bytes for the routing table and module, plus 4,572,784 host bytes including 123,392 pinned. It reused the storage but issued a new binding after each prior reader group drained. The four measured phases of admission, binding, graph setup and publication totaled 77.845, 10.054 and 9.922 ms. This concentrated the extra time before the first token and reduced host work on the remaining 127 steps. The 16-slot reserve limited optional fills. Demand reads could consume the remaining space.

#### Forced eviction under partial routing

Space-time framing — Shrink the ordinary cache by 16 records while holding the workload and the 20 pinned layers fixed. This tests whether a demand fill can reuse a slot without overwriting a live device address.

A private device-argmax run at 25,741,426,688 bytes admitted 10,110 slots. The first two requests occupied 10,073 slots without eviction. Filling the remaining 37 records for the post-coding plan left 5,120 pinned records, 4,990 unpinned records and no free slot. The 3,964-token follow-up prefill needed no additional records.

One decode miss replaced layer 19 expert 151 with layer 38 expert 60 in slot 9,753. The slot had no pin and its generation advanced from 1 to 2. Independent before-and-after inventory checks found exactly those two key changes. All 768 output IDs matched the ordinary reference. The probe confirmed the pinned mappings through the final reader after 127 decode intervals, drained the graph and released all tracked device memory.

The first attempt used a private kernel compiled for 10,126 slots and stopped before the follow-up completed. The result above used a rebuilt 10,110-slot kernel with its loaded image checked. The [story prompt](#a-follow-up-with-little-prompt-overlap) separately tested ten replacements across different slots. Keep this run out of the 24 GiB speed comparison.

A CPU replay retained the same logical inventory and made only the observed victim slot eligible for reuse. Six synthetic replacements alternated the displaced and incoming keys through generation 8. They added 10,641,408 hypothetical transfer bytes. The replay rejected reuse with a copy or reader pending and kept all pins through cancellation until the exact reader fence arrived. The remaining physical slot numbers and eviction queues were unavailable, so this checks the ownership model only. It cannot predict the cache's next victim.

#### Reusing a formerly pinned slot

A deterministic CPU test exercised the private cache owner and graph registration with fake copy and worker completions. It started at zero free slots. An ordinary eviction while the first binding was live preserved all 5,120 pinned locations and generations.

After the last reader returned its leases, an ordinary miss for key 4,926 displaced formerly pinned key 6 from slot 10,073. The generation advanced from 1 to 2. Reusing the layer set without new fills declined before submitting a copy. A subsequent ordinary read restored key 6 in the same slot at generation 3. The existing graph accepted the replacement binding. Neither an old binding nor an earlier completion on the same queue and lane could release its pins. The matching final completion returned all of them. There were three evictions and no forced returns.

The new control and 60 prior tests passed. Removing the exact completion check allowed premature release. Removing the complete-layer check changed the early refusal to a later inventory mismatch. Both mutations failed the test.

**Space-time framing.** The table allocation can outlive a request. Its mappings are valid only while the current leases protect them. Slot reuse therefore needs fresh validation at the quiet boundary even when the old and new addresses match. This is a CPU test of the owner path. The [device pressure tests](#forced-eviction-under-partial-routing) replaced distinct unpinned slots, and the [three successive device bindings](#three-successive-partial-routing-requests) saw no evictions.

#### Limits of the 20-layer plan

The measured 20-layer plan protected 5,120 experts. Its timing runs left 5,006 ordinary slots, and its eviction test left 4,990. Neither ordinary allowance has been validated as a minimum. Holding either allowance fixed gives the same upper bounds below. Each layer needs all 256 records.

| Device / context | Measured workload | Device slots | Cumulative uploads | Evictions | Free slots at the end | Upper bound on pinned layers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 20 GiB / 32K | Two 3,964 + 128 requests | 7,704 | 15,523 | 7,819 | 0 | 10 |
| 24 GiB / 128K | 128,000 + 64 | 9,487 | 29,249 | 19,762 | 0 | 17 |
| 24 GiB / 128K | 128,000 + 512 | 9,487 | 29,352 | 19,865 | 0 | 17 |

Each ordinary native cache started empty. Every upload succeeded and each eviction removed one resident record. Subtracting evictions from uploads gives the occupied slots. At 20 GiB the [16 and 18 GiB host plans](#demand-filled-banks-at-16-and-18-gib) agreed on these counts. The first request already filled the cache. These counters alone cannot identify which layers were complete.

**Space-time framing.** With no free slots, the 37 additional fills used after coding would displace ordinary records. Even the [largest planned native bank at 24 GiB / 128K](quantization.md#full-native-decode-with-a-narrower-prefill) has 10,003 slots, enough for at most 19 complete layers with either ordinary allowance. A smaller graph or a reduced allowance would need its own eviction and latency checks. The measured 20-layer gain applies to the 24 GiB / 32K placement.

##### Complete layers at 20 GiB

**No layer was complete after either request.** A private observer at `8edaa2a3` queried the cache owner after each 3,964 + 128 request retired, with a 20 GiB device limit, 18 GiB host limit, 32K context and 4,096-row prefill. It neither pinned nor filled records. At both boundaries all 7,704 slots were ready, none were free and no reads, readers, writes or leases were outstanding. Each of the 40 layers was missing between 10 and 162 of its 256 experts.

| Request | Uploads during request | Evictions during request | Ready keys at end | Complete layers |
| --- | ---: | ---: | ---: | ---: |
| First | 10,704 | 3,000 | 7,704 | 0 |
| Same prompt again | 4,819 | 4,819 | 7,704 | 0 |

Both requests reproduced the archived 128 IDs, one 3,964-row prefill and 127 singleton decodes. The cumulative counts agreed with the [earlier host-cache run](#demand-filled-banks-at-16-and-18-gib). Exactly 7,700 logical keys were present at both boundaries. Layer 15 had four different experts on the second snapshot. Thus the same per-layer counts can hide a different set of resident experts. The snapshots cannot recover the identities in the earlier run or show whether a given key stayed resident between observations.

The first launcher refused the run when the module cache grew from 12 to 22 entries after a path change. All ten additions matched earlier compiled images byte for byte after the key-dependent checksum. The repeat held all 22 filenames and hashes fixed and checked GPU identity before and after. Only the repeat qualified. There is no timing comparison.

**Space-time framing.** Even layer 30, the closest to complete, would need ten fills and ten evictions at this boundary. Summing the smallest deficits gives a lower bound of 49 fills for four layers, 145 for ten and 387 for twenty. Ten layers would move at least 245.25 MiB of expert records. With no free slot, a policy that preserves every ordinary record must stay on the host routing path.

#### Full native routing on the same three requests

At 24 GiB / 32K, try 3,072 prefill rows before adding partial routing. The native bank then held all 10,240 experts and routed all 40 layers on device. The [20-layer hybrid](#a-follow-up-with-little-prompt-overlap) beat ordinary routing with prefill fixed at 4,096 rows. Changing the prefill width gave a faster option on the same hardware with the original model file.

All five observations used the same three greedy requests in order. Retrieval used 32,612 input tokens and 128 outputs, coding used 512 and 512, and the story used 40 and 512. All 1,152 generated IDs matched with FP8 KV, the BF16 head and device argmax. No request received credit for a cached prefix. The two partial configurations ran twice in opposite order. Full native ran once, separately.

| Measurement | Ordinary partial, 4,096 rows | Hybrid, 4,096 rows | Full native, 3,072 rows |
| --- | ---: | ---: | ---: |
| Model ready (s) | 35.559–38.429 | 35.211–37.978 | 40.513 |
| First retrieval output from startup (s) | 44.564–46.575 | 43.349–46.797 | 48.760 |
| Coding request duration (s) | 19.220–19.344 | 18.907–19.021 | 4.595 |
| Coding completion to first story output (s) | 0.168–0.179 | 0.245–0.255 | 0.195 |
| Coding completion to story completion (s) | 18.477–19.129 | 12.168–12.888 | 4.350 |
| Story decode (tokens/s) | 26.97–27.91 | 40.45–42.86 | 123.01 |
| All requests including gaps (s) | 50.788–52.170 | 44.551–44.888 | 18.264 |
| Startup through cleanup (s) | 87.841–89.332 | 80.221–82.642 | 58.900 |

**Space-time framing.** Narrower prefill split retrieval into eleven chunks instead of eight. It made room for the final 114 expert records. Startup loaded 18,161,336,320 expert bytes. There were no later expert loads or evictions. Full native delivered the first retrieval output last, then finished the sequence 21.32–23.74 s sooner than hybrid. Hybrid activated only after coding. Both partial arms paid for host routing on the first two requests.

The private measurement harness initially refused all static banks before load. The corrected control allowed this precise full placement, counted the private 909,568-byte allowance against capacity and skipped its unused allocations. It used a separate link of the archived engine with the same kernels, request driver and clock definitions. The result supports full residency for this workload. It leaves open whether partial routing helps when narrower prefill cannot fit the whole bank.

### What changes for MTP

With recorded proposals supplied for free, the older host-routed verifier reached 37.87 tokens/s on its short fixture. Its earlier 33.75 tokens/s live result beat the old ordinary route. The final resident 4K run reached 133.40 tokens/s with ordinary decode. The fixtures differ, so compare the two routes on identical inputs before estimating a speedup. Measure paired device verification with free proposals and rejection repair first. Proceed to a live draft only if that leaves enough time to win after paying draft and bridge costs.

## What ordinary decode says about verification

The replay covered 122,880 demands in 384 consecutive decode steps of the saved 3,964+385 trace. Each row had exactly eight distinct experts in each of 40 layers. A key includes its layer. All contiguous windows contribute, including overlapping ones. No new inference ran.

| Rows | Windows | Mean unique records | Unique records per row | Repeated demands | Committed rows to break even on expert bytes alone |
|---:|---:|---:|---:|---:|---:|
| 1 | 384 | 320.0 | 320.0 | 0% | 1.00 |
| 2 | 383 | 519.0 | 259.5 | 18.9% | 1.62 |
| 3 | 382 | 690.5 | 230.2 | 28.1% | 2.16 |
| 4 | 381 | 840.2 | 210.1 | 34.4% | 2.63 |
| 5 | 380 | 974.0 | 194.8 | 39.1% | 3.04 |
| 8 | 377 | 1,315.4 | 164.4 | 48.6% | 4.11 |

For two rows with one guaranteed commit, the ideal break-even acceptance is 519/320 − 1, or about 62.2%. Independent uniform choices predict 630 records per pair. The actual pair range was 412–615. The separate live fixture accepted 214/296 proposals, about 72.3%. These are different prompts. Do not combine them into a speed prediction. A shared record can still be read twice, and rejected proposals can visit different experts.

Follow [Routing the Speculation](https://arxiv.org/abs/2612.32635). Record per-attempt unique expert bytes, grouped tile count, accepted prefix, draft time, verifier time, repair and terminal handling. Optimize total committed tokens divided by total time. Fit on actual speculative traces and check held-out code, reasoning and tool turns. [The direct Qwen4 H100 study](https://arxiv.org/abs/2612.17856) found no benefit for three over two draft tokens in its tested cells. Check the December 7 draft revision separately from the target. Try a draft-only low-bit head before altering the target distribution. For sampled inference retain the actual proposal probabilities and exact target correction. Never reuse rejected state as committed history.

[DASH](https://arxiv.org/abs/2612.38234) and [Uno-Half](https://arxiv.org/abs/2612.33910) are December 23 and 21 research leads on Qwen3.8 Dense. DASH uses recurrent state alongside hidden activations. Uno-Half emphasizes the first draft token. Both would need new Qwen4 training and evaluation. Compare the shipped MTP and a compatible DFlash2 first. [SGLang's 5090 report](https://github.com/sgl-project/sglang/issues/56209) shows MTP beating DFlash2 on some reasoning prompts and the opposite on structured math. Verify tool penalties, EOS, QSA tails and next-state identity before widening to a tree.

## Reproducing the route analysis

The saved run used Euhedral grouped decode at `b5ff035a`, FP8 KV, file-backed experts, mapped PLE and zero prefix reuse. The full-cache profile uses the same grouped build. The 256K retrieval evidence is from `e0485f20`. The arithmetic and memory constraints above use the text artifact converted from [NVIDIA revision 00b1f612](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4). Reproduce on an equivalent capture with the same counts or report a fresh sample.

For each ordinary decode step, collect the eight expert IDs before grouping at each layer. Check 320 unique (layer, expert) keys, exactly one demand per routing slot and contiguous step numbers. For window width w, union those sets over steps i through i+w−1. Slide one step and average the cardinality over all 385 − w windows. Divide by 320w to get the fraction of logically distinct records. Use one minus that fraction for the repeated share. The independent uniform reference is 40 × 256 × (1 − (1 − 8/256)ʷ). For the chronological split in the [allocation analysis](quantization.md), use the same validated keys.

A duplicate-key check matters because the same numeric expert ID at different layers addresses different weights. Actual measured device traffic may differ because of cache hits, repeat loads across tiles and different arithmetic paths. The private trace and prompts are excluded from the public results.


### Draft vocabulary coverage

A static proposal shortlist was fit using the 237 distinct one-draft winners at 511 positions from a technical continuation. Padding in ascending token ID order gave fixed vocabularies scored separately on the coding trace. The reference coding verifier attempted 277 proposals and accepted 232.

| Proposal rows | Attempts whose original winner remains | Accepted winners retained |
|---:|---:|---:|
| 4,096 | 209 | 177 |
| 16,384 | 235 | 195 |
| 32,768 | 264 | 222 |
| 65,536 | 275 | 231 |
| 98,304 | 277 | 232 |

The largest shortlist includes IDs 0–98,302 and 159,029. The contiguous 98,304-row alternative covers the coding trace but removes six scheduled technical proposals, four accepted, all ID 159,029. These counts only cover the recorded schedule. A removed proposal can change the later verification positions.

An independent 33-token math fixture used the same guarded forced-16 target trace and no-trace control geometry. Both target runs produced the same 17 IDs and EOS finish. The exhaustive CPU draft matched 14 of 15 eligible target decisions. The frozen shortlist retained 14 winners and 13 matches. Its excluded winner, token 159,034 at position 46, matched the target. The archived depth-one schedule skipped that position, retained all eight attempted winners, and matched seven. The archive retains target hidden states and draft winner IDs. It has no raw draft-head score rows for an exact CUDA projection comparison.

An older technical trace recorded 192.960 ms across 296 exhaustive draft head calls. Linear bandwidth scaling from that head cost projects around 109 ms saved on 277 coding proposals at 98,304 rows, approximately 1.8% of the observed warm request. The existing draft borrows the full target head, so a shorter projection leaves target residency unchanged. The guarded operator screen captured all 277 final BF16 input rows from the frozen coding trajectory after the unchanged exhaustive head selected each proposal. The runner checked the archived 512 outputs, target logit digests, terminal state, and 232 accepts and 45 repairs before replay. The shortened ATen projection used rows 0–98,302 and 159,029 from the same head, saving 614,465,536 logical weight bytes and 307,232,768 multiply-accumulates per call. All exhaustive winners were present and all 277 remapped winners agreed. Every call changed at least one retained BF16 score word, so the exact gate stopped the run before timing. The guard stayed within 48.368 s. The largest coding winner was 91,892. The separate CPU controls exercise the remapped exception, ties, and excluded winners. Keep the full draft head. This screen leaves performance and a new independent trajectory open.

A same-target DFlash2 comparison can start from the public RadixArk checkpoint for Qwen4-35B-A3B. The pinned configuration and Safetensors header show 81 BF16 tensors with 395,158,784 parameters, a 2,048-wide draft, five target taps at layers 19, 23, 27, 31 and 35, and an eight-row causal block. The feature projection consumes 10,240 BF16 values per target row. The checkpoint provides neither a target embedding nor an output head. The authors measured a separate NVFP4 target revision and BF16 draft KV on GB300, so the published acceptance results do not establish performance for this engine. [Checkpoint and evaluation](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/README.md)

The current converter rejected the exact 2,048-wide configuration. Its noncausal attention requirement also differs from the checkpoint. With 16 query heads and two KV heads, the eight-row draft needs 64 query tile rows while the checked kernel limit is 32. The experiments below test target taps, draft context and verifier parity in a private runner. A private fixture producer stages the following block’s attention-input HC mix at blocks 20, 24, 28, 32 and 36, before the shared mixed buffer is overwritten for MoE. CPU ledger checks cover missing taps, absolute positions and discarded draft rows. The first archived anchor and seven mask inputs were assembled as exact BF16 rows from the local target. Its full output head is BF16. The corrected capture and runner type-checked against the archive dependencies. A private offline adapter also verified the matching BF16 head descriptor, first draft seed and causal-window boundaries. The pinned reference constructor requires a target depth even when explicit taps are present. Providing the verified target depth of 40 at runtime leaves the checkpoint and all five declared taps unchanged. A CPU smoke loaded all 81 BF16 tensors and scored seven draft slots against the local full BF16 target head using synthetic context. The capture executable linked in release mode. Its test build failed to resolve the archived coding receipt from the staged path. The test uses that receipt to check the last paired endpoint and its two ordinary successors. After restoring the exact receipt to the test layout, all three linked release tests passed. The unchanged executable also matched the independent 512-row CPU fixture. An offline multi-block adapter checks the full committed tape, requires exact model logits and candidates against the first-block recorder, and follows the upstream crop and correction schedule for later anchors. A two-layer BF16 toy control matched cached and fresh hidden rows, logits and candidates across a 2,048-token sliding window with 1-, 7- and 8-row appends. The two live target captures matched all 512 archived IDs and BF16 score rows in their respective runs. The ordinary and one-draft captures produced the same 1,023 by 5 by 2,048 feature tape, including after 45 rejected native draft rows. The whole guarded processes took 53.076 and 48.103 s. The first real DFlash2 replay matched the first two ordinary target winners, then proposed 11,300 instead of 16,349. The eight-block run matched 11 of 56 proposals and covered a 20-token output prefix. The 32-block extension reproduced the eight-block prefix exactly. It matched 51 of 224 proposals before the first mismatch in each block and covered 84 outputs including the initial token. A separate real-weight comparison replayed anchors at positions 512, 513, 520 and 528. The cached and fresh paths matched every BF16 hidden, logit and draft key/value word, as well as ordered candidates and proposals, across the 1-, 7- and 8-row appends. These comparisons used ordinary committed features and target winners. The later live coding bridge checks speculative target scores and repair. The [fresh-process comparison](#fresh-process-online-draft-comparison) measures a three-row verifier.

Joining the 32-block schedule to the separate native target route trace recovered all 83 retained rows. Serial routing touched 26,560 expert keys counting each row independently. Taking the union within each block reduced the retained-only total to 17,557 logical records. The archive has no routes for the 173 discarded rows, so the comparison would lose its record saving if those rows add 9,003 distinct records to the within-block totals. These are logical keys, without a device traffic measurement.

A separate CPU sweep ran the same eight-row draft at every eligible anchor in two 84-output windows from the coding archive. It reproduced all 32 previously recorded proposals at their prior anchors. The sweep then capped the number of proposals sent to the modeled target, kept the ordinary target's emitted continuation fixed, and adjusted the last verification to each window end.

| Proposal cap | Target calls, earlier / later | Target rows, earlier / later | Retained expert record unions, earlier / later |
| ---: | ---: | ---: | ---: |
| 1 | 50 / 48 | 100 / 96 | 21,804 / 21,919 |
| 2 | 40 / 36 | 119 / 107 | 19,926 / 19,790 |
| 3 | 37 / 29 | 145 / 113 | 19,112 / 17,977 |
| 4 | 35 / 27 | 169 / 129 | 18,396 / 17,349 |
| 7 | 32 / 24 | 238 / 174 | 17,557 / 16,284 |

Each window commits 83 target rows. The seven-proposal cap cuts target calls while increasing the number of rows to verify, with discarded expert routes outside the archive. The draft kept its full eight-row work at every anchor. Actual target batching, repair cost and additional draft work determine whether any cap beats ordinary decoding.

A guarded Flash target probe at aligned anchor 512 verified all eight proposed rows against forced serial BF16 scores, including the discarded branch. It retained three input rows, repaired to token 16,349 and matched the FIR, GDN recurrence, FP8 KV, logical QSA, PLE and host frontiers at the retained boundary and after the next ordinary step. The private graph charged 451,945,536 device bytes for checkpoints and raw keys and ran under the 12.281 s guard with at least 6,688 MiB GPU memory free. A second guarded target probe at aligned anchor 560 matched all eight forced-serial score rows, retained all eight and emitted bonus token 15,546. Both retained and following ordinary states matched. It used the same checkpoint charge and completed in 15.488 s with at least 6,680 MiB of GPU memory free. The unaligned probe at anchor 515 kept one row, repaired to frontier 516 and emitted correction 1,892. All eight forced-serial BF16 scores matched, and the retained and following ordinary state matched, including the next token 18,047. Its guard completed in 11.546 s with at least 6,688 MiB free. The three live acceptance cases cover specific coding anchors. A private timing runner now compares width three and width eight target transactions against fresh singleton chains at four shared coding anchors. The width-three host-planned arm passed exact scoring and state checks at all four anchors. For the same committed work, target verification took 48.97–74.14 ms versus 8.72–27.74 ms for the ordinary singleton chain. The time from submission through retirement dominated. Draft execution was outside the measured intervals. The eight-row host-planned arm passed the same score and state checks and also took longer than ordinary decoding at all four anchors.

| Anchor | Three-row verifier / singleton chain (ms) | Eight-row verifier / singleton chain (ms) | Discarded-only logical records, three / eight |
| ---: | ---: | ---: | ---: |
| 512 | 48.972 / 23.328 | 75.434 / 23.289 | 0 / 455 |
| 516 | 74.142 / 8.725 | 99.951 / 9.275 | 323 / 832 |
| 556 | 61.757 / 27.205 | 95.834 / 18.495 | 126 / 557 |
| 560 | 61.186 / 27.736 | 90.616 / 72.036 | 0 / 0 |

Each verifier is paired with exactly the committed work of its own arm. At anchor 560, width three commits three rows and width eight commits eight. The recorded route counts describe logical resident keys. They came from a separate exact postflight. Even full acceptance at width eight took longer with this host-planned verifier. Keep ordinary decoding. The next candidate groups the three-row expert work on the resident device path. Its private build uses three checked one-row route descriptors and one 24-wide dispatch per expert projection, preserving per-row ordering and BF16 arithmetic. SM120a compilation and CPU checks passed. The live resident run passed exact route ordering, score and state checks. For anchors 512, 516, 556 and 560, the paired ordinary times were 23.255, 9.264, 24.087 and 41.049 ms. Grouped target times were 13.879, 15.323, 21.341 and 18.910 ms. It removed the generic host expert claims and retained the same logical keys, including the discarded rows. The first-reject case at 516 lost. The other three anchors left 2.75–22.14 ms for any drafter and bridge work before losing their measured margin. The same-binary generic verifier took 47.081, 71.590, 71.089 and 64.595 ms, so the grouped target was 3.33–4.67 times as fast as generic across these cases. Ordinary times varied between the two processes. Relative to the faster observed ordinary median at each anchor, the grouped target margin was +9.38, −6.06, −1.77 and +7.40 ms. Reverse process order repeated exact target checks and gave 3.50–4.95 times the host-planned speed across the four cases. The within-process target-only savings were 9.364, −5.990, 5.718 and 13.898 ms. Across both orders, comparing the slowest grouped median with the fastest observed ordinary median gives margins of +9.364, −6.574, −1.773 and +7.404 ms. These target-only margins exclude draft and bridge work. The [live comparison](#fresh-process-online-draft-comparison) measures all three serving configurations with those costs included. A separate technical conversation has a sealed fixture and acceptance controls. The current same-binary technical oracle matched all 512 historical output IDs and terminal state. The older oracle used a different engine and native build. The technical prompt differs from the coding prompt at 487 of 512 positions. The guarded ordinary technical capture matched all current output, score and state evidence, then published the 1,023 by 5 by 2,048 committed BF16 tape. The live native one-draft technical run attempted 296 proposals, accepted 214 and rejected 82. Its committed feature tape matched ordinary byte for byte. Both arms kept all 512 output IDs, raw score hashes and terminal state. On that actual technical tape, the true three-row DFlash2 draft matched 10 of 16 proposals across its first eight blocks, covering a 19-token ordinary output prefix. The eight-row draft matched 13 of 56 proposals and covered 22 tokens. Both rejected their first proposals. Each width used its own full draft forward and an independent first-block recorder. Two independent true three-row CPU runs also matched each other exactly on the coding fixture. Across 40 blocks, 43 of 80 proposals matched the ordinary target. All 40 proposal pairs agreed with those from the eight-row draft capped at two proposals, while only 62 of 80 unordered top-16 candidate sets agreed. Use a width-specific oracle for live validation. The first ordinary winner was in the draft's top 16 on all 40 coding and all eight technical blocks. The selector chose it on 27 and six respectively. Both ordinary winners were present on 36 coding blocks and all eight technical blocks. Perfect reranking of these fixed sets could therefore match at most 76 of 80 coding proposals and 16 of 16 technical proposals at these exact visits. A fixed-cursor CPU ablation recomputed the same BF16 logits and verified the existing choices before applying alternatives.

| Proposal policy | Coding prefix matches | Technical prefix matches |
| --- | ---: | ---: |
| Learned selector on both rows | 43/80 | 10/16 |
| Logit argmax on both rows | 43/80 | 10/16 |
| Learned first row, argmax second row | 42/80 | 10/16 |
| Argmax first row, learned second row | 44/80 | 10/16 |

The second-row-only comparison uses the first argmax choice as the predecessor. No maximum logit was tied in either workload. Changing a choice can change subsequent frontiers. Keep the existing selector while measuring a complete draft trajectory and end-to-end cost on independent workloads. Live speculative target performance and the cost of integrating either draft remain separate. Hold that boundary, the absolute positions and the target artifact fixed when scoring independent coding and tool fixtures. Existing Qwen3.8 draft weights still fail target admission with their 5,120-wide hidden stream and taps at layers 47 and 61. [Independent tap comparison](https://github.com/ggml-org/llama.cpp/pull/33695)

The standalone RTX 5090 screen then ran the eight-row draft on the saved coding contexts. Five passes per schedule agreed on their proposed IDs and unordered candidate sets at every recorded position. The capped schedule matched the CPU first two choices on 38 of 40 positions, all seven on 34, and 1,025 of 1,400 candidate set comparisons across the passes. At position 516 the GPU chose both ordinary winners, where the CPU proposals led to a first rejection. The cached draft took 4.284–4.339 ms at positions 516, 556 and 560 on the capped schedule. Median event intervals were 3.487 ms for draft forward and crop, 0.621 ms for the seven full-head rows, and 0.196 ms for selection. The first invocation took 16.243 s in the fresh process, whose log also records Triton initialization. The timed process followed a saved ordinary tape. In particular, the previously measured target first-reject case has a different route and settlement from the GPU case at 516, so these costs do not establish a combined serving rate.

A separate true three-row GPU replay qualified its structure and measurements. Its five passes per dataset repeated the same IDs and candidate membership. Coding matched 38 of 40 CPU proposal pairs and technical matched eight of eight. Only 58 of 80 coding and 11 of 16 technical unordered candidate sets matched the CPU oracle. At 516 it reproduced the GPU's two correct proposals from the eight-row run. Cached coding calls at 516, 556 and 560 took 4.357, 4.235 and 4.261 ms. The median coding stream intervals were 3.463 ms for forward and crop, 0.618 ms for the two full-head projections and 0.110 ms for selection. The first invocation in the fresh process took 16.060 s.

The target and draft shared exact inputs at 512, 556 and 560. Subtracting separate warm draft measurements from the matched target-only margins leaves +4.203 and +4.192 ms at 512, −1.488 and +1.484 ms at 556, and +17.877 and +9.636 ms at 560 in the forward and reverse orders. Relative to the fastest observed ordinary medians and slowest grouped medians, the corresponding sensitivities are +4.192, −6.007 and +3.142 ms. These are serialized-cost estimates on matching saved inputs and exclude the integrated target-to-draft bridge. The separate position-516 run used the changed GPU input and kept all three rows without repair. It matched the three ordinary BF16 score hashes, all 634 distinct resident expert keys, the retired state at positions 519 and 520, and next token 271. The four measured iterations per arm gave medians of 13.870 ms grouped and 28.820 ms ordinary. The separately measured 4.357 ms warm draft cost leaves 10.593 ms before the integration and bridge cost. This is a single-process comparison on the changed input. A later GPU replay followed its own accepted prefix for every position after the first ordinary token. Both coding and technical repeats reproduced all 512 ordinary output IDs, exact repeated decisions, and terminal draft-cache digests. Coding accepted 292 of 436 proposals in 218 attempts, versus 277 attempts on the native one-draft tape. Technical accepted 260 of 498 in 249 attempts, versus 296 native attempts. Cached draft medians across those repeats ranged from 4.248 to 4.409 ms. The target features still came from the archived ordinary tapes.

Across these post-first calls, the observed native phases averaged 7.319 ms per committed coding token and 8.196 ms per committed technical token. Applying those budgets to the GPU replay's commits and subtracting its measured draft costs leaves 12.306–12.812 ms per coding attempt and 12.375–12.526 ms per technical attempt for target verification and the bridge. The four sampled grouped target cases were slower than those budgets before adding the bridge. The [fresh-process comparison](#fresh-process-online-draft-comparison) measured live attempts and request time for both prompts.

The native one-draft MTP tap runs provide a baseline on these same two ordinary target tapes. Every retained BF16 score and output ID matched ordinary. The proposal and verifier clocks come from the actual native runs with taps enabled.

| Tape | Accepted native proposals | First proposal | Median later proposal | Median later verifier | Median later sum of measured phases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coding | 232/277 | 492.450 ms | 1.974 ms | 10.806 ms | 12.972 ms |
| Technical | 214/296 | 585.319 ms | 2.995 ms | 10.834 ms | 13.960 ms |

The last column includes proposal, verification and settlement, measured separately per attempt. Median warm settlement was about 2 µs on accepted attempts and 235–249 µs on rejection. The clocks exclude work outside these phases. See the [online draft comparison](#fresh-process-online-draft-comparison) for complete fresh-process requests.

A separate cold-start diagnostic launched three fresh draft processes with private cache roots. The two unseeded launches reached their first proposals in 19.388 and 19.176 s. The middle launch used only the first run's driver cache and took 12.332 s including a 25.672 ms seed copy. All three reproduced exact proposals, logits digests, and candidate lists. The seeded process added 10 driver payloads and grew the payload total from 162.81 MB to 278.20 MB. The existing payloads stayed identical. The first population cost is accounted for separately. Cache reuse shortened this three-process screen by 6.843–7.056 s, with more entries still generated.

A four-process repeat used that expanded cache in fresh, seeded, seeded, fresh order for the true three-row draft. The fresh processes reached their first proposals in 20.375 and 20.851 s. The seeded processes took 5.564 and 5.202 s including authentication, copying 278,202,616 bytes, and verifying the installed cache. All 38 driver payloads remained byte-identical in both seeded runs. Output IDs, BF16 score digests, and candidate lists matched in all four. The first proposal itself took 15.914–16.408 s with empty caches and 1.604–1.606 s with the seed. Reusing the expanded seed saved 14.811–15.649 s across all fresh-to-seeded comparisons. Generating the seed originally took 35.661 s, putting generation plus first use at 40.863–41.225 s. Retain the expanded seed for standalone draft comparisons. The measurement covers the isolated draft on the pinned GPU and driver. The [online timings](#fresh-process-online-draft-comparison) include the target and draft. They do not test this expanded seed.

A separate offline tool-call fixture used the frozen 366-token Paris weather prompt. The target emitted a complete call in its first 25 generated tokens, then generated 83 additional tokens before chat EOS, including a prose answer without a tool result. The full-generation verifier refused to publish a capture fixture. A new ordinary capture-disabled run stopped at the model-generated closing delimiter. It matched all 25 archived prefix token IDs and BF16 score hashes and retired at row 390. A separate capture-enabled run matched all 25 output IDs, BF16 score hashes, and the terminal state. It published a 390 × 5 × 2,048 BF16 tape for layers 20, 24, 28, 32, and 36. The tape covers the prompt and the 24 generated tokens consumed before predicting the closing delimiter. The closure stopped generation and the tool was never executed. A true three-row CPU draft followed that archive and matched 13 of 22 proposals in 11 calls. Archived target corrections and bonus tokens gave the same 25 output IDs and stopped at the same closing delimiter. The last block published the closing delimiter as its bonus. This measures proposal acceptance against the ordinary target tape. Two real GPU proposal replays in one process used fresh draft KV caches and a single model load. Both repeated the same 11 anchors, proposals, ordered candidates, draft BF16 hashes, and archived target corrections. Each matched 13 of 22 proposals and stopped after the same 25 generated IDs. CPU and GPU proposed the same tokens, with at least one different top-16 set at six anchors. This qualifies archived-target replay. The later [live tool-call comparison](#a-tool-request-through-the-generated-closing-delimiter) confirmed all 25 tokens, the stopping frontier, the committed feature rows and all 121 logical state regions. Neither test executed the tool.

A separate live coding bridge ran ordinary decoding and then loaded the actual draft alongside the grouped resident target. The ordinary control matched its score and state archive. With the draft active, the first three-row verification settled all three rows, and all 515 published feature rows matched the ordinary tape byte for byte. The next attempt stopped before settlement. A scratch route recorder retained the first attempt's layer slots and required the next position to repeat those picks. The guard closed after 64.775 s with at least 4,601 MiB free. The follow-up scoped route observations to each attempt. Its ordinary control repeated the original terminal state exactly. With the real draft active, six grouped attempts retained 3, 1, 3, 2, 3 and 3 rows, covering both repair widths and full acceptance. A terminal singleton brought the target to frontier 528. Every retained token and BF16 score matched the archive, and the logical state matched the ordinary control after each retirement. The full committed five-layer feature tape matched all 528 ordinary rows byte for byte. The run used a 67.404 s guard, peaked at 42.70 °C and retained at least 4,711 MiB free. In a separate live run, the real draft proposed two tokens at frontier 512. The target canceled verification without extending the committed feature tape. The draft closed at the original frontier. A new ordinary target owner replayed the prompt and continuation with exact BF16 scores and logical state. The guard completed in 65.461 s with at least 4,314 MiB free and a peak of 40.95 °C. The separately guarded fresh-process timing orders preserve draft-absent ordinary, native one-draft, and DFlash2 controls on both coding and technical prompts. The coding results below include all three rotations.

#### Fresh-process online draft comparison

Each arm starts a new process for a 512-token input and 84 generated tokens. The request includes prefill. Decode covers the 83 subsequent output intervals. Startup to response includes draft loading. All arms use the same timing binary. They compare three serving configurations with different target routes. The native arm uses a host-planned two-row verifier. The [optimized resident pair](#first-proposal-latency) has a separate 512-output comparison.

| First coding order | Decode tokens/s | First proposal (s) | All proposals (s) | Target decode work (s) | Request (s) | Startup to response (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary resident singleton | 113.35 | — | 0 | 0.732 | 0.886 | 39.166 |
| Native one-draft pair | 54.11 | 0.473 | 0.602 | 0.932 | 1.655 | 41.337 |
| DFlash2 resident triple | 4.72 | 16.767 | 17.042 | 0.544 | 17.729 | 61.942 |

All three matched all 84 archived IDs and the final logical state across 141 spans. The active QSA tail changed physical slots with the number of committed groups. The selected bytes matched in all ten attention layers. Native accepted 39 of 43 proposals, repaired four and used one ordinary tail step. DFlash2 committed one, two or three rows in 10, 10 and 17 attempts respectively, then used two ordinary steps.

The next two orders rotated the first arm to native and then DFlash2. All nine fresh processes reproduced the 84 coding IDs, the 141 logical spans and the same acceptance counts per configuration. Ordinary decoding won each order on decode, request time and startup through response. The medians below summarize each metric independently.

| Coding, three orders | Decode tokens/s | First proposal (s) | All proposals (s) | Target decode work (s) | Request (s) | Startup to response (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary resident singleton | 128.81 | — | 0 | 0.644 | 0.771 | 39.166 |
| Native one-draft pair | 53.02 | 0.521 | 0.654 | 0.911 | 1.693 | 43.139 |
| DFlash2 resident triple | 4.74 | 16.665 | 16.962 | 0.544 | 17.678 | 61.942 |

Native accepted 39 of 43 proposals each time, but its host-planned verifier was expensive. Subtracting every measured proposal interval still leaves this configuration 167–273 ms behind ordinary on the request. Improving draft speed alone cannot close that gap. The resident pair has a different cost profile.

DFlash2 reduced target work in all three orders. To tie total request time at the same target and bridge costs, its 37 proposals could average at most 5.38, 1.37 and 2.82 ms respectively. The averages **after** the first were 7.62, 8.28 and 9.59 ms. Replacing just the first proposal with each run's later average projects requests of 0.969, 1.021 and 1.022 s against 0.886, 0.766 and 0.771 s ordinary. These estimates hold the remaining work fixed. Warm repeat requests need separate measurements.

The independent technical prompt used the same binary and 512 + 84 geometry. The first rotation ran DFlash2, native and ordinary in that order. All three processes matched the 84 archived IDs and terminal logical state. Native accepted 36 proposals and repaired 11. DFlash2 committed one, two and three rows on 9, 11 and 17 attempts respectively, then finished with an ordinary step.

| Technical, first order | Decode tokens/s | First proposal (s) | All proposals (s) | Target decode work (s) | Request (s) | Startup to response (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary resident singleton | 128.91 | — | 0 | 0.644 | 0.770 | 37.947 |
| Native one-draft pair | 44.46 | 0.595 | 0.755 | 1.111 | 2.004 | 46.447 |
| DFlash2 resident triple | 4.62 | 16.898 | 17.390 | 0.589 | 18.104 | 64.179 |

In this rotation, DFlash2 could spend 1.52 ms per proposal to tie the ordinary request, holding other work constant. After the first, its proposals averaged 13.66 ms. Substituting that average for the first call projects a 1.220 s request against 0.770 s ordinary. The native verifier's target work alone exceeded the entire ordinary request.

The two remaining orders started with native and ordinary respectively. All nine technical processes matched the archived output IDs, all 141 logical spans and the same accepted or repaired steps per configuration. The actual tail slot depended on the number of completed rounds. Ordinary won on decode, request time and startup through response in all three orders.

| Technical, three orders | Decode tokens/s | First proposal (s) | All proposals (s) | Target decode work (s) | Request (s) | Startup to response (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary resident singleton | 128.82 | — | 0 | 0.644 | 0.779 | 37.947 |
| Native one-draft pair | 44.70 | 0.595 | 0.755 | 0.998 | 1.993 | 46.140 |
| DFlash2 resident triple | 4.66 | 16.759 | 17.241 | 0.565 | 17.942 | 64.179 |

The table reports medians by column. Each native run accepted 36 of 47 proposals. Subtracting every native proposal interval leaves the host-planned pair 478, 355 and 341 ms behind the corresponding ordinary requests. The [resident pair](#a-short-coding-turn-after-512-outputs) uses a different verifier.

#### Proposal cost at the observed acceptance rate

Each DFlash2 run made 37 proposals. The target committed an average of 2.19 rows per proposal on coding and 2.22 on the technical prompt. The remaining two coding steps and one technical step used ordinary decoding.

| Prompt and order | Mean cost per proposal allowed for request parity (ms) | Fastest of 36 later proposals (ms) | Mean of 36 later proposals (ms) | Estimated excess request time at the fastest cost (ms) |
| --- | ---: | ---: | ---: | ---: |
| Coding 1 | 5.378 | 5.950 | 7.621 | 21.2 |
| Coding 2 | 1.373 | 6.164 | 8.276 | 177.3 |
| Coding 3 | 2.816 | 5.808 | 9.587 | 110.7 |
| Technical 1 | 1.516 | 5.887 | 13.663 | 161.7 |
| Technical 2 | 2.111 | 6.554 | 13.367 | 164.4 |
| Technical 3 | 2.777 | 5.872 | 7.687 | 114.5 |

For each run, subtract all 37 measured proposal intervals from the DFlash2 request. Subtract that remainder from the paired ordinary request and divide by 37 to get the allowed mean cost. The last column replaces all 37 intervals, including the first, with the fastest observed after the first. It holds the actual proposals, verifier, repairs and other work fixed.

**Space-time framing.** Moving draft setup into startup can remove a long first-call delay. Even the fastest later call in each run exceeded its budget. To change this result, the draft needs to commit more tokens per call, spend less time on the critical path or reduce the other work. Actual warm repeats and other inputs can have different costs.

#### What could perfect two-token proposals save?

An 84-output request starts with one output from prefill. With perfect drafts, 27 three-row verifications could produce 81 more outputs and two ordinary steps could finish the request. The following estimate uses that hypothetical schedule on the six [fresh-process comparisons](#fresh-process-online-draft-comparison). It removes the long first draft delay and charges no training or selection time.

For each run, keep prefill and the time outside all draft and target intervals. Keep the first target interval and charge the next 26 verifications at the mean of the later fully accepted attempts in that run. There were 16 such attempts on coding and 17 on technical. Charge two ordinary steps at the run's mean singleton time. The remaining time in the paired ordinary request, divided by 27, gives the proposal budget. Apply the observed mean of calls 2–37 to all 27 hypothetical calls.

| Prompt and order | Observed later draft mean (ms) | Allowed mean at perfect acceptance (ms) | Estimated time saved vs ordinary (ms) |
| --- | ---: | ---: | ---: |
| Coding 1 | 7.621 | 12.677 | +136.5 |
| Coding 2 | 8.276 | 7.475 | −21.6 |
| Coding 3 | 9.587 | 9.196 | −10.5 |
| Technical 1 | 13.663 | 7.642 | −162.6 |
| Technical 2 | 13.367 | 8.526 | −130.7 |
| Technical 3 | 7.687 | 8.920 | +33.3 |

**Space-time framing.** Only two estimates beat ordinary. The signs stayed the same when charging the first verifier at the later accepted mean, using all later attempts or the accepted median for subsequent work, and using the ordinary run's final two steps. The first coding control decoded at 113.35 tokens/s versus 128.81 and 128.85 in the other orders. Better selection alone looks insufficient at these costs. This is a sensitivity calculation. A different trajectory can change verifier traffic, and actual warm draft calls can cost less.

#### DFlash2 selection at fixed positions

The first coding run left a tape of committed target features. Replay its 37 actual two-proposal positions twice per policy, resetting the draft cache between the cold and warm passes. Each worker had the same 592 committed rows through the final position. Count the first proposed token if correct and the second only when both matched in order. Cold and warm choices agreed within each policy. Learned selection reproduced every live retained count.

| Selection | Zero matches | One match | Two matches | Matched prefix tokens | Cold first proposal (s) | Warm median selector (ms) | All warm proposals (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logit argmax | 10 | 13 | 14 | 41/74 | 15.583 | 0.0123 | 184.560 |
| Learned | 10 | 10 | 17 | 44/74 | 15.276 | 0.2192 | 177.934 |

The learned selector gained one match at positions 512 and 582, gained two at 516 and lost one at 592. After the first change, an online argmax run could visit different positions. The matched counts describe only these fixed inputs.

**Space-time framing.** The draft worker reserved 1,883,242,496 bytes at peak in both runs. The warm selector events alone totaled 0.483 and 8.254 ms. The full proposal round trips include other work and each policy ran in one process order. The shorter total for learned selection cannot establish a selector speedup.

The ordinary coding request took 886.233 ms. Holding the original live prefill, target and other costs at 687.251 ms leaves 198.982 ms for proposals. Both warm sums fit by 14.422 and 21.048 ms. The complete standalone replay windows, including feeding the saved features, took 199.533 and 191.493 ms. Small differences in the rest of the path can consume this margin. The [live repeat](#dflash2-on-a-live-coding-repeat) tested that margin.

#### DFlash2 on a live coding repeat

Two fresh processes each served two requests with the same 512-token coding prompt and 84 natural outputs. Ordinary ran first. The other process kept the learned draft loaded between requests and reset its sequence. All four replies matched every archived ID and the 141 terminal state regions. Both draft requests reproduced the archived 595-row target feature tape byte for byte. They kept one, two or three tokens on 10, 10 and 17 visits, then took two ordinary steps.

| Request | Target (ms) | Proposals (ms) | Decode (tokens/s) | Request (ms) | Admission through response (ms) | Launch through response (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First ordinary | 650.281 | 0 | 127.62 | 777.264 | 4,353.784 | 39.422 |
| First DFlash2 | 550.728 | 17,472.892 | 4.61 | 18,149.913 | 27,941.687 | 63.211 |
| Repeat ordinary | 657.457 | 0 | 126.22 | 771.715 | 785.672 | 40.273 |
| Repeat DFlash2 | 540.450 | 536.214 | 77.08 | 1,195.466 | 1,211.713 | 64.504 |

**Space-time framing.** Holding the draft cut its first proposal from 16,878.381 to 24.676 ms. On the repeat it saved 117.007 ms of target work. Including prefill and other request costs left 112.462 ms for all 37 proposals, or 3.040 ms each. Even the fastest of the next 36 calls took 5.790 ms. Together those 36 cost 511.538 ms. The live repeat lost 423.751 ms on request time. Substituting even the isolated 177.934 ms warm proposal sum into this repeat would leave a 65.472 ms deficit with the other costs held fixed. This one process pair rules out a fix limited to the initial proposal on this trace.

An instrumented repeat reproduced the same 37 proposal pairs, retained counts, feature bytes and terminal state. Live warm proposals took 313.839 ms in that process, 135.905 ms longer than the isolated warm replay. Work inside the draft worker took 304.490 vs 168.783 ms and accounted for 135.707 ms of the difference. Time outside the worker was nearly unchanged at 9.349 vs 9.151 ms.

The warm stream intervals totaled 8.085 ms for transfer and positions, 249.886 ms for draft inference and cache trimming, 23.203 ms for the output head and 16.738 ms for the selector. The intervals include gaps between launches. The isolated run lacked a matching event breakdown, so these measurements localize the difference to the worker without identifying a specific kernel. The earlier 536.214 ms proposal total did not recur. The instrumented repeat took 974.851 ms at 96.13 tokens/s, still 203.137 ms slower than the ordinary repeat.

#### A tool request through the generated closing delimiter

The fixed Paris weather prompt contained 366 tokens. Ordinary and DFlash2 each generated the same 25 tokens, including the model's closing tool delimiter (ID 248,059) exactly once at the end. The requested city and function matched the archive. This probe stopped at the complete call, without running an external tool or generating an answer. The native one-draft probe requires 512 input rows, so it did not enter this comparison.

Ordinary used 24 singleton steps. DFlash2 retained one, two or three tokens at 3, 3 and 5 visits respectively. Its final verification retained all three, ending at row 390. Both arms matched all 121 logical state regions across different physical slots. The 390 committed DFlash2 feature rows matched the reference bytes.

| Mode | Prefill (ms) | Target after prefill (ms) | Proposals (ms) | Decode (tokens/s) | Request (s) | Launch to response (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 131.826 | 189.035 | 0 | 126.94 | 0.321 | 39.027 |
| DFlash2 | 133.868 | 167.359 | 16,517.988 | 1.44 | 16.819 | 60.388 |

**Space-time framing.** The draft worker reserved 1,870,659,584 bytes at peak. Even removing the first 16,436.447 ms proposal leaves 81.541 ms for the next ten against 19.634 ms available for all eleven. This cold pair verifies the stop boundary and shows a deficit that survives subtracting first-call latency. It does not measure the cost of executing a tool or resuming with its result.

#### Host and resident one-draft verification

A private execution check ran ordinary, host-planned and device-resident verification in the same binary on 512 coding inputs and 84 outputs. Each verifier call checked the current token and one live prediction. The resident path used the existing singleton expert kernels twice in order. It read the same complete bank for both rows and reused the workspace after the first row's consumers.

Both draft modes accepted 39 of 43 proposals. They repaired at positions 526, 557, 580 and 581 and finished with an ordinary singleton at 594. All 86 candidate score hashes, including the four discarded ones, agreed between draft modes. Both matched all 84 committed IDs and BF16 score hashes against ordinary. All 3,440 routed layer rows (43 attempts × two rows × 40 layers) matched in expert order, coefficient bits and combine order.

At frontier 595, all 141 logical state regions matched. Ordinary ended in physical slot zero and both pairs in slot one. Each check read the selected slot, including the ten 768-byte attention tails. The resident audit checked status for each physical row separately. Its diagnostic transfers are excluded from speed comparisons.

**Space-time framing.** Moving route selection to device can remove host waits. Running the two singleton bodies in sequence does not guarantee any weight sharing between them. The [distinct record count](#one-and-two-proposals-on-the-same-coding-positions) bounds what a kernel could share.

#### A short coding turn after 512 outputs

A private release runner made a full 512-output request, then admitted a fresh 84-output request with the same 512-token coding prompt. This measures an actual short request separately from time to the 84th output of a longer request. Each mode used one process per order with the same resident verifier build, FP8 KV and all 10,240 target experts resident. The ordinary control loaded no draft. Both requests preserved the archived IDs and matched all 161 and 141 logical state regions respectively.

| No draft → resident one-draft | Ordinary first | Resident first |
| --- | ---: | ---: |
| First request to output 84 (s) | 0.787 → 1.510 | 0.769 → 1.173 |
| First request to output 512 (s) | 4.141 → 4.822 | 4.120 → 4.376 |
| First decode (tokens/s) | 127.72 → 108.85 | 127.77 → 120.24 |
| Fresh warm request to output 84 (s) | 0.826 → 0.717 | 0.759 → 0.720 |
| Warm decode (tokens/s) | 115.86 → 136.47 | 127.84 → 136.11 |
| Startup to second response (s) | 45.867 → 50.814 | 46.275 → 50.311 |

Both warm pairs followed the same 43 proposals as the diagnostic run, including the four repairs. Across orders, prefill took 109.203 and 110.127 ms, draft calls took 121.461 and 120.829 ms, and target work took 486.622 and 488.804 ms. Those phases accounted for nearly all of the 717.407 and 719.912 ms from admission. Ordinary took 825.762 and 759.042 ms. The pairs stayed ahead from outputs seven and 20, saving 108.355 and 39.130 ms through the last output. The second order's ordinary repeat stayed near its initial speed.

**Space-time framing.** The first proposals of the initial requests cost 743.643 and 425.292 ms. The first warm proposals cost 3.213 and 4.867 ms. Holding the other measured phases fixed, the 43 warm calls could average up to 5.345 and 3.720 ms to break even. They averaged 2.825 and 2.810 ms. Neither short turn repaid the initial cost in its process. The comparison excludes the diagnostic score and route copies.

A separate control kept the native draft loaded after the same live 512-output coding request. It rewound the draft and left it idle for the 84-output request. The draft frontier stayed at zero. The diagnostic checked all 84 BF16 score hashes and 141 terminal state regions against ordinary decoding. All 83 decode rounds used a single target row. The worker recorded exactly the 277 calls from the first request.

In a separate timing run, idle took 760.760 ms at 127.74 tokens/s with 649.709 ms of target work. This was within 1.72 ms of the faster ordinary repeat. The two earlier live measurements finished 43.353 and 40.848 ms sooner and stayed ahead of idle from output 18. This compares one idle run with the two prior live runs using the same target engine and an extended driver for the idle control. It gives no paired estimate of run-to-run variation.

#### A fresh technical turn after coding

The next test changed the second request. After 512 coding outputs it admitted a different 512-token technical prompt for 84 outputs, without reusing a prefix. Both paths matched the technical IDs, all 84 committed BF16 score hashes in the diagnostic run and 141 final state regions. The resident draft rewound before the technical prompt. It accepted 36 of 47 proposals and required 11 repairs. The timed run followed the same proposal and repair sequence with diagnostic copies disabled.

The first order ran ordinary then resident, and the second ran resident then ordinary. A separate loaded-idle control used the draft for the initial coding request, rewound its state, and left its weights in memory without proposing on the technical request.

| Mode | Initial coding (s) | Technical prefill (ms) | Target (ms) | Draft (ms) | Decode (tokens/s) | Technical turn (ms) | Launch to second response (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First order, ordinary | 4.133 | 108.966 | 648.335 | 0 | 128.00 | 757.388 | 46.508 |
| First order, active | 5.400 | 125.768 | 621.095 | 186.303 | 102.77 | 933.394 | 54.713 |
| Reverse, active | 4.456 | 109.705 | 530.859 | 117.296 | 128.03 | 757.990 | 48.346 |
| Reverse, ordinary | 4.150 | 107.670 | 650.607 | 0 | 127.56 | 758.355 | 47.468 |
| Loaded idle | 4.367 | 106.552 | 653.305 | 0 | 127.03 | 759.931 | 46.552 |

The idle control recorded exactly the 277 draft calls made during coding. The draft frontier stayed at zero for the technical request and its separate diagnostic replay. The replay ran after the timer and reproduced all 84 score hashes, IDs and 141 logical state regions. Its 850 ms of diagnostic work is excluded.

**Space-time framing.** The resident verifier saved 27.240 ms of target work in the first order. Including prefill and admission, it had room for 0.219 ms per proposal to tie. The actual mean was 3.964 ms and the turn finished 176.006 ms later. Both phases of that process ran more slowly, for an unresolved reason. In reverse order the verifier saved 119.748 ms on the target and spent 117.296 ms proposing. Each proposal used 2.496 of the available 2.503 ms. It was behind at output 83 and ahead by just 0.365 ms at 84. Loaded idle finished within 2 ms of both reverse arms.

The draft slowed the initial request and launch through the second response in both orders. Short coding repeats benefited once the draft was warm, but the fresh technical turn showed no reproducible gain over ordinary or idle. Keep native speculation off by default.

#### One and two proposals on the same coding positions

A fresh one-draft audit and a separate archived two-draft audit used the same 512-token coding prompt. Both reached committed frontier 594 exactly. This gives 82 common target rows (positions 512–593), before the shorter run's final singleton. Their 26,240 committed expert IDs matched in order across all 40 layers. The selected tokens and full BF16 score hashes matched the ordinary reference. The one-draft run also matched the final 141 logical state regions at frontier 595.

For each attempt and layer, count each distinct expert once. A record demanded by both a kept and a discarded row counts under kept. A record used only by discarded rows counts under discarded. Repeated records across attempts count each time.

| Native proposals | Attempts | Target rows evaluated | Picks before sharing | Distinct on kept rows | Extra from discarded rows | Total records | MiB per committed row |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 82 | 82 | 26,240 | 26,240 | 0 | 26,240 | 541.25 |
| 1 | 43 | 86 | 27,520 | 20,723 | 793 | 21,516 | 443.81 |
| 2 | 33 | 99 | 31,680 | 18,601 | 3,010 | 21,611 | 445.77 |

One proposal kept both rows 39 times and repaired four attempts. Two proposals kept three rows 20 times, two rows nine times and one row four times. The second proposal eliminated 2,122 records from the retained sets but added 2,217 records on discarded rows. The net cost was 95 more records, or 168,488,960 bytes at 1,773,568 bytes per record. The ranking differs from the 512-output run.

**Space-time framing.** Two proposals needed ten fewer submissions, yet required slightly more distinct record bytes after accounting for rejection on these positions. These are logical byte counts. They assume perfect sharing within an attempt and exclude draft weights, device cache effects and launch costs. The two diagnostics used separate executables and supply no paired speed measurement.

### Recorded one-proposal verifier schedule

The archived 512-output fixture has 511 causally aligned recorded proposals. Replaying acceptance on CPU gives 214 accepts, 82 rejects and one terminal step. A minimal four-output script rejects at position 512 and then accepts at 513, followed by an ordinary forced step to expose state drift. An intentionally shifted proposal sequence failed the alignment check. The four-output resident witness also passed on the RTX 5090. It kept all 10,240 experts resident, ran both rows through an independently checked device route, and used the existing host repair transaction. Five paired-versus-serial logit rows matched byte for byte, including the discarded proposal and the subsequent ordinary continuation. Live GDN, PLE, logical QSA, FP8 KV, and sequence frontiers matched at all four checked positions. The run took 39.484 s including startup and teardown, kept at least 7,125 MiB free and peaked at 45.47 °C. The witness ran the per-row expert launches sequentially and served as a correctness check. The longer 48-output replay then passed on the resident path with 21 accepted pairs, four rejected pairs and one terminal step. It retained aligned state and exact logits on all committed boundaries and four discarded rows. The guarded run took 46.005 s, kept at least 7,121 MiB free and peaked at 44.91 °C. An ordered observer recorded both rows' actual routes.

| 48-output replay | Expert-record demands or distinct records |
|---|---:|
| Serial ordinary decode | 15,040 |
| Sequential verifier plus terminal step | 16,320 |
| Ideal within-pair sharing plus terminal step | 13,104 |

The sequential verifier makes 8.51% more record demands than serial. Sharing every repeated record in the projection kernels would reduce record demand by 12.87% versus serial. Accepted pairs averaged 257.45 unique records per committed token. Rejected pairs averaged 492.75. The recorded pairs contain 12,784 unique layer-expert records across 46 committed inputs, or 470.06 MiB per commit at the native padded stride. Accepted and rejected pairs cost 435.46 and 833.44 MiB per commit respectively. Adding the terminal row's known cardinality gives 471.58 MiB per commit across the full continuation, versus 587.31 MiB without within-pair reuse and 541.25 MiB for ordinary decode. These figures bound record demand and exclude draft and target traffic outside the expert records. The archive supplies first proposals from retired target hidden state. A live shadow second proposal would use private draft hidden state and transient draft KV before the target pair runs. The unchanged target pair would supply a valid second-ID comparison in 21 of the 25 attempts. The shadow adapter source passed CPU checks for the unchanged draft ABI and for corrupt proposal traces. Its device gate will poison the provisional KV slot, repeat the proposal, and check that actual target-aligned catch-up overwrites it. The native adapter built and passed the offline ABI and replay checks. The 21 eligible comparisons occur in the first 25 of 296 first-draft attempts. First-draft acceptance was 84% there, 71.22% in the remaining 271 attempts and 72.30% overall. The eligible prefix covers 21 of the full continuation's 214 first-draft wins. The shadow can time the synchronized recursive draft call and check conditional second-ID matches while committing no second drafts. Three-row target traffic, repair cost and request throughput need an adaptive live comparison.

A separate CUDA operator consumed the recorded per-layer route mixtures with synthetic packed activations and weights. Both projections passed exact output checks. Median microseconds for two promoted launches, a single unshared grid, and a single shared grid were **8.807 / 7.546 / 7.208** for gate/up and **14.786 / 13.090 / 13.844** for down. Sharing won all six gate/up timing pairs and lost all six down pairs against the same one-grid control. This isolates useful reuse in gate/up at the sampled overlap. The operator excludes pairing and packing.

A subsequent resident verifier compared all three exact variants on the 48-output fixture. The live correctness witness matched committed and rejected-row logits and state, and counted 3,216 gate/up matches in the shared arm. It completed in 80.370 s. The separate timed sweep warmed all four arms and used four balanced permutations. The 47 timed outputs included real route construction, selection, four rejection repairs and the terminal step. Each prompt ran before its decode clock. Recorded proposals carried zero generation cost.

| Decode arm | Median elapsed ms | Median tokens/s |
|---|---:|---:|
| Ordinary | 435.582 | 107.98 |
| Sequential verifier | 303.816 | 155.36 |
| One-grid verifier with separate weights | 296.414 | 159.03 |
| One-grid verifier sharing gate/up weights | 317.364 | 148.10 |

The one-grid arm with separate weights beat sequential verification in all four rounds by 1.60–11.19 ms. Sharing gate/up won two of four comparisons against that arm and was slower at the median. Use the separate-weight arm as the next control. It spent a median 120.485 ms less than ordinary in paired rounds, equivalent to 4.819 ms of headroom per proposal under serial additive costs. Ordinary ranged from 103.96 to 128.52 tokens/s in this sweep. The timing grant finished in 52.142 s. Measure live proposal generation, added residency and unseen workloads before claiming a serving gain.

The archived live Torch worker on an earlier target matched the same first 25 proposals. Its initial 512-row pass took 137.016 ms and its 24 catch-up calls took 87.214 ms. The combined 224.230 ms covered worker receipt through reply transmission. Target-side hidden-state readback and remaining handoffs were outside those timings. With the observed catch-up cost, the newer replay's median headroom would leave 33.271 ms for the initial pass and uncounted costs. This compares different runtime histories. Use it to size an isolated draft-cost control before native integration.

A standalone draft-cost run used the pinned BF16 checkpoint and archived target hidden states. It matched all 25 proposals and replayed the same accepted and rejected decisions. The first measured pass took 90.860 ms after a short shape warmup. Four repeats with fresh causal caches took a median 61.481 ms. The first measured initial pass was 42.657 ms versus 15.686–17.245 ms across repeats. The isolated repeated cost fits within all four measured verifier savings, while the first cost exceeds the lowest paired saving of 85.364 ms. Target execution, concurrent placement, hidden-state extraction and the live handoff were outside the clock. A joined runtime comparison remains necessary.

A local joined witness compiles a native C++ ATen proposal adapter and a Rust loader for the 31 BF16 tensors in the verified NVIDIA source range. It validates 1,717,249,536 weight bytes and a 1,024-key draft admission independently of the unchanged target package. CPU checks cover descriptor corruption and shifted anchors after repairs. The draft borrows the target's live hyperconnection output, embedding and head and feeds the unshared verifier. The guarded device run confirmed all 25 live proposals, 21 acceptances, four repairs and 48 output IDs against the frozen replay, including the ordinary decode and forced-prefix controls. It kept all 10,240 target slots with FP8 KV and reported 5,069,685,184 bytes of target plan slack before draft residency. The grant took 66.861 s including startup and correctness checks, with at least 5,075 MiB free and peak temperature 44.94 °C. The 25 pair routes and the terminal row demanded 16,320 expert records, with 13,104 distinct records summed per verification or terminal step. The validation stops if a live proposal diverges from the frozen schedule. A separate [coding-to-technical comparison](#a-fresh-technical-turn-after-coding) measured acceptance on the second prompt.

A separate timed run charged the actual first draft and catch-ups after the first target choice. All eight loaded-idle/live pairs preserved the frozen output and proposal history. Median decode rates were 71.21 and 96.25 tokens/s. Median paired elapsed-time ratios were 1.291× for decode and 1.232× for the complete request, with live faster in every pair. Median live draft cost was 77.893 ms, including 17.685 ms for the initial 512-row pass. Median blocking key extraction was 16.429 ms and the explicit trailing device synchronization was 0.091 ms, both included. The guarded process took 62.546 s and retained at least 5,073 MiB free with the full target bank resident. Four ordinary runs before loading the draft reached 128.72 tokens/s at the median. Their order confounds the comparison with the live arm. A matched unloaded control across fresh processes is needed to judge whether to enable this path by default.

Per-round accounting showed two groups in that timed run. Verification and settling took 313–318 ms in rounds 1–3 and 8, then 516–550 ms in rounds 4–7. Draft time was 74–89 ms in the first group and 69–78 ms in the slower group. The adjacent loaded-idle trials also ran more slowly in rounds 4–7. Subtracting the measured proposal time in every live trial while holding the rest of its work fixed leaves a 561.437 ms median request. Four residuals were 452–465 ms and four were 657–689 ms. The first fresh unloaded process measured 474.347 ms median and 128.56 decode tokens/s across eight timed trials. This subtraction is an accounting bound under the measured schedule. The completed absent/live/live/absent series favored ordinary decode in both process orders. Median decode moved from 128.56 to 116.91 and from 106.30 to 100.91 tokens/s. Median request time moved from 474.347 to 511.052 ms and from 559.606 to 601.185 ms. Live improved both late decode windows in both median comparisons. The first live proposal alone took 50.27–51.81 ms, and the first request in each live process had a larger penalty. Both live arms preserved all 25 proposals and 48 target outputs. Leave MTP off by default on this evidence.

In a counterbalanced same-process control, the one-layer draft kept attention and KV writes for all 512 initial rows and ran the subsequent row-local MLP for the last row only. All 25 proposals and 48 target outputs matched the archived proof, including 21 accepts and four repairs. Four adjacent pairs saved 13.84–34.00 ms on the initial pass. Its medians were 25.27 and 3.23 ms. Median complete-request time moved from 720.71 to 690.04 ms, with the narrowed path faster in three pairs and slower in one. The guard finished in 39.179 s with 5,073 MiB free. A fresh absent/narrowed/narrowed/absent series retained all 25 proposals and 48 target outputs. Warm median requests moved from 472.118 to 461.423 ms and from 475.106 to 452.051 ms. Decode moved 128.80→132.99 and 128.49→136.03 tokens/s. Cold requests took 1,066 and 908 ms with the draft versus 517 and 487 ms without it. The first narrowed calls took 575 and 423 ms. Native arithmetic submission and internal waits accounted for nearly all of that first-call delay. Keep the improved draft as a research candidate with drafting off by default. An exact proof also warmed a disposable draft during startup. In the first fresh-process pair the first served request fell from 956.7 to 492.8 ms, and the initial draft stage from 488.4 to 2.0 ms. The warmup itself took 566.1 ms. Combined readiness and first-request time rose from 13.361 to 15.515 s in that pair, including variance in other startup work. This measured benefit applies to post-readiness latency. Keep synthetic warmup out of the default startup.

#### First-proposal latency

The same 48-output traces include request-relative timestamps for every output. On the eight warm comparisons in each process order, the paired median live curve stayed ahead from output 43 in the first order and output 29 in reverse. Every warm round finished faster at output 48. The comparisons paired the same repeat ordinal and verified all token IDs. They cover one 48-output continuation.

The first live request in each process never caught up by output 48. Its final output arrived 548.876 and 420.228 ms later than the corresponding ordinary request. Recovering parity by changing only the first proposal would therefore require removing about 95% and 99% of the corresponding 575 and 423 ms calls. This calculation leaves every later output interval unchanged. The 512-output trial below checks the same effect over a longer reply. The [independent technical turn](#a-fresh-technical-turn-after-coding) changed the second prompt. Neither trial trained a new candidate.

A separate source-level comparison extends the narrowed path to the complete archived 512-output request. Both archived natural trajectories agree on 512 target IDs, 296 visited proposals, 214 accepts and 82 repairs. The draft frontier reaches 1,020 within the existing 1,024 capacity. The staged comparison runs ordinary and narrowed one-draft decoding in both fresh-process orders and records first request, one excluded repeat, and four measured repeats per process. It checks that the live loop uses actual target choices and draft proposals, and rejects truncation and forced choices. The full runs compare terminal state across arms at frontier 1,023. A separate short audit checks archived state and logit digests. The full-length executable built and passed its offline admission and replay checks. Its draft claims include 1,717,249,536 bytes for weights and 173,746,176 bytes for launch scratch.

The first ordinary/live process pair matched the terminal state and all 512 output IDs, with 296 live proposals, 214 accepts and 82 repairs. Both kept the same FP8 target placement and all 10,240 expert slots. After the excluded repeat, the four measured requests had median decode rates of 55.21 and 87.92 tokens/s and median request times of 9.410 and 5.935 s. The excluded repeat measured 115.44 and 125.56 tokens/s. The first requests took 4.228 and 4.903 s, and process launch to first completion took 12.791 and 16.281 s. Sampled memory clocks held at 13,801 MHz in both processes, with median graphics clocks of 3,060 and 3,052 MHz during the measured repeats. The absolute rates varied within each process. The reverse order preserved the same IDs, placement, schedule and terminal state. Ordinary and live medians were 60.63 and 87.28 tokens/s across the four measured repeats, with requests taking 8.560 and 6.036 s. The excluded repeat measured 113.50 and 120.09 tokens/s. First requests took 4.270 and 4.733 s, and launch to first completion took 12.669 and 14.568 s. Across both process orders, the geometric mean speedup was 1.509× for measured median decode and 1.499× for request time. The excluded repeat showed a smaller request improvement of 5.67–8.64%. Keep MTP disabled by default while testing independent long replies, where cold proposal cost and acceptance can differ.

An independent 512-output coding fixture then ran the ordinary target and the narrowed one-draft verifier in separate guarded processes. The live arm matched all 512 token IDs, the committed BF16 logit digests, and the terminal state. It accepted 232 of 277 proposals and repaired 45 rejections. The two final ordinary steps closed the same frontier. Including those steps, the route observer counted 140,520 logically distinct expert records across verification and terminal steps, against 163,520 single-row demands for ordinary decode. The processes spent 21.147 and 17.524 seconds inside their guards while running different correctness diagnostics. They qualify the fixture.

The balanced timing used four fresh processes in absent, live, live, absent order. Every process checked all six 512-output replies and terminal state. The first request and one additional repeat were kept separate from each four-request median. Live retained the same 277 attempts, 232 accepts and 45 repairs.

| Fresh process pair | Absent / live measured decode (tokens/s) | Absent / live measured request (s) | Absent / live first request (s) | Absent / live launch to first completion (s) |
|---|---:|---:|---:|---:|
| Absent, then live | 60.23 / 111.15 | 8.628 / 4.817 | 4.111 / 4.390 | 15.395 / 16.245 |
| Live, then absent | 59.34 / 104.46 | 8.752 / 5.041 | 4.223 / 4.553 | 14.354 / 19.768 |

Live saved 2.961–6.048 s across all eight measured repeat pairs. The ordinary first requests ran at 124.72–128.28 tokens/s and the excluded ordinary repeats at 87.17–99.17, above their measured repeat medians. Sampled memory clocks stayed at 13,801 MHz, with measured graphics clock medians within 8 MHz across all four processes. These results apply to the recorded phases of one coding request. Pairing request-relative output timestamps, the first live requests finished 279 and 330 ms behind. Both excluded live repeats stayed ahead from output 9. The measured paired medians stayed ahead from the first output in both process orders. Both guarded parity arms at `c8b05cfb` then reproduced the archived continuation, committed BF16 logits and terminal state. The live run matched all 277 proposal decisions, including 232 accepts and 45 repairs, the 45 discarded-row logit digests and two ordinary suffix steps. The ordinary and live proof runs completed in 54.226 and 50.829 s with different instrumentation. The timed comparison used six fresh processes with empty private CUDA and application caches. The order was absent, loaded idle, live, live, loaded idle, absent. Each process kept its first request and one excluded repeat separate from four measured requests. All six process arms matched their 512-output archive and terminal digest.

In the two cold coding comparisons, live requests took 4.611 and 4.376 s versus 4.095 and 4.112 s without a draft. The first 512-row proposal took 609.821 and 482.950 ms. On the first repeated requests the corresponding calls took 3.131 and 3.158 ms. The recorded native-operations interval includes host dispatch and possible blocking, so it cannot attribute the delay to a single CUDA kernel. Holding all later intervals fixed, cold parity would require saving 515.775 and 264.588 ms. The two live processes produced the same extra 3,376-byte CUDA driver-cache payload and matching metadata. The loaded-idle cache did not contain that entry. The matched live-process comparisons used complete idle-derived and live-derived private snapshots in idle, live, live, idle order. Both idle-seeded runs created the additional entry, and both live-seeded runs read it without rewriting it. All four matched the frozen coding trajectory, including all 512 output IDs, verifier decisions, and the terminal state.

| Order | First proposal, idle / live (ms) | Request, idle / live (s) | Launch through first completion, idle / live (s) |
| --- | ---: | ---: | ---: |
| Idle then live | 502.377 / 477.047 | 4.341 / 4.333 | 14.700 / 16.248 |
| Live then idle | 468.410 / 537.356 | 4.275 / 4.452 | 16.829 / 16.339 |

The file access reproduced in both orders. The timing differences reversed direction, and the cache seed did not close the earlier 265–516 ms cold request gap.

The untraced first proposals charged 609.604 and 482.589 ms to the host interval after anchor-copy return and through argmax submission. The following key read took 0.122–0.272 ms. The target prefill had already retired and committed, and the verifier ran after the proposal returned. This interval includes ATen dispatch and any waits within it. A bounded Nsight Systems capture then profiled one cold and one warm proposal without adding a fence or changing the proposal schedule. The guarded process matched all 512 archived output IDs, 277 proposals, 232 accepts, 45 repairs, and the terminal state.

| Proposal | Capture wall time (ms) | CUDA API time covered (ms) | GPU activity time covered (ms) | Recorded kernels | Library-load calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 586.119 | 452.283 | 1.603 | 194 | 41 |
| Warm | 5.466 | 2.077 | 1.607 | 194 | 0 |

The activity columns measure the union of intervals in each category. CUDA API calls can overlap recorded GPU work. Both captures recorded the same kernel signatures and launch geometry, five copies and two memsets, with 201 API-to-activity correlations. The cold library-load calls covered 338.801 ms, and kernel-launch API calls covered 100.931 ms cold versus 1.123 ms warm. Cold attention and KV, hidden normalization, input projections, and MLP together occupied about 571 ms of the proposal. Similar recorded GPU activity in the two windows locates the measured delay primarily at first-use host and driver work. This single profiled trajectory provides attribution. A startup-inclusive gain from changing module loading remains to be measured. Keep MTP off by default.

A second guarded capture reproduced the same coding trajectory with CPU sampling enabled. Direct CUDA call chains remained unavailable for all 41 library-load events. Same-thread samples inside 33 events included 302 stacks with the CUDA load function and 71 with upstream ATen BF16 GEMM and cuBLAS frames. Those upstream frames appeared in nine of twelve input-projection loads and two of sixteen attention loads. Many sampled stacks had partial unwinds. The input-projection samples connect some loads to the BF16 GEMM path. Direct attribution for the larger attention and hidden-normalization costs remains open.

An independent trace replay isolated the interval from the CUDA coordinate-range launch through the BF16 causal-mask write. It lasted 112.037 ms cold and contained 85.358 ms of overlapping library-load API intervals by timestamp position. Eliminating the entire interval while holding the remaining work fixed would still leave 468.617 ms of the cold first-proposal gap. The trace establishes the positions of both library loads inside the interval. The draft also needs the first target token and transformed hidden states after target prefill commits. Preparing a prompt-only mask earlier cannot establish concurrent execution of the score-dependent masking step. Keep MTP off by default and park the mask-only cold-start candidate.


In the same two cold coding orders, target prefill through first-token selection left at most 129.0 and 121.4 ms to hide a disposable draft warmup. Even perfect overlap over those intervals would leave the live first request 386.7 and 143.2 ms behind MTP off, and launch through first completion 176.8 and 849.3 ms behind. The actual proposal needs the committed target hidden state and first token. The native draft also uses a device-wide synchronization at its return boundary. Park this overlap as a way to recover cold-request parity.

| Paired process order | Absent / idle / live decode (tokens/s) | Absent / idle / live request (s) | Absent / idle / live first request after readiness (s) |
|---|---:|---:|---:|
| Absent, idle, live | 63.08 / 61.74 / 85.79 | 8.243 / 8.419 / 6.094 | 4.095 / 4.102 / 4.611 |
| Live, idle, absent | 57.25 / 68.30 / 83.04 | 9.069 / 7.640 / 6.287 | 4.112 / 4.099 / 4.376 |

The geometric mean speedup for measured median decode was 1.406× versus absent and 1.303× versus loaded idle. Request speedups were 1.397× and 1.296×. All eight measured live requests finished faster than their corresponding repeats in either control. For the four measured repeats, the request-relative median curve stayed ahead of absent from outputs 5 and 1 across the two orders, and ahead of idle from outputs 5 and 3. Individual crossover positions varied. Both first live requests finished behind both controls. Launch to first completion was 46.252 and 47.397 s live, versus 45.946 and 46.426 s absent. This fixture supports a warm long-reply candidate. Keep MTP off by default while broader workloads and the two-draft timing run are qualified.

#### Repeat cost in the resident-pair comparison

In the same 512-output coding runs above, each process served a first request, an excluded repeat and four measured repeats. The draft-absent baseline slowed sharply. Both first requests stayed above 127 tokens/s across all four decode quarters. The excluded repeats ended at 92.28 and 61.52 tokens/s. The measured repeats were often slower from the opening quarter.

| Order, arm | First decode (tokens/s) | Excluded repeat (tokens/s) | Median repeat (tokens/s) | First request (s) | Excluded repeat (s) | Median repeat (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary first, no draft | 128.55 | 114.00 | 63.08 | 4.095 | 4.593 | 8.243 |
| Ordinary first, live draft | 114.02 | 133.31 | 85.79 | 4.611 | 3.943 | 6.094 |
| Live first, no draft | 128.17 | 94.98 | 57.25 | 4.112 | 5.489 | 9.069 |
| Live first, live draft | 120.10 | 139.22 | 83.04 | 4.376 | 3.781 | 6.287 |

With no draft, median decode grew by 4.132 and 4.948 s relative to each first request. The summed single-token work intervals grew by the same amounts to millisecond precision. Prefill medians grew by 13.3 and 9.6 ms. These are separately computed medians. Median sampled graphics and memory clocks remained 3,060 and 13,801 MHz. The application intervals include host work and device waits. They do not locate the cause inside either one.

The time to output 84 shows a similar reversal within these longer requests. The first ordinary requests reached it in 0.765 and 0.770 s, versus 1.356 and 1.218 s live. On measured repeats the medians were 1.371 and 1.568 s ordinary, versus 1.062 and 1.077 s live. The resident draft won both repeat comparisons against a slower baseline. A standalone short request has a different terminal boundary. The [fresh 84-output experiment](#fresh-process-online-draft-comparison) also uses a different pair verifier.

An independent replay matched the archived IDs and all 277 proposal decisions in each live request. At output 84, the measured repeats had verified 44 pairs, accepted 40 and repaired four. The final pair delivered outputs 84 and 85 together. Live reached output 84 sooner in seven of eight repeats matched by ordinal. In the remaining repeat it was 158 ms later. Live finished output 512 sooner in all eight.

The following calculation subtracts the measured proposal and rejected-prefix repair intervals within each repeat, keeping all other work fixed. Each column reports a separate median over the four measured repeats in that process. Ordinary first-request time is a reference for the speed of the same build before the repeat slowdown.

| Output and order | Live repeat (ms) | Proposal (ms) | Repair (ms) | Repeat excluding proposal and repair (ms) | Ordinary first request (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 84, ordinary first | 1,062 | 113 | 3.8 | 945 | 765 |
| 84, live first | 1,077 | 109 | 3.2 | 964 | 770 |
| 512, ordinary first | 6,094 | 684 | 39.9 | 5,379 | 4,095 |
| 512, live first | 6,287 | 683 | 39.9 | 5,537 | 4,112 |

Even with those costs removed, median time to output 512 exceeds the first ordinary request by 1.284 and 1.425 s. This comparison across phases tests how much the decision depends on the slower repeat baseline. A faster proposal head alone would leave most of that gap intact.

#### Short and long response crossover

In the first fresh-process order, live matched all 48 output IDs and kept target placement. Sampled memory clocks held at 13,801 MHz in both processes, with graphics medians of 3,037 MHz unloaded and 3,033.5 MHz live. The median request took 474.347 ms unloaded and 511.052 ms live. Live reached 143.72 tokens/s in the final window against 128.90 unloaded, while its rate across all decode intervals was 116.91 against 128.56. Median prefill time stayed close at 108.013 and 107.706 ms. Live's first 512-row proposal took 50.267 ms at the median, and its second output was available 53.878 ms later. The gap had narrowed to 36.705 ms by output 48. Subtracting only the initial proposal time per live trial leaves 462.785 ms at the median. This is a first-order accounting result with target work and catch-ups held fixed. Reverse order is needed before setting a latency threshold for a shorter reply.

Pairing the 512-output timestamps by repeat ordinal shows why a single latency threshold would overstate the result. Neither first live request led at any output. Both finished behind by 675.050 and 462.670 ms. Removing the first proposal alone while fixing the rest of each request would need 108% and 96% of its measured 625.057 and 482.038 ms. The repeat excluded from timing stayed ahead only from output 301 and 484, respectively. All eight measured repeats finished ahead. The paired median lead persisted from output 1 and 4 in the two orders, but the width of that spread across phases limits a crossover derived from this fixture.

The promoted ordinary path uses one-row static expert routing, while the available verifier graph uses host routing. A resident scratch verifier needs row-local route status checked for both rows before commit, ordered outputs, and rejection repair through the same sequence owner. The 296 attempts must average less than `510 / (296 × ordinary tokens/s)` seconds including proposal and repair when terminal step time is equal. That is 12.92 ms at an illustrative 133.40 ordinary tokens/s. Count unique expert records for actual proposals, including rejected work. The ordinary 519-key average does not describe counterfactual second rows. Comparing two actual drafts requires three verified rows and a corresponding prefix repair path.

The guarded two-draft shadow executed 25 recursive proposals along the same short one-draft schedule. Sixteen of the 21 eligible second proposals agreed with the target continuation. Four first-draft rejections made their second proposals ineligible. The 25 synchronized recursive calls took 54.045 ms in total. The underlying 48 output IDs and one-draft decisions matched, with 25 poison replays, 24 subsequent overwrites and the final shadow slot invalidated. The shadow made no second-draft commits or three-row target launches. Its eligible rows are the first 21 of 214 first-proposal wins from one continuation. The guarded 512-output shadow repeated those 16 of 21 matches and extended the same schedule over another 271 attempts. It matched 129 of 193 eligible later proposals, or 145 of 214 overall. The 296 synchronized primary recursive calls took 516.165 ms. All 512 target IDs and terminal state matched, and all 296 shadow replays, 295 subsequent overwrites and final slot invalidation passed. It kept the FP8 target placement and finished in 49.225 s under the guard. The later segment had a lower conditional match rate than the initial segment. The result still comes from one prompt, without a second commit or three-row target launch. A CPU walk of the validated trace reproduced the one-draft path's 296 paired submissions and one terminal step. Allowing a third output only at observed second-draft matches changed which anchors the walk reached. It used 205 recorded draft attempts and 72 ordinary steps, including 70 anchors missing from the shadow. This walk establishes an observation gap. It does not measure the routing, acceptance or elapsed time of a real three-row verifier.

The archived 48-output trace did preserve both expert routes for each verifier pair. All 16 matched second proposals had an observed next row with the same token and committed prefix. Joining those routes added 2,939 distinct layer-expert records to the two-row sets, or 183.7 per matched attempt with a range of 104–265. Of the 5,120 third-row expert picks, 2,181 were already in the first two rows' route set. That is 42.6% logical reuse on the matched attempts. The four first-proposal rejections and five second-proposal rejections have no corresponding third route in the archive. Measure both rejection cases in a real three-row run because a verified but discarded row still adds work. The replay measures logical records and does not establish memory traffic or three-row latency.

A private three-row verifier then ran real first-reject, second-reject, and full-accept cases at four consecutive short anchors, positions 765–768. It dispatched each row’s expert work individually and supported up to 24 distinct experts. The verifier matched 36 raw BF16 logit vectors against independently forced serial work, then matched the retained GDN, convolution, PLE, QSA and FP8 KV state and the following natural continuation in all 12 cases. It kept all 10,240 experts and the 7,936-row plan. Each anchor completed in its own 27.593–32.212 s guarded run with at least 7,047 MiB free. At the four selected 32K anchors, positions 32,612–32,615, all 12 outcomes and their following steps matched the same serial parity checks. Each guard completed in 34.163–38.401 s with at least 6,724 MiB free. The eight short and long anchors together check 72 raw BF16 logit vectors and 24 preserved continuations. A live coding driver then used the first proposal's hidden state for a second draft call. It invalidated that call's provisional KV row and caught up from the committed target state. The guarded run kept all 512 archived output IDs and the final logical state. Across 207 attempts, the first proposal failed 37 times, the second failed another 37 times, and both were accepted 133 times. One ordinary tail step completed the trajectory. Separate forced controls check all three repair outcomes.

Actual router picks recorded 198,720 target expert pairs and 135,960 distinct records summed within verifier attempts. Of those distinct records, 18,121 appeared only on discarded rows in their attempt. The corresponding ordinary work for the 510 committed verifier rows is 163,200 logical expert demands. Including the ordinary tail, the recorded two-draft route demanded 136,280 logically distinct records against 140,520 in the separate one-draft proof of the same outputs. The two-draft grant took 29.287 s with at least 5,012 MiB free. Raw score, route and state diagnostics ran throughout, so compare committed throughput in a matched timing pass.

Six matched fresh processes then timed absent, one draft and two drafts in opposite orders on the same host-planned package. Both draft widths reproduced the 512 coding IDs and committed state. Each process retained the first and second requests separately and measured the median of the last two.

| Process order | Ordinary / one / two decode (tokens/s) | Ordinary / one / two request (s) | One / two target verification (s) |
|---|---:|---:|---:|
| Ordinary, one, two | 63.25 / 38.04 / 31.98 | 8.211 / 13.567 / 16.111 | 12.684 / 14.882 |
| Two, one, ordinary | 65.17 / 40.30 / 35.32 | 7.970 / 12.812 / 14.588 | 11.836 / 13.386 |

Two drafts cut attempts from 277 to 207 and distinct records summed within attempts from 139,880 to 135,960. Draft work and target verification cost still rose, and adding the second draft lost 15.92% and 12.34% of decode throughput. This qualifies the host-planned schedule. The optimized resident one-draft path has a separate timing result above.

A phase budget used the exact 507 post-first committed tokens in both coding trajectories. The watched resident one-draft phases took 7.319 ms per commit. In four warm measured requests with two native drafts, draft work across 206 post-first attempts took 990.596–1,036.156 ms, including the recursive proposal. Pricing those attempts against the single-draft phase total leaves 12.984–13.205 ms per attempt for grouped target and remaining work. Separate grouped resident target timings ranged from 13.879 to 21.341 ms across four selected input anchors in two orders. The budget excludes cold startup, the first attempt, and the final ordinary tail. It sets a target for a resident native two-draft comparison on the complete trajectory.

The host frontier can now publish a repaired one- or two-row prefix from a three-row submission. Twenty-five focused model tests covered refused repairs, unchanged two-row behavior, a single QSA tail-index advance, and FP8 cache discard and append across a page boundary. The caller still has to restore the device state for the chosen cut and confirm its retirement before publishing. The tests do not exercise the three-row GPU graph. The recorded 30 GDN histories and recurrent states, their aligned control rows, and the n-gram history take 64,551,936 bytes per checkpoint under the existing allocator. A second checkpoint plus one 248,320-value BF16 score row and one selection key add 65,048,584 bytes before any change to the verifier graph's other scratch. This is a layout subtotal, not a device admission result.

A separate QSA byte-layout replay covered both tail slots, all four start positions within an index block, and each of the three retained lengths. It matched all 48 cases and 120 continuation rows, and detected 16 cases with a required operation omitted. The proposed device plan reuses the two existing tail slots. At a start position two rows into the block, it saves one 256-byte raw key per QSA layer before projection scratch is reused. Retaining only the first input at that position also restores the two preceding keys from the committed tail. Across ten layers these copies total 2,560 bytes to save and a conditional 5,120 bytes to restore. The isolated Rust build passed 22 QSA descriptor checks and 14 host tracker checks. A host execution of the pinned CUDA tail and pooling bodies passed all 48 cases, 192 continuation rows, and 16 omitted-operation negatives. The GDN and n-gram operation lists passed 33 focused Rust tests across checkpoint layout, recurrence, and history copies. The CPU proofs covered layout and host tracking.

A private live grouped-resident verifier compared each retained final hyperconnection row with the ordinary singleton reference. Each row covered 16,384 raw BF16 bytes. It matched the one-row repair at anchor 515, the two-row repair at 519, and the three-row full accept at 512, including a second full accept in the same owner. All retained score rows and logical state matched their ordinary references. Owner readback refused an old generation, an unrelated owner, and a width reaching into discarded rows. The repeated full accept matched at the same logical frontier even when the physical QSA slot changed. No draft model was loaded for this proof. The [matched resident proof](#matched-resident-verification-at-a-short-output-limit) then exercised the draft on the full 84-output trajectory.

#### Five live two-proposal checks

A separate resident run loaded the native draft. It took the actual 512 shifted coding inputs and then consumed only the confirmed target rows from each preceding visit. At positions 512, 515, 516, 519 and 521 the target retained 3, 1, 3, 2 and 3 rows. The two repairs discarded three rows in total. The final target frontier was 524. The last draft call read only through 521, leaving three newly committed rows for a possible next call.

The first output plus the twelve retained rows matched all 13 ordinary IDs and BF16 score hashes. All 15 speculative score hashes, including the discarded rows, matched the archived two-proposal reference. The run checked the retained hyperconnection rows and logical state against ordinary execution at each cut. Before each of the four continuing calls, the diagnostic replaced the discarded recursive draft KV row with invalid data. Each call overwrote that row with finite keys and values and preserved the earlier prefix bit for bit.

**Space-time framing.** The next proposal needs the rows the target actually committed. Verifying the physical KV overwrite distinguishes a valid repair from merely advancing a counter. Diagnostic copies and injected invalid rows exclude this run from timing comparisons.

#### Matched resident verification at a short output limit

A single runner used the same 512 coding tokens and an 84-output limit for ordinary decoding, one proposal and two proposals. Prefill supplied the first output. After 83 decode rows, every path matched all 84 IDs and BF16 score hashes, the 595 committed hyperconnection row hashes, the three frontiers at 595 and all 141 logical state spans. Across all 3,320 committed layer visits, both verifiers matched the ordinary ordered expert IDs. The one-proposal audit also checked the BF16 coefficients.

| Proposals | Verifier attempts | Singleton steps | Records on retained rows | Extra on discarded rows | Total records | MiB per decode output |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 83 | 26,560 | 0 | 26,560 | 541.25 |
| 1 | 43 | 1 | 21,043 | 793 | 21,836 | 444.98 |
| 2 | 32 | 2 | 18,921 | 2,636 | 21,557 | 439.30 |

One proposal succeeded 39 times and needed four repairs. Two proposals retained three, two or one rows on 20, nine and three attempts respectively. That gives 49 accepted proposals and 12 repairs. Across 31 transitions, the next call overwrote the invalidated recursive KV slot. Incorrect window widths and stale windows were refused.

**Why the ranking changes.** The first 32 two-proposal attempts matched the [longer trace](#one-and-two-proposals-on-the-same-coding-positions) through position 592. At 593 only two output positions remained. The short run used a singleton costing 320 records. The longer trace tried three rows, retained one and charged 694 records. That 374-record difference turned a 95-record excess into a 279-record saving. At 594 both short speculative runs used a singleton.

**Space-time framing.** The second proposal saved 1.28% of the logical records versus one at this cutoff. This counts a shared expert once per layer and invocation. Physical reads can repeat, and draft work and repair still take time.

**Separate timing runs.** Three fresh processes ran ordinary, one proposal and two proposals in that order without the diagnostic copies or injected KV corruption. Each repeated the corresponding audited decisions and terminal state. Decode rates use the 83 outputs after prefill. Target times include submission, completion, singleton work and any repair. They measure host-visible intervals.

| Coding, 512 + 84 | Ordinary | One proposal | Two proposals |
| --- | ---: | ---: | ---: |
| First draft call (ms) | — | 421.445 | 436.713 |
| Later draft calls in total (ms) | — | 113.693 | 172.779 |
| Target (ms) | 651.884 | 487.757 | 472.342 |
| Repair portion of target (ms) | 0 | 1.128 | 3.467 |
| Decode (tokens/s) | 127.31 | 81.13 | 76.71 |
| Request (ms) | 772.045 | 1,143.973 | 1,201.979 |
| Startup through response (s) | 37.647 | 38.206 | 41.857 |
| Startup through cleanup (s) | 37.802 | 38.322 | 41.992 |

Two proposals saved 15.414 ms of target work versus one and added 74.355 ms of draft work. The request took 58.006 ms longer. Replacing each first draft call with that path's later mean of 2.707 or 5.574 ms would put one proposal 46.811 ms ahead of ordinary and two just 1.206 ms ahead. This estimate holds every other cost fixed. Only the [separately warmed coding request](#a-short-coding-turn-after-512-outputs) measures a real repeat with the resident one-proposal draft. Keep ordinary for first requests and leave two-proposal drafting off.

### Tiled QSA selection proof

A CPU merge of local top-512 lists returned the full reference set in ascending block ID order for all 657 selecting rows of the archived layer-3 score fixture, including 16 cutoff ties. It also passed 528 synthetic comparisons through 65,536 visible blocks, including future positions filled with invalid high scores. The ordering used higher score, then lower block ID. The CPU proof clamps scores to match device selection, excludes incomplete and future blocks, and uses recorded scores as input.

For 2,048-block tiles at a 32K boundary, the projected global intermediate is 16 KiB per row as 32-bit scores plus IDs, compared with 32 KiB for the full score row. At 128K the corresponding sizes are 64 and 128 KiB. These bounds exclude tile-local score staging, merge reads and launch cost. A separate read-once selector staged 8,192 score keys in shared memory and kept the existing radix passes and output order. It matched the promoted kernel and independent ranking reference in all 200 device checks. Across one and 128 query rows with tied and signed score distributions, median differences stayed within 0.02 microseconds. The candidate increased shared memory from 1,164 to 33,932 bytes per CTA. Reject standalone shared staging.

The two-stage CUDA selector retained the top 512 candidates per 2,048-block tile, then merged them in block ID order. It passed 150 device cases covering ties, nonfinite scores, causal tails, nonzero row offsets and intermediate candidate ordering. Timings compare the full-row selector with both candidate launches on the same precomputed scores.

| Visible blocks | Query rows | Median µs, tied control to tiled | Median µs, signed control to tiled |
|---:|---:|---:|---:|
| 8,192 | 1 | 8.244 → 10.233 | 8.180 → 10.225 |
| 8,192 | 128 | 10.221 → 20.523 | 8.243 → 20.459 |
| 32,768 | 1 | 18.410 → 12.270 | 24.612 → 12.334 |
| 32,768 | 128 | 18.476 → 55.296 | 26.604 → 55.296 |
| 65,536 | 1 | 28.619 → 14.317 | 45.751 → 18.411 |
| 65,536 | 128 | 29.897 → 102.399 | 49.176 → 100.368 |

The operator supports a long one-row follow-up. The current experiment still materializes the full score matrix and adds tile candidate scratch. It excludes score production, attention and context request time. Use the promoted selector for short and multirow cases. Test the switch near the 128K fixture's approximately 32,000 visible blocks and verify exact model continuations before changing serving.

A crossover sweep with the same kernels again passed 150 cases. At 12,288 visible blocks the timing arms were within 0.04 µs. At 16,384 blocks the signed and positive distributions improved and ties were even. From 20,480 through the remaining tested widths all three distributions favored tiling. At exactly 32,000 blocks, median tied, signed and positive lognormal times were 16.714 → 12.271, 24.554 → 12.336 and 24.556 → 12.332 µs. A scratch model comparison selects only eligible one-row decode at 32,000 visible blocks or more. The archived 128K fixture reaches 32,000–32,015 blocks and should exercise 630 calls across the ten QSA layers.

Both scratch model pairs matched all 64 continuation IDs, kept FP8 KV and every expert resident, and verified 630 eligible calls per run. The candidate used tiling for all 630. With baseline first, decode measured 98.18 → 115.93 tokens/s and TTFT moved from 13.720 to 13.105 s. In reverse order, decode measured 116.62 → 108.12 tokens/s and the full request moved from 13.768 to 13.822 s. The switch applies after the first token in both pairs. Keep the promoted serving selector. The long singleton operator result still supports testing tiling when score production or scratch usage changes.

A private fused score and selection prototype compiled for SM120a with 62 registers per thread, 29,836 bytes of shared memory and zero spills. It keeps only 65,536 bytes of tile winners for a long singleton and reduces score production from 500–501 to 16 CTAs. The stock path materializes 128,000–128,128 bytes of scores at the same positions. A CPU replay matched ordered selections for all 657 archived selecting rows, including 16 cutoff ties. The guarded GPU check matched exact score bits and ordered IDs on 651 archived selecting rows, 63 long positions with resampled BF16 keys, and 20 boundary fixtures. It also checked the fused arm with its debug output disabled. Across 32,000 and 32,015 visible keys, complete score and selection medians were:

| BF16 key input | Stock µs | Materialized tiled µs | Fused µs |
|---|---:|---:|---:|
| Resampled | 28.718–28.720 | 18.411–18.414 | 22.453–22.505 |
| Tied | 18.411–18.473 | 14.381–14.383 | 18.472–18.476 |

Fusion took 22–28% longer than the materialized tiled chain across the four cases. The experiment compares warm GPU operator chains and excludes attention and serving overhead. Keep the promoted serving selector. A future prefill path needs an independent improvement in workspace or request time.

The same-kernel prefill trade-off differs from the singleton. An accounting replay of the verified serving chunk shapes modeled 10,550 total score and selection launches across the ten QSA layers at 128K with the current 16 MiB score slab. An 8 MiB slab raises that count to 20,950, and 4 MiB raises it to 41,910. At 64K the counts are 2,770, 5,470 and 10,850. All three slab sizes write the same number of causally visible scores. The launch counts describe prefill only and exclude attention. Prefill still sets the model's score allocation.

The current scheduler sizes every score row in a chunk against the final visible-block count. The scorer already stops at the end of each tile. A private CPU comparison used each tile's own end to size both the score producer and selector, then fit the largest available query-row tile at 16 MiB. Across the ten QSA layers, modeled prefill launches dropped from 2,770 to 2,510 at 64K and from 10,550 to 10,010 at 128K. The count of logical FP32 scores and singleton launches matched the baseline. The CPU checks covered causal bounds, cutoff ties, invalid slabs, and mismatched score strides. A guarded direct-CUDA comparison then matched bitwise valid FP32 scores for all 24,749 scored rows in seven cases with synthetic BF16 inputs. All ordered IDs, counts, cutoff ties, poison checks, and buffer canaries matched. Actual score-plus-selection calls fell from 16 to 12 on the early wide span, from 122 to 118 on the late wide span, and from 60 to 56 on the 64K tail. The 128K tail and both long singleton cases kept their original launch counts. Both arms used the same buffers and native kernels. In the normal full-engine request path, both 128K audit arms matched all 64 archived IDs, the exact prefill and decode quanta, FP8 KV placement, and all 10,240 resident experts. Neither arm moved experts during measurement. The audit counted accepted score and selection operations and checked their retirement. The prefill totals were 10,550 stock and 10,010 with the tile-local stride. Both processes released their tracked allocations. The audited runs establish parity and launch counts at 128K.

Four guarded timing runs disabled count collection and preserved the same archived IDs, quanta, and resident placement. Each order ran in separate processes.

| First arm | Stock → local prefill (s) | Stock → local request (s) | Request time change |
| --- | ---: | ---: | ---: |
| Stock | 12.432 → 12.479 | 12.985 → 13.020 | +0.27% |
| Local | 12.276 → 12.438 | 12.819 → 12.977 | +1.23% |

The lower launch count did not improve 128K request time in either order. Keep the stock path at 128K. Both 64K serving audit arms matched the archived output and placement with zero measured expert movement. They observed 2,770 stock and 2,510 tile-local prefill launches. Four separate 64K timing processes disabled count collection and matched all 128 archived output IDs, prefill and decode quanta, FP8 KV placement, and all 10,240 resident experts. Neither arm moved experts during the request.

| First arm | Stock → local prefill (s) | Stock → local request (s) | Request time change | Stock → local decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| Stock | 6.087 → 6.065 | 7.153 → 7.161 | +0.11% | 119.16 → 115.89 |
| Local | 6.100 → 6.127 | 7.174 → 7.224 | +0.71% | 118.34 → 115.74 |

Prefill time moved in opposite directions across the 64K orders. Full request time did not improve in either order, so keep stock at 64K.
