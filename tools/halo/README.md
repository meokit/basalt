# USB4 expert worker for the Flash 1214 IQ2_XXS pack

[Fork TODO and benchmark notes](../../FORK_TODO.md)

Opt-in Linux decode path for this fork. Default serving remains local.
The two Linux machines need exclusive access to an existing DSX tbstream
device on each end. No driver or privilege changes are needed. The application
protocol differs from DSX. Stop other clients and workers before opening
the devices. Use only on a trusted point-to-point link.

## Setup

Copy this directory to both machines. Run commands from that directory.
Set LLAMA_DIR to a llama.cpp tree (default ~/llama.cpp). The worker uses
its GGML quantization tables and ROCm hipcc for gfx1151. The checker links
the host's built libggml-base from build/bin.

1. On Halo run `bash build.sh worker` and `python3 stage.py receive` in
   a directory with space for the 146.1 GiB expert section.
2. On the CUDA host run `bash build.sh check` and
   `python3 stage.py send /path/to/flash1214.basalt`.
   Wait for the receiver to verify both SHA-256 checksums. Staging
   creates new files only. Use a fresh directory for another pack.
3. On Halo run `./halo-worker 64`. For optional warmup pass a second
   argument naming a text file with one zero-based layer and expert ID
   per line. Each mapped slot is sized for its current expert.
   Slots are allocated on demand and replaced in LRU order. At 64 slots
   the mapped pool uses up to 737 MiB. A miss performs a synchronous
   local file read. Choose a larger pool for sustained use.
4. On the host run `timeout 120 ./halo-check /path/to/flash1214.basalt`.
   Stop the worker with Ctrl-C after testing. Restart both processes
   after an interrupted transfer to avoid reusing partial frames.

## Use from the CUDA server

Build the fork with the deepseek41 model enabled and install its locked
Python environment. Use a v2 Flash 1214 pack with the v5 experts layout
and a single whole-model tier (tested with two GPUs in peer mode).
Use the same executable, model, prompt settings and GPU/RAM budgets for
both runs. The pack stays on the CUDA host.

1. Start an ordinary server with `BASALT_HALO_EXPORT=/absolute/path/to/list`
   and `bin/basalt serve --config /path/to/config.json`. The export path
   must be new. Wait for the model to load. The file lists experts absent
   from the local GPUs and RAM at startup. Run the baseline, then stop it.
2. Copy the list to the worker directory on Halo. For the measured 10,040
   entries run `./halo-worker 10100 list`. Wait for the preloaded message.
   The slot limit is 11,600 and the mapped weight budget is 111 GiB.
   Direct Q8 batches of up to four rows stage IQ codebooks in LDS for
   five or more distinct assignments without reuse outside layers 10–19.
   Grouped reuse and Q2_K down projections keep their existing kernels.
   Allow extra memory for ROCm and the OS. For a smaller pool omit the
   list or supply a subset. File reads on a miss can dominate latency.
3. Start the host with `BASALT_HALO=1 bin/basalt serve --config /path/to/config.json`.
   Leave the export variable unset. Check the engine log for `[halo]`
   requests and the worker log for misses. Regenerate the list if placement
   changes. A stale list affects performance, not the requested IDs.
4. With alias flash1214 and port 18091, run
   `python3 bench.py copy:1 code:1 code:1 prose:1 mixed:4` on both builds.
   The output includes server TG timings and end-to-end throughput.
   Restart the worker after the engine disconnects.

The host submits file-tier misses before local scheduling and gathers
the results at the host join. The original serial mode processes each
additional token row in order. Use the modes below for multi-row windows.
The separate-row mode returns one unweighted vector per requested expert.
The original CUDA sum applies the routing weights exactly once. A failed
exchange fails the request; restart the engine and worker to resynchronize.
No large-chunk prompt processing path is redirected. The prompt tail can
use decode windows and thus invoke Halo.

## Batch modes

Set `BASALT_HALO` on the CUDA server. Rebuild both endpoints before using
the new request types. The worker selects the path from each request.

| Value | Host request | Worker math |
|---|---|---|
| unset or 0 | local engine | no remote work |
| 1 | one token per transfer | original FP32 |
| batch | up to 32 active tokens per transfer | batched FP32 |
| q8 | up to 32 active tokens per transfer | Q8_1 MMVQ |
| mmq | up to 32 active tokens per transfer | Q8_1 grouped MMQ for repeated experts |

The batch frame contains only tokens with remote work. Each token names
1–6 experts. By default the response is one contiguous collection of unweighted
rows in token-major order. Reserve at least as many worker slots as
active pairs (192 covers the largest frame). With `BASALT_HALO=mmq` the worker groups pairs
by expert within a layer and a frame. Each wave processes one output row
and accumulates up to eight token columns. It unpacks each weight fragment
once per tile for Gate, Up and Down. Each token keeps its own activation
and output. A nine-token group uses an eight-column tile and a singleton.
The worker dispatches a smaller kernel when the widest group in a frame
has at most four tokens. Groups of three use a three-column tile.
Frames with no repeats fall back to MMVQ. The number of rows returned
across USB4 stays the same. Large prefill chunks still use the local path.

In peer GPU mode, Flash 1214 can route up to 16,384 tokens from one
prompt together. Both halves then share expert weight loads at each
layer. Attention runs in smaller blocks and borrows the routed output
buffer before the FFN starts. The FFN accumulates each launch into FP32
token outputs, so rounding can differ from a single final reduction.
The planner selects a smaller window when memory is tight. This path
does not combine prompts from different clients.

Both Q8_1 paths expand IQ2 and IQ3 sign bits with packed integer
arithmetic on gfx1151. This relies on the nonzero magnitudes in the
GGML IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS grids.

At disconnect the worker prints an expert multiplicity histogram per
active token count. For multiplicity m, the entry counts groups of m
uses. Such a group needs ceil(m / 8) weight tiles in grouped mode.
This is a count of logical reads, not a hardware bandwidth counter.

Q8_1 quantizes the normalized activation and the SwiGLU intermediate in
32-value groups inside the worker. Wire activations and outputs remain
FP32. This mode changes numerical results. It uses the six GGML dot
products in vecdot.hpp and a Wave32 MMVQ loop adapted for discontiguous
weights. It does not require hipBLAS. See the embedded MIT license.

For a controlled comparison set `HALO_SESSIONS=3` on the worker to reuse
the loaded expert cache across three sequential host connections. This
counts stream opens, including a checker connection. Default is one.
After a transport error restart both endpoints.

For a standalone test start `./halo-worker 192` then run
`BASALT_HALO_CHECK_BATCH=1 ./halo-check /path/to/flash1214.basalt`.
The checker compares FP32 paths exactly and reports Q8_1 relative L2
error. It also compares grouped results against MMVQ element by element,
including all-distinct and repeated routing. It alternates timed MMVQ
and grouped requests at 1, 4, 8, 16 and 32 tokens with partially overlapping
(pattern 0) and highly shared (pattern 1) expert sets. Pattern 2 tests
low overlap at five layers with four tokens and 18 routes to 15 experts.
These timings include the USB4 round trip.

## Interface

wire.hpp defines a synchronous little-endian FP32 request for a single
token, one layer and 1–6 routed experts. Supply the first eight bytes
of the expert section digest, a sequence number, layer-specific SwiGLU
limit (zero disables clipping), expert IDs, routing weights and the
5120-element normalized input. The reply contains a weighted sum, echo
sequence and cache miss count. The model ID detects accidental mismatches
and does not authenticate the peer.

The worker supports the mixed GGML formats in the v5 expert layout for
this pack. It uses full-precision activations. The host checker compares
against CPU GGML dequantization and double accumulation. This does not
establish parity with the CUDA engine's quantized activation path.
Warm timings include the USB4 round trip and two HIP launches.

The checker exercises all 40 layers with deterministic random activations,
including clipped and unclipped cases. Use six cache slots for the eviction
test. The final repeat of layer zero must match the initial response exactly.
The timing loop uses layer 25 with 10 warmups and 100 samples per width.
The worker exits on stream EOF. Start it in a shell with render group
access and the ROCm libraries available. For a non-system ROCm installation
set `LD_LIBRARY_PATH=/opt/rocm/lib` if needed.

Tested with the 0.10.0 Flash 1214 UD-IQ2_XXS pack, llama.cpp revision
`ebd048fc5e4b43ec4e0b4abe0b9bf66e1724dad0` on the worker and
`52d42686560a9e8f441f9b9780c8890c37d2802d` on the checker.

### Mapped batch I/O on Strix Halo

The HIP worker uses mapped host buffers for batched requests and replies
by default on gfx1151. Set `HALO_DIRECT=0` to force staged copies or
`HALO_DIRECT=1` to force mapping. Other architectures default to copies.
Check `direct=1` in the worker startup log to confirm mapping.
The GPU reads the packed input directly and writes each expert row into its final reply slot. The worker waits for the
stream before transmitting and reuses the buffers after the blocking write.
This preserves the batch wire format and arithmetic. It does not map
memory across USB4. The single-request checker does not exercise the
batch path.

Build with `bash build.sh io-test` and run `halo-io-test` from the staged
model directory to compare copied and mapped results byte for byte across
all layers, batch formats and widths 1, 2, 3, 4 and 8. Both unique and
repeated expert assignments are covered. No stream is opened.

### Four-row pinned expert fetch

`BASALT_HALO_FETCH=2` keeps the one-expert rule below and allows a
second main GPU transfer when five or more pinned misses qualify in the
same layer. This is experimental. Use `1` to retain the original transfer
limit.

When combining fetch and `BASALT_HALO_SUM=1`, rebuild the host with
the fix that preserves the reply mode across mask queries. Earlier
four-row results with both options enabled are invalid because the host
could apply routing weights twice and read rows the worker never sent.

On the host, set `BASALT_HALO_FETCH=1` alongside `BASALT_HALO=mmq` to
allow one pinned CPU expert to run on the main GPU in a four-row window.
When the file tier is open, this needs at least three eligible misses,
no other local misses and no pending file reads in that lookup. The
normal GPU slot rules still apply. The switch tests window width, so it
also applies to four-row verification windows. Leave unset for the
original placement policy. Routing and top-k are unchanged. Moving a
dot product between CPU and GPU can change rounding and generated tokens.

### Small batch kernels on gfx1151

Mapped Q8/MMQ batches with up to four token–expert pairs fuse gate/up,
SwiGLU and Q8_1 packing unless MMQ is sharing a weight tile. Each fused
block produces one 32-value group using 512 threads for one or three
pairs and 256 for two or four. The unfused projections and down kernel
use 64 threads per block for up to four input rows.

Set `HALO_SPIN=1`
to request HIP active waiting during GPU synchronization. This can reduce
latency for single-expert calls at the cost of extra CPU use. It does
not change the blocking USB4 read while waiting for the next request.

### Single-row expert admission

Set `BASALT_HALO_FAST_ADMIT=1` on the DeepSeek 4.1 host alongside
`BASALT_HALO=mmq` to let a pinned CPU expert compete for GPU residency
after three uses in the file-backed tier, instead of twelve. Existing
victim protection and promotion limits still apply. Only single-row
windows use this threshold. Usage counters and resident experts are shared
with later requests. A change in compute device can change rounding and
generated text. Leave the option unset for the original policy.

### Dynamic CPU/Halo placement

Set `BASALT_HALO_RESIDENT` on the host to a local copy of the exact
two-column preload list used by the worker. Unset it to retain static
placement. Use `BASALT_HALO=mmq` and restart the host engine when changing
the list. The worker protocol is unchanged. No driver changes are needed.

For a host with 37 peer GPU homes, 90 RAM homes and 16 main GPU copies
per layer, derive a list from the complete expert profile used by the
engine. The main copies already have a home, so local coverage is 127.
To reserve the first 53 ranks for the GPUs and duplicate the next 13,
run this in tools/halo.

```sh
python3 preload.py /path/to/workload.prof --local 127 --skip 53 > hot.list
```

This also includes all 257 file homes per layer. Use the same file on
both machines. Run `halo-worker 10800 hot.list` in the staged directory
on the peer, and set `BASALT_HALO_RESIDENT=/path/to/hot.list` on the
host. For the previous contiguous preload, use `--skip 114`. Recompute
the list for a different profile or home count. Verify the engine's
reported placements after startup. The list describes initial residency.
Any reported worker cache miss disables optional moves for the rest
of that engine session because the worker can evict a listed expert.
Mandatory remote rows continue as usual.

The host applies the DSX peer cost model before the optional pinned GPU
fetch for windows up to 16 rows. For each possible number of duplicated
CPU experts moved to Halo, minimize the larger predicted branch time.
Ties retain more local work. Estimates depend on layer, token count and
unique expert count. The model uses the DSX service's 80% single and 70%
batch remote cost factors plus a separate-row transfer allowance because
Basalt returns individual FP32 rows. This is a heuristic, not live
timing feedback. Existing GPU assignments, file reads and pruned rows
are excluded. Each selected expert moves with all its routed tokens.
Top-k, route order and the sum on the main GPU stay intact. CPU and HIP
arithmetic differ, so generated text can change.

The periodic `[halo-balance]` counters count unique candidate assignments
and moves, not token rows. Run `bash build.sh balance-test` for an offline
CPU test of the placement policy.

### Experimental feedback

Set `BASALT_HALO_ADAPT=1` together with a matching `BASALT_HALO_RESIDENT`
manifest to adjust the relative Halo cost. The default keeps the fixed
DSX factors. Each layer and window width tracks its own state in memory.
On eligible windows with work on both branches, the host alternates
join order and times only the second join. A longer CPU tail lowers
the predicted relative cost of Halo, allowing more moves. A longer Halo
tail raises it. The Halo tail includes receiving and copying the reply,
so this measures host-visible delay and can overestimate GPU latency.
Alternating the order can also delay draining a ready reply.

Every 16 samples the controller adjusts by at most five percentage
points within [-25, +30] of the initial factor. It ignores the first
8 microseconds and clips excess delay at 160 microseconds. Look for
`[halo-adapt]` every 64 samples per bucket. State resets at engine exit.

### Weighted MMQ replies

Rebuild both endpoints before setting `BASALT_HALO=mmq BASALT_HALO_SUM=1`
on the CUDA host. The option defaults to off. Windows of up to 32 tokens
use a compact reply when at least one token routes to multiple Halo
experts. The host publishes FP32 routing weights before the token IDs.
The worker runs the ordinary MMQ path, then its CPU weights and sums
the FP32 results in place. It returns one 20 KiB row per active token.
CUDA counts that row once and assigns zero weight to the other remote
lanes. All local expert weights stay unchanged. Summation order differs,
so text generation can diverge. Larger windows and windows with no
repeated destination token keep separate replies.

Use `BASALT_HALO_TIMING=1` to compare inbound bytes and host receive
time. Receive time includes waiting for the worker. It does not measure
USB4 latency alone. Run `bash build.sh balance-test` for CPU compaction
tests and `bash build.sh io-test` followed by `halo-io-test` from the
staged model directory for real HIP output comparisons.

For a CUDA host with GFNI and AVX-512 VBMI such as the 9950X, configure
the native build with `-DBASALT_IQ_GFNI=ON` to use the existing GFNI
sign decoder. Keep that option off for binaries deployed to CPUs without
GFNI. It is independent of the worker and reply format.

### Offline worker profile

Build with `bash build.sh profile` on gfx1151. Run from the staged
weight directory with `HALO_ROTATE=1 /path/to/halo-profile 12 > run.csv`.
This needs no USB4 endpoint. It preloads 32 experts per layer and rotates
IDs between calls while preserving the requested multiplicity. Unset
HALO_ROTATE to repeatedly use the same weights. Inputs are synthetic.
Each shape alternates staged and mapped I/O with and without HIP events.
The direct path also changes block geometry and can fuse hidden quantization.
Avoid concurrent workloads when measuring.

All durations are microseconds. For latency use events=0 wall (worker
batch through output completion) plus reduce (CPU weighted sum). These
exclude disk loading and USB4. For events=1 the host clock splits wall
into prep, h2d, submit and join. The blocking join includes outstanding
GPU work and the staged output copy. GPU events span input quantization,
gate/up with SwiGLU, hidden quantization and down projection. These
intervals overlap the host clock. They include event overhead. On mapped
non-grouped batches with up to four pairs, hidden quantization is fused
into gate, so the hidden interval only measures marker overhead. The
normal worker compiles without markers.

### Paired gate and up projections

Set `HALO_PAIRED_GU=1` on a mapped worker to test this path. It defaults
to off. Q8 batches with up to four active tokens interleave gate and up
accumulation when each expert is used once. The two projections share
the input pointer and preserve the original accumulation order within
each dot product. This applies to both fused and standalone gate kernels.
MMQ frames with shared experts keep their grouped kernel. The staged
path remains the reference for the bytewise I/O test, which also covers
three distinct experts per token to exercise the standalone kernel.

### Bounded USB4 polling and experimental workers

The host accepts `BASALT_HALO_POLL_US=600` to spin on nonblocking reads
for at most 600 microseconds per response before sleeping in poll.
The worker accepts `HALO_POLL_US=600` after a reply. Both default to
zero and are capped at 2000. They poll driver events, not remote memory.
Increased CPU use may outweigh the benefit. Keep the usual HIP kernels
for the default worker.

To build the optional USB4 ring backend, point STRIX_RDMA_DIR at the
[strix-rdma checkout](https://github.com/meokit/strix-rdma/tree/fix/stream-iter-accounting)
and run `bash build.sh worker-dma`. Use `HALO_DIRECT=1 HALO_DMA=1` on
the worker only. Apply the iterator accounting patch on both machines
first. The host must send each batch as one write, with full non-final
frames. A fragmented request fails closed. RX remains posted to the
application until computation completes. Wraparound and reduced replies
use staging as needed. The experimental DMA worker may regress wide
requests. Use `HALO_DMA=tx` with `HALO_DIRECT=1` to stage inputs and write eligible
output rows directly to the TX ring. Wrapped replies and CPU reductions
use the copy path. Leave HALO_DMA unset for stream I/O.

`HALO_PERSIST=1` selects a cooperative wave32 grid for mapped Q8 MMVQ
with at most four pairs, without reuse or paired projections. It cannot
be combined with HALO_DMA. Cache misses and other paths stop the grid.
Use `bash build.sh resident-test` and run resident-test from the staged
expert directory to compare output bytes and time against ordinary
launches. The resident grid was slower with real expert matrices on the
test APU. Do not size it to the theoretical occupancy limit.

Build the host RPC benchmark with `bash build.sh latency`, then run
`./latency PACK.basalt samples.bin` against a dedicated worker with at
least 64 slots. It reports median, p95 and p99 for each shape and saves
one reply in ten for comparison across variants.

### Experimental single-token lookahead

On Linux with DeepSeek Flash (40 layers, 5120 channels, 384 experts, top 6),
use a matching worker, BASALT_HALO=mmq and BASALT_HALO_RESIDENT pointing
to the worker's fixed residency list. Set BASALT_HALO_LOOKAHEAD to four
available logical CPU IDs, e.g. `22,23,30,31` on our 9950X. Unset to disable.
This path excludes pipeline splits, lossy routing and draft sessions.

A fused router keeps the current FP32 gate and estimates the next layer
from the same input with packed INT8 gates (~73 MiB extra per session).
Four helpers read one predicted pinned expert in 4 KiB stripes. The unused
last request ID can carry two 9-bit predictions for resident Halo slots.
The worker delays these reads by 115 us after returning the current result.
The scheduler uses estimated warm/cold costs from the 9950X and gfx1151
pair in place of adaptive feedback for single-token steps. Both the delay
and the cost table are hardware specific. Predictions never supply actual
router decisions. Moving work between devices can change rounding.
