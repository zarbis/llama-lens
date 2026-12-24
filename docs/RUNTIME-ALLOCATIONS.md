# RUNTIME-ALLOCATIONS — what the budget table's runtime line items cost

Under **`RUNTIME`**, two rows are derived from llama.cpp source + model
parameters, and two more are stated by the log itself:

- **SSM Scratch** — derived: GGUF header's `ssm.state_size` + `ssm.group_count`
- **cuBLAS Workspaces** — derived: the log's `system_info` line (`CUDA : ARCHS`)
- **`Compute Buffer`** — stated: one row per context, from that run's
  `sched_reserve` records
- **`Nextn Buffer (h_nextn)`** — stated: from its own `h_nextn buffer size` record

Both derived rows are **static maxima**, not measurements: their cells print
`<=`, and the mark carries up its column to the parent and `TOTAL`. The dynamic
remainder — attention f16, matmul temps, 1.05× overhead, n_tok-dependent
buffers — stays grey: no row.

None of the four appears in the fit line at all: `fit_memory_breakdown`'s
columns are the model's tensors, the cache, and one context's `galloc` buffer.
That is why they sit under the same parent as the compute buffers without being
added into them, and why a live `nvidia-smi` reading exceeds a single fit line's
`compute` by the pool, the workspaces, and — for a speculative run — the second
context's whole buffer.

> **Source pointers are pinned by symbol, not line number.** llama.cpp's line
> numbers drift as the checkout evolves, so every citation below names a
> function, struct, or constant instead — identifiers that survive edits. The
> "Source line pointers" table at the end lists them in one place.

---

## SSM Scratch

| Fact | Value | Source (symbol) |
|---|---|---|
| what it is | per-layer SSM scan buffers: CB, X_dt, C_s, M, B_w | `ssm_scan_ssd_f32_cuda` (`ggml/src/ggml-cuda/ssm-scan.cu`) |
| size formula | 5 static buffers per layer, 1.05× + 256-byte align, × n_layer | `look_ahead_size` (`ggml-cuda.cu`), `SSM_SSD_CHUNK_SIZE = 256` (`ssm-scan.cu`) |
| head_dim | `inner_size / head_count` (e.g. 6144/24 = 256), **not** `embedding_length / head_count` | `ssm_scan_ssd_f32_cuda` (`ssm-scan.cu`) |
| presence check | GGUF header has `ssm.state_size` AND `ssm.group_count` | `llama_lens.py` |
| excluded from the row | the 2 n_tok-dependent buffers (`dt_sp_buf`, `cs_buf`, ~0.2 MiB/layer) — the dynamic remainder | `ssm_scan_ssd_f32_cuda` (`ssm-scan.cu`) |

The figure sizes one pool for the **largest** layer, so a run with smaller layers
holds less: hence `<=` on its cells.

---

## cuBLAS Workspaces

| Fact | Value | Source (symbol) |
|---|---|---|
| what it is | per-stream cuBLAS scratch buffers, allocated lazily on first cuBLAS call per stream | `cublas_workspaces` / `cublas_workspace_sizes` (`ggml/src/ggml-cuda/common.cuh`) |
| size formula | `GGML_CUDA_MAX_STREAMS × (32 MiB if cc >= GGML_CUDA_CC_HOPPER else 4 MiB)` — `GGML_CUDA_MAX_STREAMS` is 8; per-stream size set by compute capability | `common.cuh` |
| cc source | the log's `system_info` line (`CUDA : ARCHS = 1200` → cc 12.0) | `llama_lens.py` (`RE_SYSINFO`) |
| why the fit misses it | the fit is computed at load time, before any stream is created | — |

The row is the maximum: 8 streams × 32 MiB. A live reading shows less until all
8 streams exist, and 0 if none do — hence `<=`.

---

## Buffer pool

| Fact | Value | Source (symbol) |
|---|---|---|
| what it is | temporary compute allocations: attention f16 scratch, matmul temps, MoE dispatch, SSM scratch | `ggml_cuda_pool_leg` / `ggml_cuda_pool_vmm` (`ggml/src/ggml-cuda/ggml-cuda.cu`) |
| sizing | `look_ahead_size = 1.05 × size` (256-byte aligned); never releases | `look_ahead_size`, `ggml_cuda_pool_leg`, `ggml_cuda_pool_vmm` (`ggml-cuda.cu`) |
| attention f16 | `ggml_cuda_flash_attn_ext_get_alloc_size` sizes the attention scratch | `fattn.cu` |
| cap | `MAX_BUFFERS = 256` per pool; VMM pool capped at 32 GB | `ggml_cuda_pool_leg` (`MAX_BUFFERS`), `ggml_cuda_pool_vmm` |
| why the fit misses it | the pool is a runtime allocator; the fit line's `compute` is the persistent `galloc` buffer only, allocated at load time | — |

The pool grows with the workload and never releases, so it is invisible to the
load-time log: its dynamic remainder is printed nowhere. The fit line's
`compute` is the floor, not the ceiling.

---

## The Compute Buffer rows

| Fact | Value | Source (symbol) |
|---|---|---|
| what it is | one context's persistent `galloc` compute buffer — the pool's floor | `llama_lens.py` |
| one row per context | `sched_reserve` prints a device/host pair per `llama_context`; a speculative run has two live at once, split at the `creating MTP draft context against the target model` log line (`common/speculative.cpp`). Rows print `Compute Buffer (model)` / `(draft)`; a single-context run keeps the bare name | `llama_context::sched_reserve` (`src/llama-context.cpp`), its `compute buffer size =` record |
| where the number comes from | the chosen pass's `sched_reserve: <buf> compute buffer size = <MiB>` records, grouped by context; a context that re-reserves keeps the **last** figure it printed — the buffer that stayed live, not a sum of its trials | `RE_COMPUTE`, `gather_facts`'s `reserves` (`llama_lens.py`) |
| its Source cell | `log sched_reserve` — the record that sized that row | `build_rows` (`llama_lens.py`) |
| fit fallback | when the pass states no reserve (a load killed before reserving), the row falls back to the fit record's `compute` column — the log's only figure for that buffer — and its Source reads `log fit`. A row shape neither needle reads is counted and kept going, printing dashes and `log fit (N rows unread)`; a parse gap stays visible, never a category the run never allocated | `compute_specs`, `RE_FIT_ROWISH`, the block reader (`llama_lens.py`) |
| what it is NOT | not a live reading, not the pool's size, and not the fit block's `compute` column when reserves exist — a fit block states the ONE attempt it was fitting, so reading it on a two-context run puts one context's buffer on the table as the run's whole compute cost | `llama_context::memory_breakdown` (`src/llama-context.cpp`) |

These are the only place the table prints the run's buffers. The fit `model`,
`context` and `total` columns deliberately print nowhere, so no load-time number
sits next to a live VRAM reading.

---

## The Nextn Buffer row

| Fact | Value | Source (symbol) |
|---|---|---|
| what it is | the hidden-state rows a speculative run hands its draft context the target's features through — `h_nextn`, an engine handoff, not model state | `llama_context::h_nextn_dev_alloc` (`src/llama-context.cpp`) |
| where the number comes from | the log's own `h_nextn_dev_alloc: <buf> h_nextn buffer size = <MiB>` record | `RE_NEXTN` (`llama_lens.py`) |
| size formula | `ggml_new_tensor_2d(F32, n_embd_out, n_batch + n_seq_max)` — e.g. 2560 × 2049 × 4 B = 20.01 MiB | `h_nextn_dev_alloc` (`src/llama-context.cpp`) |
| placement | the device that record names: `h_nextn_dev_dev = model.dev_output()`, buffer type from that device | `h_nextn_dev_alloc`, `llama_model::dev_output` |
| when it exists | only while an MTP draft impl turns device rows on (`llama_set_embeddings_nextn_dev`, inside `common_speculative_impl_draft_mtp`), released by its destructor; if the device rows cannot be allocated, llama.cpp logs `extracting the h_nextn rows to host memory` and prints no record, so nothing appears here | `common_speculative_impl_draft_mtp` (`common/speculative.cpp`), `h_nextn_dev_alloc` host fallback (`src/llama-context.cpp`) |
| its Source cell | `log` — record-stated and resident, so cells print bare, no `<=`, no footnote item | `build_rows` (`llama_lens.py`) |
| what it is NOT | not in any of `memory_breakdown`'s sums (model, cache, MoE cache, compute): the fit block hides it in `unaccounted`. And not under `RECURRENT STATE`: a recurrent state is a memo sized from the GGUF's `ssm` fields, saved with the cache, counted in the fit `context` column — `h_nextn` is sized by batch shape and never saved | `llama_context::memory_breakdown`; `llama_memory_hybrid`'s `mem_attn` / `mem_recr` (`src/llama-memory-hybrid.cpp`) |

---

## The DRAFT / 2ND MODEL row

| Fact | Value | Source (symbol) |
|---|---|---|
| what it is | a separate second GGUF, with its own file total and tensor count | `resolve_ggufs` (`llama_lens.py`) |
| total | the GGUF file's bytes; this is not added into the main model's tensor categories | `gather_facts` (`llama_lens.py`) |
| placement | when two real model loads exist, the chosen pass's `<buf> model buffer size` records place that row's VRAM, RAM and DISK cells by the buffer label | `RE_BUFFER`, `gather_facts`, `_draft_block` (`llama_lens.py`) |
| no record | a single-pass run cannot attribute its buffer totals to the second GGUF, so its placement cells stay dashes | `gather_facts` (`llama_lens.py`) |
| its Source cell | `GGUF + log` when a placement record is present, otherwise `GGUF`; record-stated cells have no `<=` mark or footnote item | `_draft_block` (`llama_lens.py`) |
| header reconciliation | the header's `Buffers:` line still describes the first model's placement pass; the second model's own buffers are not folded into that line | `_log_lines`, `gather_facts` (`llama_lens.py`) |

---

## The LoRA adapter row

| Fact | Value | Source (symbol) |
|---|---|---|
| what it is | the LoRA adapter's tensor bytes, loaded as a separate GGUF beside the model | `llama_lens.py` (`LoRA ADAPTER` root row) |
| where the numbers come from | total: the GGUF header's tensor count; placement: the log's `<device> buffer size = <MiB>` record (a CPU variant prints `CPU buffer size` and lands in DISK) | `RE_LORA_BUF`, `RE_LORA_TENSOR`, the `llama_adapter_lora_init_impl` records |
| its Source cell | `GGUF + log` — a measured figure, so no `<=` mark and no footnote item | `build_rows` (`llama_lens.py`) |
| why it sits beside the model | its tensors never join a model's categories: a separate GGUF with its own block and total, keyed to the `loading lora adapter from` record | `resolve_ggufs` (`llama_lens.py`) |

---

## The MoE CACHE row

| Fact | Value | Source (symbol) |
|---|---|---|
| what it is | the two allocations that put MoE experts within the device's reach: the device cache (`--moe-cache-mib`) and, below it, the host tier (`--moe-cache-host-mib`) | `llama_moe_cache` (`src/llama-moe-cache.cpp`) |
| the device cache | `impl: <buf> MoE cache size = <MiB> for <MiB> of host experts, <N>% of the misses on the CPU` — the row reads its MiB and prints them in the column that `<buf>` names | `RE_MOE` (`llama_lens.py`) |
| the host tier | `impl: <buf> MoE host cache size = <MiB>[, <MiB> of it pageable]` — "an LRU in pinned RAM between the cache and the model files, for host experts that the RAM cannot hold"; the pageable tail is not read, and the fit's choice of `0` for pinned host experts is a line about the flag, not the tier | `RE_MOE_HOST`, `common_moe_cache_fit` (`common/common.cpp`) |
| why it sits beside `Experts` | both are buffers of the run's own, not a placement of the tensors' bytes, so the `Experts` row keeps the placement its layer and override records state. `--moe-cache-fit` sizes the cache to the free device memory, so it moves between runs of one config (3914.67 → 5790.43 MiB across two snapshots of one model) while the experts' 46.84 GiB do not: folded in, a cache resize printed as the experts' cost changing | `_moe_block`, `_tensor_categories` (`llama_lens.py`) |
| per context, per device | both records repeat once per context that builds a cache, and a tensor-split run states one figure per device, so the row keeps each device's **last** figure and sums over devices | `_per_device` (`llama_lens.py`) |
| its Source cell | `log` — record-stated, so no `<=` and no footnote item | `build_rows` (`llama_lens.py`) |
| what it leaves out | the direct-I/O staging buffers and the tier's slot bookkeeping state no size of their own, and the pageable part of the tier is a tail the row does not read | `moe_cache_reader` (`src/llama-moe-cache.cpp`) |

---

## The offloaded K/V (LLAMA_KV_MMAP_DIR)

| Fact | Value | Source (symbol) |
|---|---|---|
| what it is | one way a cache leaves the device: LLAMA_KV_MMAP_DIR puts the QSA layers' K/V in a sparse, unlinked file mapped to host memory | `llama_kv_cache`'s `LLAMA_KV_MMAP_DIR` branch and `kv_file_map` (`src/llama-kv-cache.cpp`) |
| where the numbers come from | `mmap KV buffer size = <MiB> (<N> layers, file-backed in <dir>)` — the file's own size, every tensor padded to a 4 KiB page (`GGML_PAD`) | `RE_KVMMAP` (`llama_lens.py`) |
| no new row | the offload adds no row: each `KV CACHE` instance row keeps its name from its context's `size =` record, the file's directory prints nowhere — the DISK column already says those bytes are file pages | `_kv_instances` (`llama_lens.py`) |
| how the bytes split | the instance row's bytes are the records' sum: its buffer record's MiB in the column that record's label places, the file record's MiB in DISK. A record that states no bytes (`0.00 MiB`) places without sizing, so the row keeps the `size =` figure and takes the placement of that cache's own labels; a record with no `size =` after it is not read into any row | `_kv_instances` (`llama_lens.py`) |
| the columns | `CPU_Mapped` = DISK, as the file-page rule counts them; a backend name = VRAM; `CPU` / `CUDA_Host` = RAM | `place_of` (`llama_lens.py`) |
| the indexer cache | `operator(): creating indexer KV cache, size = <N> cells` (`src/llama-memory-hybrid-idx.cpp`) names the cache that follows it — K only — so that instance row prints `Indexer (...)` beside the main cache's row. Its bytes are already counted in the `size =` record, so the record changes the name, not the total | `RE_KVINDEXER`, `_kv_instance_name` (`llama_lens.py`) |
| the placement label | the per-cache-instance `llama_kv_cache: layer N: dev = <label>` record (DEBUG) is that cache's own: a device layer → `CUDA0` → VRAM. Labels that name two columns leave every placement cell a dash | `_h_kvdev` (`llama_lens.py`) |
| per context | tagged by context like the compute and recurrent records: the MTP draft context maps its own layer too and prints its own records, landing in the draft's own instance row | `_h_kvmmapp` (`llama_lens.py`) |
| rotation matrices | read their own record's placement: `init_rotation` allocates them on the layer's buffer type, beside the cache they serve. A few MiB can print `0.00` in a cell — real bytes rounding down, not the nothing-that-prints-a-dash case | `init_rotation` (`src/llama-kv-cache.cpp`) |
| the fit block's `context` column | the cache figure the fit charged to that device, not the table's split: the file-backed bytes are DISK in the row while the fit's device line counts that context there. Read the nvidia-smi gap section before comparing a live reading with either figure | `llama_context::memory_breakdown` |
| its Source cell | `log` — record-stated, so cells print bare, no `<=`, no footnote item | `build_rows` (`llama_lens.py`) |
| what it is NOT | not a live reading: the file is sparse and `clear()` punches a hole rather than writing zeros, so the mapped size is the budget figure, not the resident one; and the per-layer `dev = ` record for file-backed layers prints before the in-file decision, so it does not place them | `llama_kv_cache::clear` (`src/llama-kv-cache.cpp`) |

---

## Cross-check: the `Buffers:` line against the placement columns

With `--header on`, the header prints the placement pass's own buffer totals —
the pass that loaded the model GGUF — the cross-check below reads that
`Buffers:` line and the `Log:`/`parsed` input lines, all header output:

```
Buffers:  <backend> <size> GiB in <count>, … (log)
```

| Fact | Value | Source (symbol) |
|---|---|---|
| what the line is | that pass's `load_tensors: <buffer> model buffer size =` records grouped by buffer name, with the count of buffers of that name. Buffer names are llama.cpp's backends plus `CPU_Mapped` | `RE_BUFFER` (`llama_lens.py`); `CPU_Mapped` name string (`ggml/src/ggml-backend.cpp`) |
| which records it can come from | the pass this line reads only: the scan stops at the end of the load phase's `model loaded` record found over a read-only mapping (first for plain text, whose later copies are prompt echoes and which is one run, since llama.cpp opens `--log-file` with `fopen(path, "w")`; last for JSONL, whose echoes are escaped), so request chatter and shutdown lines are never decoded and nothing a request logged can change a placement column | `scan_boundary` (`llama_lens.py`) |
| which pass places the model's tensors | the pass that loaded the model GGUF: its overrides, fallbacks, lazy reads, layer records, MoE cache line and buffer totals. When two real loads exist and the chosen pass is the second one, that pass states the SECOND model's tensors, so its records would place the model's bytes wherever the second model sits — a real log read its `Experts` 44.62 GiB in VRAM off them. The contexts' rows keep reading the merged pair, tagged by context | `scan_log`'s `placement_pass` (`llama_lens.py`) |
| what makes a plain-text line a record | after the ANSI codes are stripped, the `<timestamp> <level> <msg>` shape and a timestamp that does not go backwards — the shape is what stops an echoed log line from opening a pass, and an echo that quotes the prefix in full restates `0.00…` while the run is minutes in. Strip first: a colored log's line opens with its timestamp's color prefix, so the shape only exists without the codes | `iter_records` (`llama_lens.py`) |
| the frame's input lines | `Log: <path> (<size>, mtime <when>)` and `parsed X% of the log's bytes` — which file, when it last changed, what fraction of its bytes the scan read (the boundary's byte offset over the size; `100%` means the marker was never found, so the walk ran to EOF). A re-render is a comparison only when those two lines match | `scan_log`'s `"log"` key, printed in `_log_lines` (`llama_lens.py`) |
| how frames are re-checked | `python3 check.py --golden /tmp/llama-lens/golden` renders every `.log` in the logs directory (`--logs-dir` names it) and diffs each frame against its stored copy, with those two input lines cut from both sides: a live log that moved passes and says `(log input moved)`; a changed row fails with its diff | `check.py` (`golden_step`) |
| why placement cells can sum under a row's Total | a tensor joins a column from a record that NAMES it (`buffer type overridden to X`, `lazy read enabled`, `done_getting_tensors: tensor 'X' … using CPU instead`), from the record naming its block's layer's device (`load_tensors: layer N assigned to device X`, DEBUG — one per repeating layer plus the output layer), or — derived, and the Source cell says so — from the output layer's record or the load mode. `(and N others)` groups name one tensor, not N; a tensor none of these reaches stays unattributed, and its bytes are named by the row's Source cell (or the rows under it) | placement pass (`RE_LAYERNET`, `RE_OUTLAYER`, `RE_INPUT`, `layer_of()`, `_tensor_where` in `llama_lens.py`) |
| how an un-named tensor is placed | an unnamed tensor sits where its layer sits — VRAM if the log assigned that layer to a device, RAM if to the CPU — and `use_mmap` puts it on disk. `none` puts every layer on the CPU; `dio` puts the repeating layers on VRAM and the input layer on the CPU, which llama.cpp pins there whatever the offload count. The derivation is labelled (`GGUF + log (N derived)`) and the footnote's `load_mode derivation` item explains it | `_tensor_where`, `RE_INPUT` (`llama_lens.py`) |
| why the MoE caches are not in the `Buffers:` line | that line is the loader's `model buffer size` records; the MoE cache and its host tier are allocated when the context is built and stated by `impl:` records, so the `MoE CACHE` row's cells sit beside this reconciliation, as the file-backed K/V's do. They are the run's own buffers, so they are a root row and never a placement inside `Experts` | `RE_MOE`, `RE_MOE_HOST`, `_moe_block` (`llama_lens.py`) |
| why a block number is an address | every tensor gets its layer's buffer list; any block that is not a model layer goes with the output: `buft_list_layer = tn.bid < dev_layer.size() ? dev_layer.at(tn.bid).buft_list : dev_output.buft_list` | `llama-model-loader.cpp` (`buft_list_layer` selection), `llama_model::dev_output` |
| why an output/input name is placed | the tensor table gives every name a layer class: `output.weight`, `output_norm.weight` and the `output_hc_*` heads are `LLM_TENSOR_LAYER_OUTPUT`, so they load with `dev_output`; `token_embd.weight` and `per_layer_token_embd.weight` are `LLM_TENSOR_LAYER_INPUT`, which llama.cpp pins to the CPU without a record (`dev_input = { cpu_dev, ... }`), so an input name the log never names is placed host-side by the load_mode derivation, never in VRAM | the layer-class table in `src/llama-arch.cpp`; the enum in `src/llama-arch.h`; `dev_input` in `src/llama-model.cpp` |
| what the runtime rows account for | one `Compute Buffer` row per context's `sched_reserve` pair, plus `Nextn Buffer` from its own record — every buffer the log states reaches a placement column; the fit block feeds a compute row only when the pass states no reserve at all | `RE_COMPUTE`, `RE_NEXTN`, `compute_specs` (`llama_lens.py`) |
| why a draft's zero cannot delete a state | `llama_memory_recurrent: size` prints once per context; a draft's `0.00` says only that the draft holds none. Records are tagged by context (split at `creating MTP draft context`) and summed, so the target's state stays on the table | `RE_RECURRED` (`llama_lens.py`); `llama_memory_hybrid`'s `mem_attn` / `mem_recr` |
| how to reconcile a frame | the main model's rows account for the `Buffers:` line's figure for that backend, up to the bytes no record attributes; a second model's row instead reconciles against its own chosen-pass buffer records, which the header line does not include. The derived `<=` scratch rows size for the worst case, so a marked column can sit above the record's figure and the mark carries up to the parent and `TOTAL`. The specific figures depend on the log and drift with it | that frame's `Buffers:` line vs its rows |
| what `<=` means here | the most a line item can cost, not what the run holds: one SSM pool sized for the largest layer, cuBLAS at `GGML_CUDA_MAX_STREAMS` × 32 MiB. The mark spreads up a column only — VRAM marked (the scratch rows are device allocations), RAM and DISK not | `fmt_row(..., max_cols=...)`, `_mark_cols()` (`llama_lens.py`); the footnote's `<=` line |
| dash vs zero | a column that sums to nothing prints `-`, never `0.00`: nothing attributed is not nothing allocated | `gib_named()` (`llama_lens.py`) |
| why the offloaded K/V cells are not in the `Buffers:` line | the file-backed K/V is the cache's own record, not a loader buffer record: it prints in the `KV CACHE` row's DISK cell and `TOTAL`'s, and the `Buffers:` line never carries it | `RE_KVMMAP` vs `RE_BUFFER` (`llama_lens.py`) |

---

## The nvidia-smi gap

A live process-specific `nvidia-smi` reading shows the run's compute buffers
(one per context), the cache-side rows, `Nextn Buffer` if a draft exists, and the
buffer pool's **current** allocation. Two directions:

- **Below the table:** the gap between the table's unmarked cells and the reading
  is the pool's live part, which nothing static can state. It depends on the
  run's actual allocations; a re-render of a live log shows different values.
- **Above the table:** a frame's VRAM column can read OVER the live reading,
  because the two derived rows print what those allocations cost at their
  largest — which is why their cells, the parent's in those columns, and
  `TOTAL`'s carry `<=`. A reader subtracting a live reading subtracts the
  marked part.

**Worked example.** A frame's `TOTAL` VRAM cell reads `<=13.17` GiB while
`nvidia-smi` showed `llama-server, 12970` MiB (12.67 GiB). Subtract the marked
part: `SSM Scratch <=0.54` + `cuBLAS Workspaces <=0.25` = 0.79 GiB, leaving
12.38 GiB (12677 MiB) of record-stated figures — 293 MiB below the reading,
which is the pool's live allocation. Had the frame read its compute figure from
the fit block and printed no recurrent state and no `Nextn Buffer`, its
record-stated part would have been 3.48 GiB short and the gap unexplainable:
3290.32 MiB (the target context's reserve), 251.25 MiB (the recurrent state)
and 20.01 MiB (`h_nextn`) are three allocations the fit block puts in
`unaccounted`, so a row reading that block cannot see them.

---

## Source pointers (by symbol)

| Allocation | Symbol | File |
|---|---|---|
| cuBLAS workspaces | `cublas_workspaces`, `cublas_workspace_sizes`, `GGML_CUDA_MAX_STREAMS`, `GGML_CUDA_CC_HOPPER` | `ggml/src/ggml-cuda/common.cuh` |
| Buffer pool (leg) | `ggml_cuda_pool_leg`, `MAX_BUFFERS`, `look_ahead_size` | `ggml/src/ggml-cuda/ggml-cuda.cu` |
| Buffer pool (vmm) | `ggml_cuda_pool_vmm` (32 GB cap) | `ggml/src/ggml-cuda/ggml-cuda.cu` |
| Attention f16 sizing | `ggml_cuda_flash_attn_ext_get_alloc_size` | `ggml/src/ggml-cuda/fattn.cu` |
| SSM scan buffers | `ssm_scan_ssd_f32_cuda`, `SSM_SSD_CHUNK_SIZE` | `ggml/src/ggml-cuda/ssm-scan.cu` |
| Compute buffer | `llama_context::sched_reserve` (reserves per context; prints `compute buffer size =`) | `src/llama-context.cpp` |
| Draft context split | `creating MTP draft context against the target model` log line | `common/speculative.cpp` |
| h_nextn rows | `llama_context::h_nextn_dev_alloc` (`ggml_new_tensor_2d(F32, n_embd_out, n_batch + n_seq_max)`; prints `h_nextn buffer size =`) | `src/llama-context.cpp` |
| h_nextn device + fallback | `h_nextn_dev_dev = model.dev_output()`; host fallback logs `extracting the h_nextn rows to host memory` | `src/llama-context.cpp` |
| h_nextn lifetime | `common_speculative_impl_draft_mtp` turns device rows on via `llama_set_embeddings_nextn_dev`, off in its destructor | `common/speculative.cpp` |
| fit block's sums | `llama_context::memory_breakdown` (model, cache, MoE cache, compute — `h_nextn` in none, lands in `unaccounted`) | `src/llama-context.cpp` |
| MoE cache + host tier | `llama_moe_cache` (prints `<buf> MoE cache size =` / `<buf> MoE host cache size =`); the tier's own words, "an LRU in pinned RAM between the cache and the model files" | `src/llama-moe-cache.cpp`, `common/common.cpp` |
| recurrent state is model state | `llama_memory_hybrid`'s `mem_attn` (`llama_kv_cache`) / `mem_recr` (`llama_memory_recurrent`) siblings | `src/llama-memory-hybrid.cpp` |
| file-backed K/V | `LLAMA_KV_MMAP_DIR`, `kv_file_map`, `layer_in_file`; prints `mmap KV buffer size = <MiB> (<N> layers, file-backed in <dir>)` | `src/llama-kv-cache.cpp` |
| the indexer cache | `creating indexer KV cache, size = <N> cells`; its own `size =` record follows it, K only | `src/llama-memory-hybrid-idx.cpp` |
| buffer-list address rule | `buft_list_layer` selection; `llama_model::dev_output` | `src/llama-model-loader.cpp`, `src/llama-model.h` |
| tensor layer classes | `LLM_TENSOR_LAYER_OUTPUT` / `LLM_TENSOR_LAYER_INPUT` table | `src/llama-arch.cpp`, `src/llama-arch.h` |
| `CPU_Mapped` buffer name | the `CPU_Mapped` name string | `ggml/src/ggml-backend.cpp` |
