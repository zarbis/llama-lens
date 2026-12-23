# AGENTS.md — working in this repository

A static-memory tool, not a dashboard. It reads **one llama.cpp verbose log** and
**that model's GGUF shards** once and prints one budget table: what the run's load
phase costs, category by category. The header block naming what was loaded, the
Source column, and the footnote are opt-in (`--header on`, `--source on`,
`--footer on`); the default frame is the bare table. No loop, no `/proc`, no NVML,
no GPU — only the log is needed, never a running server.
The GGUF index reader is inlined into `llama_lens.py`, so the checkout stands
on its own.

## Files

| File | Owns |
|---|---|
| `llama_lens.py` | the whole tool: log scan, GGUF header walk, table; the `snapshot` dispatcher |
| `test_llama_lens.py` | offline tests (no network, GPU, root, or gguf-py) |
| `snapshot.py` | the `snapshot` subcommand: save/diff frames across reloads (writes, HTTP, snapshots) |
| `test_snapshot.py` | offline tests for snapshot (no network, renderer stubbed) |
| `check.py` | the one check command: suite, compile, lint, render, goldens |
| `ruff.toml` | lint rules: the small set the code complies with + house-style ignores |
| `pyproject.toml` | quality config: ruff, mypy, basedpyright, pytest |
| `docs/RUNTIME-ALLOCATIONS.md` | runtime allocation dictionary + cross-check table |
| `.gitignore`, `.pre-commit-config.yaml` | repo hygiene |

There is no `logs/` directory: logs belong to wherever you run `llama-server`, so
**a log path is required every run**, and the frame prints it in its own `Log:`
line with `--header on`. `check.py`'s `--logs-dir DIR` names the logs directory —
`$MONITOR_DIR/logs`
when that variable is set, else this checkout's own `logs/` — and says which path
it picked when that directory holds no `.log`.

## Read-only contract

`test_read_only_contract` enforces it by walking `llama_lens.py`'s parse tree:

- Reads are `open(..., "rb")`, an `mmap.ACCESS_READ` mapping, or a stat only. No
  writes, sockets, started or signalled processes, edited config — a number in
  this table is worth printing only while measuring it costs nothing.
- `ACCESS_DEFAULT`, `PROT_WRITE`/`MAP_WRITE`, and any `open` mode containing `w`,
  `a`, `x` or `+` are forbidden; the scan boundary maps and unmaps in one call.
  The check reads the tree, not the prose, so a comment about llama.cpp opening
  *its own* log with `fopen(path, "w")` passes.
- The only writes anywhere are `check.py`'s goldens, into the `--golden DIR` you
  name. Scratch goes under `/tmp/llama-lens/`, never in this directory — which
  is why `check.py` compiles with `compile(src, path, "exec")` instead of
  `py_compile`, and why it and the tests run with bytecode writing off: an
  imported module would otherwise leave a `__pycache__` beside the very files
  being checked.
- `snapshot.py` is exempt from this scan exactly as `check.py` is: its writes
  (the snapshot dirs), its HTTP (llama-swap's API), and its in-process render
  live outside `llama_lens.py`'s parse tree. `llama_lens.py` itself imports
  `snapshot` lazily for the `snapshot` subcommand — a local module, no file, no
  process, no socket in `llama_lens.py` — and that import is the one exemption
  `test_read_only_contract` names alongside `dataclasses`.

## Rules a change has to keep

The table's shape: root rows `TENSORS` (tensor-type sub-categories under it),
`MoE CACHE`, `PROJECTOR`, `DRAFT / 2ND MODEL`, `LoRA ADAPTER`, `KV CACHE`,
`RECURRENT STATE`, `RUNTIME` — children `Compute Buffer` (one per context),
`Nextn Buffer (h_nextn)`, `SSM Scratch`, `cuBLAS Workspaces` — then `TOTAL`.
`RUNTIME`'s parent sums its children in bytes; its two derived scratch rows are
sized for the worst case.

**Cells and sources.**

- Every number names its source in the Source column, printed with `--source on`
  — `GGUF`, `log`, `derived`, or a sentence saying how a placement column was
  filled. A missing source is a labelled dash, never `0` and never a guess:
  `Tensors —` means the source gives bytes, not tensors.
- **A root row that has children — and `TOTAL` — prints no Source cell at all:**
  its cells are its children's cells, and the children name the sources. A leaf
  row always names its own, including a row the fold left alone.
  (`test_rows_with_sub_rows_state_no_source`.)
- Root rows are whole line items counted once, and `TOTAL` sums the root rows.
  A parent sums its children **in bytes, never by adding rounded GiB cells**, so
  rounding happens once — a parent can print a cent above or below its printed
  children. The one exception is the MoE cache: its bytes are the experts' own,
  so they fold into the `Experts` row and `MoE CACHE` stops being a root row —
  a run with no `Experts` category keeps it (see *Per-context and per-file
  records* below).
- A placement cell no record supports stays `-`, unless the `load_mode`
  derivation places it — that cell is labelled `(N derived)` in the row's Source
  cell. The row's Source cell says how many of its tensors *were* placed. A
  short placement sum is a real reading: the header's `Buffers:` line reconciles
  it (the doc's cross-check table shows that arithmetic).

**The `<=` mark.**

- A static maximum prints `<=` on its cells and carries up its column: the two
  derived scratch rows size for the worst case — one SSM pool for the largest
  layer, cuBLAS's maximum stream count — so a run can hold less. A parent marks
  a column when any child's cell in it is marked; `TOTAL` does the same over
  the root rows.
- A record-stated figure never gets the mark, so an unmarked cell beside a marked
  one is what the log measured — that is how a reader reconciles a VRAM total
  with a live `nvidia-smi` reading. A dash is never marked: it claims no quantity
  to bound.
  (`test_the_max_mark_reaches_only_cells_that_include_a_max`,
  `test_a_dash_marks_no_column_and_carries_nothing_up`.)
- The dynamic remainder — attention f16, matmul temps, 1.05× overhead,
  `n_tok`-dependent buffers — stays grey: **no row**.

**The MoE cache and the host tier.**

- The cache folds into the `Experts` row: `impl: <buf> MoE cache size` adds its
  bytes where its device sits, and `MoE CACHE` prints as a root row only when the
  run has no `Experts` category to fold into (`test_a_cache_with_no_experts_
  category_keeps_its_own_row`). `TOTAL` is unchanged either way — the bytes were
  already counted once.
- `impl: <buf> MoE host cache size` is the host RAM tier, stated whether
  `--moe-cache-host-mib` was given by hand or picked by `--moe-cache-fit`, so it
  is the record that reads the tier — the fit block's own line is never read, and
  reading its `0` for a run whose experts are pinned would move every pinned byte
  to DISK. It says how much of the tensors' **non-device** bytes stay in RAM; the
  rest is read from the model files. One rule covers both shapes: a lazy-read run
  moves bytes DISK → RAM, an overridden-to-CUDA_Host run moves them RAM → DISK,
  and a tier no bigger than the pool clamps
  (`test_the_host_tier_splits_the_experts_between_ram_and_disk`,
  `test_the_host_tier_moves_overridden_experts_to_disk`,
  `test_a_tier_no_bigger_than_the_experts_splits_nothing`,
  `test_no_tier_record_leaves_the_experts_whole`).
- The tier is a per-context record, so its figure is **the last one each device
  printed, summed over devices** — a speculative run states it once per context
  (`test_a_tier_record_repeated_per_context_counts_once`). The split is read
  **before** the cache is folded in: the pool is what the tensors cost, so a
  CUDA_Host cache's resident bytes are never relocated into DISK by a smaller
  tier (`test_a_host_cache_beside_a_tier_stays_in_ram`).
- Both figures are record-stated: no `<=`, no derived label, no footnote item.
  The folded cache is a separate allocation, so the `Experts` row's placement sum
  runs **above** the header's `Buffers:` line by exactly the cache — that is the
  reconciliation the doc's cross-check table works out.

**Row titles and columns.**

- A root row's name is CAPITALIZED (`TENSORS`, `MoE CACHE`, `RUNTIME`, `TOTAL`),
  a child's Title Cased (`Experts`, `Compute Buffer`): the caps are what tell a
  reader the level. **An acronym is never respelled at either level** — `SSM`,
  `PLE`, `MTP`, `cuBLAS` keep their caps and `MoE` keeps its lower `o`; the
  exemption list is `MIXED_ACRONYMS` — and a parenthetical carries the record's
  own identifier verbatim (`q8_0`, `CUDA0`). A child the fold promotes to the
  root row re-spells its title through `as_root` (a runtime block whose only
  child is the whole row prints the child as e.g. `cuBLAS WORKSPACES`); a
  footnote item copies the spelling the table printed.
  (`test_row_titles_spell_their_level`.)
- The table's columns are named once: `COLUMNS` is the header's six labels with
  their widths (the name column's width is the frame's own, so `None` there),
  `GIB_COLS` the four a step may sum, colour or mark. Steps reach a cell as
  `row.cell(idx)`; changing the table's shape is a change to those two names,
  not to every step that touches a column. `SORT_COLS` names each sortable
  column the same way once: the `--sort` flag's name becomes an index
  through it, and the sort key is the root row's printed cell with the block's
  exact total as tie-break — so `total` prints the order the table has always
  printed.

**Derived labels and the footnote.**

- A derived step is called derived in the cell that prints it. The `load_mode`
  placement is the only one no record states outright: Source `GGUF + log
  (2 derived)`, footnote item `load_mode derivation`. Output-layer attribution
  is the log's own record applied to a name llama.cpp's tensor table puts in
  that layer, so it prints as plain `GGUF + log` — a derived mark on a figure
  the log did state would understate the record.
- The footnote, printed with `--footer on`, is one markdown list of what **that
  frame** shows, in the order the reader meets them: the `<=` mark, then one item
  per derived row the frame
  printed — `load_mode derivation`, `SSM Scratch`, `cuBLAS Workspaces` (naming
  *that log's own* `CUDA : ARCHS` figure, not the generic formula) — each naming
  the input it is arithmetic on and, for the two scratch rows, what that input
  sizes the worst case for. The mark's item prints only when the frame shows
  that mark. Per-row accounting prose stays in the module docstring and the doc.
  (`test_the_footnote_lists_only_what_this_frame_prints`.)

**Fit blocks and compute buffers.**

- Two fit line shapes are two row kinds: a device line's
  `total = free + (self = model + context + compute) + unaccounted`, a `Host`
  line's bare `self = model + context + compute`. Column widths move between
  builds — a newer one right-aligns the parenthesised figure — so the needles
  allow whitespace there (`test_a_padded_fit_block_is_parsed`).
- A row of an opened block that neither needle reads is **counted, not treated
  as the block's end**: the reader keeps going, the row prints dashes for the
  figures it did not get, and its Source reads `log fit (1 row unread)`
  (`test_an_unread_fit_row_prints_a_dash_naming_it`). Stopping at the first
  unrecognised line would take the whole category off the table, reading as a
  run that allocated no compute buffer.
- The block's `compute` column feeds a `Compute Buffer` row only when the load
  read states no `sched_reserve` pair at all: one block states the ONE attempt
  it was fitting, so on a two-context run its column is one context's buffer,
  and reading it as the run's whole compute cost leaves the other's off the table.
- One compute buffer per context, so one row per context: `sched_reserve` prints
  a device/host pair per `llama_context`, and llama.cpp's draft-context line
  (`common_speculative_init_result: creating MTP draft context against the target
  model`, in `common/speculative.cpp`) is the pass's context boundary — records
  after it, reserve and all, are the draft's. Rows print `Compute Buffer (model)`
  / `Compute Buffer (draft)`; a single-context run keeps the bare name. A context
  that re-reserves contributes the figure it printed **last** — the buffer that
  stayed live, never a sum of its trials
  (`test_each_context_reserves_its_own_compute_buffer`).
- The `Fit memory breakdown` and `Allocation fallbacks` sections stay REMOVED:
  the fit record's figures appear once, in the `Compute Buffer` row under
  `RUNTIME`, and the fallback records only ever *place* a tensor. Re-adding
  either double-counts.

**Per-context and per-file records.**

- `llama_memory_recurrent: size` prints once per context, and a draft's
  `size = 0.00 MiB` says only that the draft holds no recurrent state. The pass
  keeps those records tagged by context and sums them, so one context's zero
  never revokes another's figure
  (`test_a_draft_contexts_zero_state_does_not_delete_the_targets`).
- `llama_kv_cache: mmap KV buffer size = <MiB> (<N> layers, file-backed in
  <dir>)` is LLAMA_KV_MMAP_DIR's record (`kv_file_map`,
  `src/llama-kv-cache.cpp`): the QSA layers' K/V sit in a sparse, unlinked file
  mapped to host memory. A pass that states it splits the `KV CACHE` instance
  rows' bytes — no row is added: each instance row keeps its name from its
  context's `size =` record, and its bytes split between its device's
  `<buf> KV buffer size` record (VRAM/RAM — that record covers the device
  layers only) and the file record's DISK cell (the `CPU_Mapped` rule counts
  file pages, and the page cache holds the hot rows in RAM). The printed total
  is the records' sum, standing above the raw `size =` figure because the file
  pads every tensor to a 4 KiB page. The directory the record states prints
  nowhere: the DISK column already says these bytes are file pages. The record
  is tagged by context like the compute and recurrent records — the MTP draft
  context maps its one layer too. The per-layer `dev = ` record still names the
  device for the file-backed layers (it prints before the in-file decision), so
  it does not place them.
  (`test_the_mmap_kv_record_splits_device_and_disk`,
  `test_a_draft_contexts_mmap_record_is_the_drafts`,
  `test_kv_without_mmap_keeps_its_size_total`)
- `llama_kv_cache: <buf> KV buffer size = <MiB>` states the cache's own buffer;
  the file-backed record above keeps its own needle, so the plain needle excludes
  the `mmap` label and never counts the file's bytes twice.
  `operator(): creating indexer KV cache, size = <N> cells` names the cache that
  follows it — K only — so that instance row prints `Indexer (...)` beside the
  main cache's row; its bytes are already counted, so the record changes the
  name, not the total. A cache whose per-layer `dev = ` labels name two columns
  prints every placement cell as a dash and its Source as `log (mixed placement)`.
  (`test_the_indexer_record_names_the_next_cache`,
  `test_a_cache_whose_labels_disagree_states_no_column`,
  `test_place_of_reads_the_buffer_types`)
- `h_nextn_dev_alloc: <buf> h_nextn buffer size = <MiB>` is the
  `Nextn Buffer (h_nextn)` row. It sits under `RUNTIME`, not beside
  `RECURRENT STATE`: a recurrent state is model state — sized from the GGUF's
  `ssm` fields, saved and restored with the cache, counted in the fit block's
  `context` column — while `h_nextn` is sized by batch shape and never saved
  (`src/llama-memory-hybrid.cpp`). Record-stated and resident, so its cells print
  bare, no `<=`, no footnote item; its placement is the device that record names
  (`test_the_nextn_rows_print_their_own_record`).
- Model-level figures are keyed per file: each `loaded meta data … from <path>`
  line opens a file's records, and the `print_info` lines after it state *that*
  file's numbers.

**Blocks and grouping.**

- One block per GGUF, each with its own files, total and `file type`; no GGUF's
  tensors join another's categories. A `-mtp.gguf` name proves nothing — such a
  file can carry a whole model — so the records decide which file is the model
  and which is another one. Explicit shards go through the same first-model-then-
  second-model grouping, so an explicit list cannot fold two whole models into
  one block and one total (`test_explicit_shards_stay_separate_models`).
- A `--ple` file, or any file this flag appends, is the loader's own:
  `llama_model_loader: appended extra GGUF shard <path>` names it and merges its
  tensors into the model's list (the log's `loaded meta data … N tensors` count
  includes them, and `using N registered tensors instead of M declared` says the
  same). It joins the model's group, its block and its categories — a second
  group would print the model's own PLE tensor as another model with its own
  total. A split model's shards are silent, so this record is the only name an
  appended file gets (`test_an_appended_ple_shard_is_the_models_own_file`).
- The header block: the model's log figures (tensor count, file size) live in the
  block's own parenthetical, so its `total:` prints bare unless the log's own
  `print_info: file size` and the pass's buffer totals DISAGREE — then they print
  as `log's own records disagree:`. A projector or second-model block keeps its
  `(log: N tensors, X GiB)` parenthetical. The `GGUF:` line prints only when the
  files did not come from the log's paths (`args`, `the log names no GGUF`) — it
  is the only place that names the files' provenance.
- The LoRA adapter is its own block and its own `LoRA ADAPTER` root row: the
  `loading lora adapter from` record keys a separate GGUF; its total comes from
  the GGUF header's tensor count, its VRAM figure from the log's `<device> buffer
  size` record. That figure is record-stated, so no `<=` mark and no footnote
  item (`test_lora_block_prints_its_own_total`,
  `test_lora_row_not_folded_into_tensors`, `test_lora_placement_from_records`,
  `test_lora_no_max_mark_no_footnote`).

**Pass selection.**

- The last complete pass only — decided in the parser, never in the frame. A log
  that loads the model twice (fit trial, then the real load) is split into load
  passes, and every row reads one of them: the contexts' rows read the merged
  pair tagged by context, the model's placement reads the pass that loaded the
  model GGUF.
- Two real loads and the chosen pass is the second one: the contexts' records are
  folded and tagged by context, but the MODEL's tensors are placed by the pass
  that loaded them — the second pass's layer records, overrides and buffer
  totals name its own tensors. A real log read its `Experts` row 44.62 GiB in
  VRAM off the second model's load while the pass that loaded the model stated
  those bytes on `CUDA_Host` (`test_the_models_tensors_are_placed_by_the_pass_that_loaded_them`).
- No printed cell numbers a pass: the `Load:` line states only what that pass did
  in the log's own words, a compute row's Source names the record it read
  (`log sched_reserve`, or `log fit` when the pass states no reserve), a placement
  clause says `layer records`, not "the pass's". A pass index is not a quantity;
  two frames are compared by their `Log:`/`parsed` lines
  (`test_the_frame_names_no_pass`, `test_last_complete_pass`,
  `test_a_second_run_reopens_the_scan`).

**Placement attribution is record-driven.**

- A tensor joins a VRAM/RAM/DISK column when the log names that tensor
  (`buffer type overridden to X`, a lazy read) or names the device of the layer
  its block sits in (`load_tensors: layer N assigned to device X` — one record
  per repeating layer, one more for the output layer). A block past the last
  repeating layer takes the output layer's device, where llama.cpp files any
  block that is not a model layer; that record also places `output.weight`,
  `output_norm.weight` and the `output_hc_*` heads (`src/llama-arch.cpp`). An
  input-layer name no record names (`token_embd.weight`) is placed by the
  `load_mode` derivation, host-side and never in VRAM: llama.cpp pins that layer
  to the CPU device whatever the offload count (`dev_input = { cpu_dev, ... }`,
  `src/llama-model.cpp`) and prints no record, so the pass's own `CUDA_Host
  model buffer size` is what carries those bytes. `mmap` derives nothing — its
  tensors are placed by the fallback records, and one no record names prints
  dashes.
- The `done_getting_tensors … (and N others)` lines count a group whose members
  the log never lists: those bytes stay unattributed, never `one named tensor ×
  the group's count`.

**Needles and scan boundary.**

- Needles carry their JSON field shape: a verbose log quotes the bare words
  hundreds of times inside prompt text the model echoed, so an unanchored hunt
  for them is unsafe (`test_quoted_patterns_in_noise_are_not_parsed`).
- A needle's literal prefix is derived from its pattern, never written beside
  it: `_dispatch` filters the registry on it, which is equivalent to trying
  every needle because every needle is anchored at `^` and opens with literal
  text (`test_the_prefix_filter_reads_what_the_walk_reads`). That equivalence
  needs a literal head: a needle compiled `re.IGNORECASE` or `re.VERBOSE` has a
  head the filter's `startswith` rejects, so it would drop a record it matches.
  A source prefix a needle repeats is named once (`SRC_KV`, `SRC_LOAD_TENSORS`,
  …), and a needle that must not swallow trailing text carries `$` — a set
  `test_needle_shapes_are_the_stated_set` pins, because adding one stops that
  needle reading its record.
- The scan breaks at the load phase and says how far it read: `scan_boundary`
  locates the load phase's `model loaded` line in raw bytes over a read-only
  mapping — never by parsing — and parsing stops at that line, full stop:
  nothing after it is read, whether a newer pass-open or shutdown chatter
  follows. A plain-text log uses the first `model loaded` (`find`), because
  the server loads before it serves, so every later copy is a prompt echo, and
  because **a plain-text log is one run**: llama.cpp opens its `--log-file`
  with `fopen(path, "w")` (`common/log.cpp`, `set_file`), so the first load
  phase is the only one. A plain log assembled by appending runs
  (`llama-server >> run.log`) is out of scope, and its frame reports the first
  run — the header's `parsed …` line is the tell, and it is a **byte** fraction
  (`boundary / size`), so a log cut at 1% prints 1%: a count taken over the
  scan's own loop is ~100% by construction, because the walk stops at its first
  unread record and so sees exactly one more record than it keeps. A JSONL log
  uses the last `model loaded` (`rfind`), whose echoes are escaped inside one
  record. The fit breakdown a compute row falls back to is the last one the load
  phase prints; a breakdown after `model loaded` (the shutdown one) is not read.
- A plain-text line is a record only in its own shape: after the ANSI codes are
  stripped it must read `<timestamp> <level> <msg>` and its timestamp must not
  go backwards. Strip first, always — a colored log's line opens with its
  timestamp's `\x1b[34m` prefix, so the shape exists only once the codes are
  gone (`test_a_colored_plain_log_parses_the_same_facts`). The shape is what
  stops an echoed log line, which a prompt dump prints as a plain continuation
  line, from opening a pass the run never made, and the timestamp rule catches
  the echo that quotes the prefix in full: it restates `0.00…` while the real
  log has run on for minutes (`test_echoed_prompt_lines_do_not_create_passes`).

**Frames.**

- A frame printed with `--header on` names the input it read — the `Log:` line
  (file, size, mtime) and its `parsed …` continuation (what fraction of the
  log's BYTES the scan read) — and two frames are comparable only when those
  lines match. A live log grows and is truncated between runs, so quote a figure
  from a render, never from memory.
- The GGUF reader is inlined: `parse_gguf_header`, `_parse_gguf_buffer`,
  `locate_gguf_split` and the enum constants live at the top of
  `llama_lens.py`.

## Working loop

- Render one log: `python3 llama_lens.py /path/to/verbose.log` — the log is
  positional and **required**; shards, if any, follow it; flags `-h`/`--help`,
  `--color on|off`, `--header on|off`, `--footer on|off`, `--source on|off`,
  `--sort total|vram|ram|disk|name`. The first option of each flag is its
  default: color on, header/footer/source off, sort vram. `--sort` orders the
  table's rows - roots and their children - by that column, largest first; a
  dash cell sinks below every figure; the default ranks by the VRAM column,
  and `--sort total` prints the order the table has always printed. A bad
  flag, a flag without its value, a missing file, or an unlocatable model
  exits non-zero naming what was missing.
- Snapshot a reload: `python3 llama_lens.py snapshot compare [MODEL_ID]` renders
  the live log in-process (header/footer/source/color off, `sort=name`), diffs
  it against the latest saved frame, and saves `frame.txt`/`meta.json`/log-copy
  under `snapshots/<MODEL_ID>/<timestamp>/`. `snapshot list [MODEL_ID] [--all]`
  lists saved frames; `snapshot diff <MODEL_ID> <tsA> [<tsB>]` diffs two saved
  frames. The log default is `--log PATH`, else `$MONITOR_DIR/logs/<MODEL_ID>.log`,
  else this checkout's `logs/`; `compare` auto-detects the loaded model from
  llama-swap's `/v1/models` when MODEL_ID is omitted (`--api` or `$MEMSNAP_API`
  overrides the base URL). The renderer is `llama_lens.render_frame_text`, called
  in-process — no subprocess, no `--tool`.
- Tests: `python3 test_llama_lens.py` → one labelled line per test (`OK`,
  `SKIP (why)`, `FAIL`), then `OK  (N tests)` — `OK  (N tests, k skipped)` when
  the logs directory is missing, each skip naming the path it looked at (a
  self-invoking `__main__`, no network). A passing test is never silent, so a
  test that printed nothing is a test that does not exist. `python3
  test_snapshot.py` runs the same harness for the snapshot subcommand (renderer
  stubbed, no network); `check.py` runs both suites.
- Done means `python3 check.py` prints `OK  (N steps)`: the suite, every module
  compiled from source without writing, ruff over the same modules (`ruff.toml`),
  and every log in the logs directory rendered through the tool (`--logs-dir DIR`
  names another set), each step's note being that render's own input fingerprint.
  `--golden /tmp/llama-lens/golden` diffs each frame against stored output,
  with the `Log:`/`parsed` lines cut from both sides first, so a frame that
  matches while its input moved passes and says `(log input moved)`. The
  pre-commit hook additionally runs mypy and basedpyright (`pyproject.toml`), so
  a commit is clean only when all three linters pass.
- A claim from this table is quoted as **row + its Source cell** — the Source
  column prints with `--source on`; a claim about a log's own figures is quoted
  from a render, not from the log.

## Docs by pointer

- **`docs/RUNTIME-ALLOCATIONS.md`** — the runtime allocation dictionary (SSM
  Scratch, cuBLAS Workspaces, the buffer pool, why the fit line misses them, the
  `Nextn Buffer` and `Compute Buffer` rows' own numbers, the file-backed K/V
  split) and its **cross-check table**, which reconciles a frame's placement
  columns against its own `Buffers:` line. Read its nvidia-smi gap section
  before comparing a static figure with a live one.
- `llama_lens.py`'s module docstring — the accounting rules and the full usage
  text; it changes with the code.
