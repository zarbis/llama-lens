# llama-lens

A lens on what a llama.cpp run costs in memory, by component.

Point it at a single verbose `llama-server` log and it prints one budget table:
what the run's load phase costs, category by category — tensor weights by type,
KV cache, MoE cache, projector, draft / second model, LoRA adapter, recurrent
state, and the runtime allocations — split across VRAM / RAM / DISK. With
`--source on`, every printed number carries the record it came from (`GGUF`,
`log`, or `derived`), so a reader can tell a measured figure from a worst-case
estimate.

![demo](./demo-annotated.png)

## Usage

Python 3 standard library only — no dependencies, no `gguf-py`, no GPU, no
server running. A log path is required.

    python3 llama_lens.py /path/to/verbose.log

Sharded models: point at any single shard and the tool expands the rest. A
container-path log needs explicit shard arguments, since the log's paths may not
resolve on this host.

Straight from the internet, no clone:

    curl -fsSL https://raw.githubusercontent.com/zarbis/llama-lens/main/llama_lens.py \
        | python3 - /path/to/verbose.log

## Snapshot across reloads

llama.cpp truncates `logs/<MODEL_ID>.log` on every config reload, so only one
configuration's log exists at a time. The `snapshot` subcommand saves each
reload's frame and diffs it against the last one:

    python3 llama_lens.py snapshot compare [MODEL_ID]   # render, diff, save
    python3 llama_lens.py snapshot list [MODEL_ID] [--all]
    python3 llama_lens.py snapshot diff <MODEL_ID> <tsA> [<tsB>]

`compare` renders the live log in-process (the diffable frame params), diffs it
against the latest saved frame, and saves `frame.txt` / `meta.json` / a log copy
under `snapshots/<MODEL_ID>/<timestamp>/`. When `MODEL_ID` is omitted it
auto-detects the loaded model from llama-swap's `/v1/models` (`--api` or
`$MEMSNAP_API` overrides the base URL). The log default is `--log PATH`, else
`$MONITOR_DIR/logs/<MODEL_ID>.log`, else this checkout's `logs/`. This supersedes
the retired `memsnap` tool; existing snapshots were migrated into `snapshots/`.

## What it does

- reads the verbose log for model file locations and tensor placements
- reads GGUF headers for tensor sizes
- reads the verbose log for in-memory structures (KV cache, MoE cache, runtime
  allocations, …)
- builds a table from the gathered facts
- optionally colors cells green to red by their occupation percentage per device
- prints a header validating the inputs and a footer with accounting details
  (`--header on` / `--footer on`; both off by default)

## Safety gates

- strictly read-only: inputs opened `open(path, "rb")`, output is STDOUT
- reads only up to the `model loaded` line — safe to point at multi-GB logs,
  including one that is currently running and growing
- the Source column (`--source on`) separates direct observations (log / GGUF)
  from derived estimates

## Features

- sharded models (`model-00001-of-0000X.gguf`) — point at any single shard
- MTP and mmproj side-shards
- plain-text (including colored) and JSONL logs
- the model file can be overridden as a second argument (useful when
  container/host paths differ)
- `--sort total|vram|ram|disk|name` orders the table's rows by that column,
  largest first; a dash cell sinks below every figure (default: vram)
- `--color`, `--header`, `--footer`, `--source` take `on|off`; the first option
  of each is the default — color on, header/footer/source off

## Testing and limitations

Tested on ~10 models, dense and MoE — and on a **single NVIDIA GPU**: the demo
above is one such run. That is a real limitation. Multi-GPU runs, and non-CUDA
backends (Metal, SYCL, CPU-only), have not been exercised, so the per-device
split and the CUDA-derived worst-case rows (cuBLAS workspaces, SSM scratch) are
only validated where one CUDA device is involved. Relies on:

- tensor name patterns (new tensor kinds fall into "Other")
- the current log format (llama.cpp moves things between versions)
- llama.cpp's current source for a couple of worst-case calculations

Not acceptable for hot-path code, but fine for a helper script.

## License

MIT — see `LICENSE`.