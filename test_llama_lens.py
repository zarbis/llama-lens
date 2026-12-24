#!/usr/bin/env python3
"""
test_llama_lens.py - offline unit tests for llama_lens.py.

No network, no GPU, no root: every source is a temp file the test writes.
Plain asserts, a __main__ that prints one labelled line per test, then OK.

The GGUF index reader is this project's own file now: a plain import, no
resolution. The logs this tool reads belong to wherever the llama-server
runs; the scan-boundary equivalence test reads the logs directory, and SKIPs
with the path it looked at when it is gone.

Run:  python3 test_llama_lens.py
"""

import ast
import io
import json
import os
import re
import struct
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))

# The logs this tool reads belong to wherever the llama-server runs, so the
# scan-boundary equivalence test reads the directory check.py resolves:
# $MONITOR_DIR first, else this checkout's own `logs/`.
LOGS_DIR = os.path.join(os.environ.get("MONITOR_DIR") or HERE, "logs")
# Importing the module under test must not write beside it: a `__pycache__` next
# to the code being checked is what this project's read-only contract forbids,
# so the bytecode cache stays in this process.
sys.dont_write_bytecode = True
import importlib.util  # noqa: E402 (must follow the dont_write_bytecode assignment)

import llama_lens as gr  # noqa: E402 (must follow the dont_write_bytecode assignment)

_ll_spec = importlib.util.spec_from_file_location(
    "ll", os.path.join(HERE, "llama_lens.py"))
assert _ll_spec is not None
assert _ll_spec.loader is not None
ll = importlib.util.module_from_spec(_ll_spec)
_ll_spec.loader.exec_module(ll)


WORK = tempfile.TemporaryDirectory(prefix="llama-lens-tests-")

I8 = 24  # one byte per element, so a shape says its byte count exactly


class Skip(Exception):
    """A test whose source is missing; the runner prints its SKIP line."""


def rec(msg, level="info", t=1000):
    """One llama.cpp --log-jsonl record."""
    return json.dumps({"type": "log", "time": t, "level": level,
                       "msg": msg + "\n"}) + "\n"


def make_log_lines(path, msgs, levels=None):
    """Write JSONL records from the given msg strings."""
    levels = levels or ["info"] * len(msgs)
    with open(path, "w") as f:
        for i, (m, lvl) in enumerate(zip(msgs, levels)):
            f.write(rec(m, level=lvl, t=1000 + i))
    return path


def _pad_gguf(path, target_bytes):
    """Pad a GGUF file to target_bytes by appending zeros."""
    size = os.path.getsize(path)
    if size < target_bytes:
        with open(path, "ab") as f:
            f.write(b"\x00" * (target_bytes - size))
    return path


def make_gguf(path, tensors=(), fields=()):
    """Write a minimal GGUF header (metadata + tensor info, no tensor data).

    `tensors` is (name, dims, ggml_type, offset); `fields` is
    (key, value, value_type, _). Element bytes come from the shape and type
    alone, so a stub file can claim a GiB without holding one.
    """
    buf = bytearray(struct.pack("<II", gr.GGUF_MAGIC, 2))
    buf += struct.pack("<QQ", len(tensors), len(fields))
    for key, val, dtype, _off in fields:
        buf += struct.pack("<Q", len(key.encode())) + key.encode()
        buf += struct.pack("<I", dtype)
        if dtype == gr.STRING:
            buf += struct.pack("<Q", len(val.encode())) + val.encode()
        elif dtype == gr.UINT32:
            buf += struct.pack("<I", val)
    for name, dims, dtype, offset in tensors:
        buf += struct.pack("<Q", len(name.encode())) + name.encode()
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", dtype) + struct.pack("<Q", offset)
    with open(path, "wb") as f:
        f.write(bytes(buf))
    return path


def run_budget(log_path, shard_paths, flags=()):
    """Run llama_lens.py's main(), capturing stdout. `flags` are CLI flags
    prepended to the positionals, for a test whose frame needs a part the
    defaults suppress (the header block, the footnote, the Source column)."""
    out, _err, _code = run_cli(*flags, *([log_path] + list(shard_paths)))
    return out


def run_cli(*args):
    """Run main() with argv set; return (stdout, stderr, exit code)."""
    buf_out, buf_err = io.StringIO(), io.StringIO()
    old = (sys.stdout, sys.stderr, list(sys.argv))
    try:
        sys.argv = ["llama_lens.py"] + list(args)
        sys.stdout, sys.stderr = buf_out, buf_err
        code = ll.main()
    except SystemExit as e:
        code = e.code if e.code is not None else 0
    finally:
        sys.stdout, sys.stderr, sys.argv = old
    return buf_out.getvalue(), buf_err.getvalue(), code


def _strip_ansi(s):
    """Remove ANSI escape sequences from a string."""
    import re as _re
    return _re.sub(r"\x1b\[[0-9;]*m", "", s)


def table_cells(output):
    """The unified table as {name: {column: cell}}, columns read from the
    separator's dash runs so a layout change cannot silently renumber them.

    Names are stripped, so a root row and its sub rows both look up by name;
    `is_root` says whether the row was indented.
    """
    output = _strip_ansi(output)
    lines = output.splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.startswith("Category"))
    sep = next(i for i in range(head + 1, len(lines)) if lines[i].startswith("-"))
    spans = [(m.start(), m.end()) for m in re.finditer(r"-+", lines[sep])]

    def field(ln, i):
        a, _b = spans[i]
        z = spans[i + 1][0] if i + 1 < len(spans) else len(ln)
        return ln[a:z]

    cols = [field(lines[head], i).strip() for i in range(len(spans))]
    rows = {}
    for ln in lines[sep + 1:]:
        if ln.startswith("How to read the table:"):
            break  # the footnote is prose, and its list items would otherwise
            # read as rows whose names are cut at the separator's dash spans
        if ln.startswith("-") or not ln.strip():
            continue
        vals = [field(ln, i) for i in range(len(spans))]
        name = vals[0].strip()
        rows[name] = dict(zip(cols, [v.strip() for v in vals]))
        rows[name]["is_root"] = not ln.startswith("  ")
    return rows


def num(row, col):
    """A table cell as a float, or None for a dash. A `<=` mark is read off here
    - it is a claim about the cell, not part of its quantity - so a test that
    cares about the mark asserts on the cell text itself.
    """
    v = row[col]
    return None if v == "-" else float(v[2:] if v.startswith("<=") else v)


def _num(val):
    """A Row cell as a float, or None for a dash. The `<=` mark lives in
    `max_cols`, not in the cell value, so this reads the field directly.
    """
    return None if val == "-" else float(val)


def rows_for(log_path, shard_paths):
    """The tool's rows for one run, crossed at the seam instead of the render.

    The composition main() crosses - scan the log, locate the GGUFs, read
    their headers, gather the facts, build the rows - minus printing: a
    content test reads a Row's fields (figure, source, marks, notes) instead
    of re-parsing the printed table. The render step keeps its own tests, and
    main()'s CLI keeps its.
    """
    L = ll.scan_log(log_path)
    resolved = ll.resolve_ggufs(L, list(shard_paths))
    assert resolved.model, "no model GGUF located for %s" % log_path
    headers = ll.read_headers(resolved)
    assert not headers.err, headers.err
    facts = ll.gather_facts(L, resolved, headers)
    return ll.build_rows(facts)


def row_named(all_rows, name):
    """The row whose printed name - indent stripped - is `name`."""
    for r in all_rows:
        if r.name.strip() == name:
            return r
    raise AssertionError("no row named %r in the frame" % name)


def tmp(name):
    """A path in the run's temp directory: one name per file, no two collide."""
    return os.path.join(WORK.name, name)


def kv_row(size: float, place: str | None = None, dev=None, host=None,
           disk: float = 0.0, indexer: bool = False, layers: int = 1, **cells) -> dict:
    """One KV instance row in the shape `_kv_instances` hands the builder.

    A cache whose records state no bytes keeps its `size =` figure and takes
    `place`: pass `place` and the bytes land in that column. A cache whose
    records DO state bytes splits them - pass `dev`/`host`/`disk` and leave
    `place` None, because those records already said where each byte sits.
    """
    return {"layers": layers, "cells": 100000, "seqs": "1/1", "size": size,
            "k_quant": "f16", "v_quant": "f16", "v_mib": 0.0,
            "bytes": size, "disk": disk, "place": place,
            "dev": size if place == "device" else (dev or 0.0),
            "host": size if place == "host" else (host or 0.0),
            "indexer": indexer, **cells}


def base_facts() -> gr.Facts:
    """A minimal facts dict for build_table: one TENSORS category, nothing else.

    Written against `Facts`, the shape `gather_facts` produces and the table
    reads: a key this fixture spells wrong is a type error in the checkers, not
    a row that quietly prints a dash.
    """
    return {
        "categories": {"Embeddings": {"count": 1, "total_bytes": 25165824,
                                       "device_bytes": 0, "host_bytes": 0,
                                       "disk_bytes": 0}},
        "tensors": {"total": 25165824, "dev": 0, "host": 0, "disk": 0, "count": 1},
        "kv_rows": [],
        "rotation": [],
        "rot_mib": 0.0,
        "recur_mib": None, "recur_place": None, "rs_rows": [],
        "compute_rows": [],
        "fit_compute_dev": None, "fit_compute_host": None, "fit_unread_rows": 0,
        "nextn_mib": None, "nextn_place": None,
        "moe": [], "moe_host": [],
        "proj_nt": None,
        "proj_total_mib": None, "proj_model_mib": None,
        "proj_compute_mib": None, "proj_place": None,
        "proj_tensors": {},
        "draft_bytes": 0, "draft_tensors": {},
        "draft_buf": [],
        "draft_ctx": False,
        "lora_bytes": None, "lora_tensors": {},
        "lora_buf": [], "lora_count": None,
        "ssm_bytes": 0, "cublas_bytes": 0,
        "cc": None,
    }


LOAD_PASS_MMAP = ('load_tensors: loading model tensors, this can take a while... '
                 '(load_mode = mmap)')
LOAD_PASS_DIO = ('load_tensors: loading model tensors, this can take a while... '
                 '(load_mode = dio)')
LOAD_PASS_NONE = ('load_tensors: loading model tensors, this can take a while... '
                  '(load_mode = none)')
MODEL_LOADED = 'srv  server_run_i: model loaded'

# One record line per source family, so the needle tests below exercise the
# whole registry rather than a handful of neighbours.
CORPUS = [
    LOAD_PASS_MMAP,
    MODEL_LOADED,
    "srv    load_model: loading model 'org/repo'",
    "srv    load_model: local path '/x/y.gguf'",
    "srv    load_model: loaded multimodal model, '/x/mmproj.gguf'",
    "srv    load_model: [mtmd] estimated worst-case memory usage of mmproj is 120.00 MiB",
    "srv    load_model: [mtmd] adding 12.00 MiB to fit_params_target for device CUDA0",
    "llama_model_loader: loaded meta data with 30 key-value pairs and 200 tensors from /x/y.gguf",
    "llama_model_loader: additional 1 GGUF metadata loaded",
    "llama_model_loader: appended extra GGUF shard /x/ple.gguf",
    "llama_model_loader: model name:   Qwen3",
    "print_info: file size   = 8.20 GiB (4.50 BPW)",
    "print_info: file type   = Q4_0",
    "cmn  common_param: system_info: n_ctx = 4096, CUDA : ARCHS = 750",
    "tensor blk.0.ffn_up_exps (12.00 MiB CPU) buffer type overridden to CUDA0",
    "done_getting_tensors: tensor 'blk.0.ffn_up_exps' (Q4_0) (and 3 others) cannot be "
    "used with preferred buffer type CUDA_Host, using CPU instead",
    "add: tensor blk.1.attn_k.weight (size = 2.00 MiB) lazy read enabled",
    "load_tensors: CUDA0 model buffer size = 4100.00 MiB",
    "load_tensors: layer 12 assigned to device CUDA0, is_swa = 0",
    "load_tensors: offloaded 40/48 layers to GPU",
    "load_tensors: loaded 200 tensors from /x/y.gguf",
    "llama_kv_cache: size = 800.00 MiB ( 12 cells, 48 layers, 1/1 seqs), K (q8_0): 400.00 MiB,"
    " V (q8_0): 400.00 MiB",
    "operator(): creating indexer KV cache, size = 12 cells",
    "llama_kv_cache: CUDA0 KV buffer size = 400.00 MiB",
    "llama_kv_cache: mmap KV buffer size = 12.00 MiB (3 layers, file-backed in /x/kv)",
    "llama_kv_cache: layer 5: dev = CUDA0",
    "llama_memory_recurrent: size = 1.00 MiB",
    "llama_memory_recurrent: CUDA_Host RS buffer size = 0.50 MiB",
    "init_rotation: CUDA0 rotation buffer size = 0.20 MiB",
    "sched_reserve: CUDA0 compute buffer size = 7026.00 MiB",
    "h_nextn_dev_alloc: CUDA0 h_nextn buffer size = 3.00 MiB",
    "impl: CUDA_Host MoE cache size = 100.00 MiB for 200.00 MiB of host experts,"
    " 50% of the misses on the CPU",
    "impl: 12 layers, CUDA_Host: 8 slots (50.00%, 100.00 tokens worth)",
    "impl:  CUDA_Host MoE host cache size = 512.00 MiB, 0.00 MiB of it pageable",
    "mtmd_model_loader: n_tensors: 40",
    "mtmd_context: CUDA0 compute buffer size = 20.00 MiB",
    "load_hparams: model size: 4000.00 MiB",
    "load_hparams: metadata size: 1.00 MiB",
    "common_speculative_init_result: creating MTP draft context against the target model",
    "spec common_specu: adding speculative implementation 'ngram'",
    "llama_adapter_lora_init: loading lora adapter from '/x/lora.gguf'",
    "llama_adapter_lora_init_impl: lora for 'a' -> 'b'",
    "llama_adapter_lora_init_impl: CUDA0 LoRA buffer size = 1.00 MiB",
    "llama_adapter_lora_init_impl: loaded 30 tensors from lora file",
    "mtmd_model_loader: model name: clip",
    "chatter that matches no needle at all",
]


def available_logs():
    """The logs directory, and the .log names in it."""
    names = (sorted(n for n in os.listdir(LOGS_DIR) if n.endswith(".log"))
             if os.path.isdir(LOGS_DIR) else [])
    return LOGS_DIR, names


def test_cublas_row_iff_log_cc():
    """cuBLAS Workspaces appears iff the log states a CUDA compute capability.

    This log has no fit record, so the runtime block would hold one child: a
    `RUNTIME` parent repeating every cell of its only child states no
    memory the child does not state, so the child prints as the root row - and
    a root row's title is CAPITALIZED, which is what marks it as having no
    rows under it.
    """
    # Without cc in the log: no runtime row at all, and no llama.cpp code footnote
    facts = base_facts()
    facts["cc"] = None
    facts["cublas_bytes"] = 0
    all_rows, root_rows = ll.build_rows(facts)
    assert not any("RUNTIME" in r.name for r in all_rows), facts
    assert not any("cuBLAS" in r.name for r in all_rows), facts
    out = ll.build_table(facts, color=False, footer=True)
    assert "(llama.cpp code)" not in out, out  # and no llama.cpp-code footnote item

    # cc 12.0 in the log: the workspaces row, on its own, at 8 x 32 MiB
    facts = base_facts()
    facts["cc"] = 12.0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)  # 256 MiB
    all_rows, root_rows = ll.build_rows(facts)
    cublas = next(r for r in root_rows if "cuBLAS" in r.name)
    assert cublas in root_rows, cublas
    assert not any("RUNTIME" in r.name for r in all_rows), facts
    assert _num(cublas.total) == 0.25, cublas
    # Folded to the root row, the child's mark comes with it: 8 x 32 MiB is
    # cuBLAS's largest possible workspace set, not a resident allocation the
    # log measured, and the row a reader subtracts from a live nvidia-smi
    # figure has to say that.
    assert 2 in cublas.max_cols, cublas  # Total GiB is marked
    assert 3 in cublas.max_cols, cublas  # VRAM GiB is marked
    assert cublas.ram == "-", cublas  # a dash is never `<=-`

    # cc 8.0 in the log: an older CUDA : ARCHS, so 8 x 4 MiB
    facts = base_facts()
    facts["cc"] = 8.0
    facts["cublas_bytes"] = int(8 * 4 * 1024 * 1024)  # 32 MiB
    all_rows, root_rows = ll.build_rows(facts)
    cublas = next(r for r in root_rows if "cuBLAS" in r.name)
    assert _num(cublas.total) == 0.03, cublas
    assert 2 in cublas.max_cols, cublas


def test_ssm_scratch_row():
    """SSM Scratch appears when the GGUF header has ssm.state_size and friends."""
    facts = base_facts()
    facts["ssm_bytes"] = 1_000_000_000  # ~972 MiB, one pool per layer x 64 layers
    facts["cc"] = 12.0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)
    all_rows, root_rows = ll.build_rows(facts)
    ssm = next(r for r in all_rows if r.name.strip() == "SSM Scratch")
    assert 900 < _num(ssm.total) * 1024 < 1100, ssm  # ~972 MiB  # type: ignore[operator]
    # two scratch items and no fit record: the parent prints over them, naming
    # neither a source nor a fit figure
    runtime = next(r for r in root_rows if r.name == "RUNTIME")
    assert runtime.source == "", runtime
    assert ssm not in root_rows and ssm.source == "GGUF + llama.cpp code", ssm
    # Both scratch rows are static maxima - one pool sized per layer, and the
    # 8-stream ceiling - so both their cells carry `<=`, and the parent's do
    # because the column's every cell came from them; with no fit record there
    # is no unmarked host figure to keep bare.
    cublas = next(r for r in all_rows if r.name.strip() == "cuBLAS Workspaces")
    for r in (ssm, cublas):
        assert 2 in r.max_cols and 3 in r.max_cols, r
    assert 2 in runtime.max_cols, runtime
    assert 3 in runtime.max_cols, runtime


def test_the_runtime_parent_sums_children_that_read_different_records():
    """`RUNTIME` is one row over children that do not all agree.

    Its compute child reads the fit record when the load read states no
    `sched_reserve` pair at all - a load killed before reserving, whose trial
    pass did - while the workspaces come from the run's own system_info line,
    so the parent names no source: only the child whose figure is arithmetic
    says so. It names no source either, and its cells are its children's
    bytes summed once, so no cell is a GiB column's rounding of another
    cell's.
    """
    facts = base_facts()
    facts["fit_compute_dev"] = 1018.0
    facts["fit_compute_host"] = 120.0
    facts["ssm_bytes"] = 0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)  # 256 MiB
    facts["cc"] = 12.0
    all_rows, root_rows = ll.build_rows(facts)
    parent = next(r for r in root_rows if r.name == "RUNTIME")
    fit = next(r for r in all_rows if r.name.strip() == "Compute Buffer")
    assert parent in root_rows and fit not in root_rows
    assert parent.source == "", parent
    assert fit.source == "log fit", fit  # the record, not which attempt printed it
    # 1018 MiB device + 120 MiB host of fit, and 8 x 32 MiB of workspaces
    assert _num(parent.total) == round((1018.0 + 120.0 + 256.0) / 1024.0, 2), parent
    assert _num(parent.vram) == round((1018.0 + 256.0) / 1024.0, 2), parent
    assert _num(parent.ram) == 0.12, parent
    assert _num(fit.total) == round((1018.0 + 120.0) / 1024.0, 2), fit
    # The mark is per column, not per row: the fit child's figures are records
    # and print bare, the two scratch rows are maxima, so the parent marks the
    # columns a maximum entered and leaves the fit-only column bare.
    assert 2 in parent.max_cols and 2 not in fit.max_cols
    assert 3 in parent.max_cols and 3 not in fit.max_cols
    assert 4 not in parent.max_cols


def test_each_context_reserves_its_own_compute_buffer():
    """A speculative run holds one compute buffer per context, and prints one row.

    `sched_reserve` states a device/host pair per `llama_context`, and llama.cpp
    creates the draft's context mid-load (`creating MTP draft context`,
    common/speculative.cpp), so a speculative run has two live buffers at once.
    A fit block states only the ONE attempt it was fitting - on a speculative run
    that was the draft's - so a row reading it puts one
    context's buffer on the table as the run's whole compute cost and leaves
    the target's off it. Each context gets its own row, naming the record that
    sized it; a context that re-reserves keeps the figure live at the end of
    the load rather than a sum of its trials.
    """
    shard = make_gguf(tmp("reserve.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = tmp("reserve.log")
    make_log_lines(log, [
        LOAD_PASS_MMAP,
        'sched_reserve:      CUDA0 compute buffer size =  3290.32 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =  1017.03 MiB',
        "common_speculative_init_result: creating MTP draft context"
        " against the target model '/m.gguf'",
        'sched_reserve:      CUDA0 compute buffer size =  3125.02 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =   987.02 MiB',
        # the same context re-reserving at the end of the load: the last
        # figure is the buffer that stayed live, so it is the row's cells
        'sched_reserve:      CUDA0 compute buffer size =  3300.10 MiB',
        MODEL_LOADED,
    ])
    with open(log, "a") as f:
        # the fit block llama.cpp prints for the draft context only: its
        # `compute` column repeats a reserve this frame already counts, so
        # nothing reads it while the reserves are there
        f.write(json.dumps({"type": "fit_memory_breakdown",
                            "data": {"unit": "MiB", "rows": [
                                {"kind": "device", "name": "CUDA0",
                                 "total": 1000.0, "free": 500.0,
                                 "compute": 3125.0}]}}) + "\n")
    all_rows, root_rows = rows_for(log, [shard])
    roots = {r.name for r in root_rows}
    model = row_named(all_rows, "Compute Buffer (model)")
    draft = row_named(all_rows, "Compute Buffer (draft)")
    assert model.name not in roots and draft.name not in roots
    for r in (model, draft):
        assert r.source == "log sched_reserve", r  # the record, per row
    assert _num(model.vram) == round(3290.32 / 1024, 2), model
    assert _num(model.ram) == round(1017.03 / 1024, 2), model
    assert _num(draft.vram) == round(3300.10 / 1024, 2), draft
    # the re-reserved figure is not added: the draft's cells hold its last
    # reserve alone, and no row read the fit block
    assert all("log fit" not in r.source for r in all_rows)
    parent = row_named(all_rows, "RUNTIME")
    assert _num(parent.total) == round((3290.32 + 1017.03
                                        + 3300.10 + 987.02) / 1024, 2), parent
    # every cell here came from a record, so no column carries the max mark
    assert not parent.max_cols, parent


def test_dspark_draft_opens_its_own_pass():
    """A dspark draft opens its own load pass, and both contexts' records are read.

    Unlike an MTP draft, a dspark draft model is loaded as a separate GGUF in
    its own `load_tensors` pass. The target's `sched_reserve`, `llama_kv_cache`
    and `llama_memory_recurrent` records sit in the second-to-last real load,
    the draft's in the last. The chosen pass is the draft's, so without the
    merge the target's records are never read: its compute buffer, KV and
    recurrent state leave the table, and a live nvidia-smi reading exceeds
    the frame's TOTAL by the target's reserve plus its cache.
    """
    shard = make_gguf(tmp("dspark.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = tmp("dspark.log")
    make_log_lines(log, [
        # pass 3: the target's real load
        LOAD_PASS_MMAP,
        'sched_reserve:      CUDA0 compute buffer size =  692.63 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =  265.54 MiB',
        'llama_memory_recurrent: size =    3.66 MiB (     1 cells,  48 layers,  1 seqs  0 rs_seq), R (f32):    3.66 MiB',
        'llama_kv_cache: size =  510.25 MiB ( 40192 cells,   8 layers,  1/1 seqs), K (q8_0):  333.62 MiB, V (q4_0):  176.62 MiB',
        'llama_kv_cache: size =  130.00 MiB (  2048 cells,  40 layers,  1/1 seqs), K (q8_0):   85.00 MiB, V (q4_0):   45.00 MiB',
        # pass 4: the draft's real load
        LOAD_PASS_MMAP,
        'sched_reserve:      CUDA0 compute buffer size = 1575.73 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =   92.04 MiB',
        'llama_kv_cache: size =  157.00 MiB ( 40192 cells,   1 layers,  1/1 seqs), K (f16):   78.50 MiB, V (f16):   78.50 MiB',
        'llama_kv_cache: size =   18.00 MiB (  2304 cells,   2 layers,  1/1 seqs), K (f16):    9.00 MiB, V (f16):    9.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, root_rows = rows_for(log, [shard])
    roots = {r.name for r in root_rows}
    # two compute buffer rows, one per context
    model = row_named(all_rows, "Compute Buffer (model)")
    draft = row_named(all_rows, "Compute Buffer (draft)")
    assert _num(model.vram) == round(692.63 / 1024, 2), model
    assert _num(model.ram) == round(265.54 / 1024, 2), model
    assert _num(draft.vram) == round(1575.73 / 1024, 2), draft
    assert _num(draft.ram) == round(92.04 / 1024, 2), draft
    # the target's recurrent state is in the table
    rs = row_named(all_rows, "RECURRENT STATE")
    assert _num(rs.total) == round(3.66 / 1024, 2), rs
    # the target's KV records are merged in: four rows, not two
    kv_rows = [r for r in all_rows if r.name not in roots and "Layers" in r.name]
    assert len(kv_rows) == 4, kv_rows  # target's 2 + draft's 2
    # the RUNTIME parent sums both reserves
    parent = row_named(all_rows, "RUNTIME")
    expected = round((692.63 + 265.54 + 1575.73 + 92.04) / 1024, 2)
    assert _num(parent.total) == expected, parent


def test_dio_draft_opens_its_own_pass():
    """A `dio` draft opens its own load pass, and both contexts' records are read.

    The Muse-Glimmer run loads its target and its dflash draft as two `dio`
    real loads, not `mmap` ones: the target's `sched_reserve` and
    `llama_kv_cache` records sit in the second-to-last real load, the draft's
    in the last. A merge gated on `mmap` alone never fires for `dio`, so the
    target's 893 MiB cache and reserve leave the table and the frame reads
    VRAM well below the live `nvidia-smi` reading.
    """
    shard = make_gguf(tmp("diodraft.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = tmp("diodraft.log")
    make_log_lines(log, [
        # pass 1: the target's real load
        LOAD_PASS_DIO,
        'sched_reserve:      CUDA0 compute buffer size =  546.02 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =  311.78 MiB',
        'llama_kv_cache:      CUDA0 KV buffer size =  893.05 MiB',
        'llama_kv_cache: size =  893.04 MiB (250112 cells,  13 layers,  1/1 seqs),'
        ' K (q4_0):  446.52 MiB, V (q4_0):  446.52 MiB',
        'llama_kv_cache:      CUDA0 KV buffer size =   27.44 MiB',
        'llama_kv_cache: size =   27.42 MiB (  2560 cells,  39 layers,  1/1 seqs),'
        ' K (q4_0):   13.71 MiB, V (q4_0):   13.71 MiB',
        # pass 2: the draft's real load
        LOAD_PASS_DIO,
        'sched_reserve:      CUDA0 compute buffer size =  546.02 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =  311.78 MiB',
        'llama_kv_cache: size =    0.00 MiB (250112 cells,   0 layers,  1/1 seqs),'
        ' K (q4_0):    0.00 MiB, V (q4_0):    0.00 MiB',
        'llama_kv_cache:      CUDA0 KV buffer size =   14.06 MiB',
        'llama_kv_cache: size =   14.06 MiB (  2560 cells,   5 layers,  1/1 seqs),'
        ' K (q4_0):    7.03 MiB, V (q4_0):    7.03 MiB',
        MODEL_LOADED,
    ])
    all_rows, root_rows = rows_for(log, [shard])
    roots = {r.name for r in root_rows}
    # two compute buffer rows, one per context
    model = row_named(all_rows, "Compute Buffer (model)")
    draft = row_named(all_rows, "Compute Buffer (draft)")
    assert _num(model.vram) == round(546.02 / 1024, 2), model
    assert _num(model.ram) == round(311.78 / 1024, 2), model
    assert _num(draft.vram) == round(546.02 / 1024, 2), draft
    assert _num(draft.ram) == round(311.78 / 1024, 2), draft
    # the target's KV records are merged in: four rows, not two
    kv_rows = [r for r in all_rows if r.name not in roots and "Layers" in r.name]
    assert len(kv_rows) == 4, kv_rows  # target's 2 + draft's 2
    parent = row_named(all_rows, "KV CACHE")
    assert _num(parent.total) == round((893.04 + 27.42 + 14.06) / 1024, 2), parent
    assert _num(parent.vram) == round((893.04 + 27.42 + 14.06) / 1024, 2), parent


def test_load_mode_none_draft_opens_its_own_pass():
    """A server run with `--load-mode none` still merges two real loads.

    The fit probe forces `load_mode = none` and `no_alloc`, so its
    model buffers print 0.00 MiB - but that is not what makes it a
    probe: a real load run with `--load-mode none` allocates, so
    its buffers are non-zero. Gating the merge on `load_mode != none`
    would miss both real loads here and leave the target's KV and
    reserve out of the table.
    """
    shard = make_gguf(tmp("nonedraft.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = tmp("nonedraft.log")
    make_log_lines(log, [
        # pass 1: the fit probe (0.00 MiB buffers, not a real load)
        LOAD_PASS_NONE,
        'load_tensors:        CUDA0 model buffer size =     0.00 MiB',
        'load_tensors:    CUDA_Host model buffer size =     0.00 MiB',
        'sched_reserve:      CUDA0 compute buffer size =  546.02 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =  311.78 MiB',
        # pass 2: the target's real load, `--load-mode none`
        LOAD_PASS_NONE,
        'load_tensors:        CUDA0 model buffer size =  7902.61 MiB',
        'load_tensors:    CUDA_Host model buffer size =  2565.06 MiB',
        'sched_reserve:      CUDA0 compute buffer size =  546.02 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =  311.78 MiB',
        'llama_kv_cache:      CUDA0 KV buffer size =  893.05 MiB',
        'llama_kv_cache: size =  893.04 MiB (250112 cells,  13 layers,  1/1 seqs),'
        ' K (q4_0):  446.52 MiB, V (q4_0):  446.52 MiB',
        'llama_kv_cache:      CUDA0 KV buffer size =   27.44 MiB',
        'llama_kv_cache: size =   27.42 MiB (  2560 cells,  39 layers,  1/1 seqs),'
        ' K (q4_0):   13.71 MiB, V (q4_0):   13.71 MiB',
        # pass 3: the draft's real load, `--load-mode none`
        LOAD_PASS_NONE,
        'load_tensors:        CUDA0 model buffer size =  1556.95 MiB',
        'sched_reserve:      CUDA0 compute buffer size =  546.02 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =  311.78 MiB',
        'llama_kv_cache: size =    0.00 MiB (250112 cells,   0 layers,  1/1 seqs),'
        ' K (q4_0):    0.00 MiB, V (q4_0):    0.00 MiB',
        'llama_kv_cache:      CUDA0 KV buffer size =   14.06 MiB',
        'llama_kv_cache: size =   14.06 MiB (  2560 cells,   5 layers,  1/1 seqs),'
        ' K (q4_0):    7.03 MiB, V (q4_0):    7.03 MiB',
        MODEL_LOADED,
    ])
    all_rows, root_rows = rows_for(log, [shard])
    roots = {r.name for r in root_rows}
    # two compute buffer rows, one per context, and not the probe's
    model = row_named(all_rows, "Compute Buffer (model)")
    draft = row_named(all_rows, "Compute Buffer (draft)")
    assert _num(model.vram) == round(546.02 / 1024, 2), model
    assert _num(model.ram) == round(311.78 / 1024, 2), model
    assert _num(draft.vram) == round(546.02 / 1024, 2), draft
    assert _num(draft.ram) == round(311.78 / 1024, 2), draft
    # the target's KV records are merged in: four rows, not two
    kv_rows = [r for r in all_rows if r.name not in roots and "Layers" in r.name]
    assert len(kv_rows) == 4, kv_rows  # target's 2 + draft's 2
    parent = row_named(all_rows, "KV CACHE")
    assert _num(parent.total) == round((893.04 + 27.42 + 14.06) / 1024, 2), parent
    assert _num(parent.vram) == round((893.04 + 27.42 + 14.06) / 1024, 2), parent


def test_a_draft_contexts_zero_state_does_not_delete_the_targets():
    """A draft context holding no recurrent state does not revoke the target's.

    llama.cpp prints one `llama_memory_recurrent: size` line per context, so a
    hybrid run with an MTP draft context states its own state and then the
    draft's `0.00`. Read as one last-wins figure, the zero deleted a state the
    run really holds, and the row - and the whole `RECURRENT STATE` category -
    left the table: a missing line item reads as a run that allocated none.
    """
    shard = make_gguf(tmp("rs.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("rs.log"), [
        LOAD_PASS_MMAP,
        'llama_memory_recurrent: size =  251.25 MiB (     1 cells,  32 layers,'
        '  1 seqs  4 rs_seq), R (f32):   11.25 MiB',
        'llama_memory_recurrent:  CUDA0 RS buffer size =  251.25 MiB'
        ' ( 1280 cells,  32 layers,  1/1 seqs,  8 bufs)',
        "common_speculative_init_result: creating MTP draft context"
        " against the target model '/m.gguf'",
        'llama_memory_recurrent: size =    0.00 MiB (     1 cells,  32 layers,'
        '  1 seqs  0 rs_seq), R (f32):    0.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    rs = row_named(all_rows, "RECURRENT STATE")
    assert _num(rs.total) == round(251.25 / 1024, 2), rs
    assert rs.vram == "0.25", rs  # CUDA0, per the record


def test_the_nextn_rows_print_their_own_record():
    """The handoff buffer the draft context reads is its own line item.

    llama.cpp allocates the nextn/MTP hidden-state rows in their own context
    (src/llama-context.cpp), on the device the record names, only when a draft
    speculative implementation exists - and that allocation appears in no fit
    block column, so the fit block's `unaccounted` figure is where the log
    hides it. Its size is a record's own words, already resolved, so the cells
    carry no `<=`: the rows are resident for the run's whole life, and the
    record identifier stays in the row's title verbatim.
    """
    shard = make_gguf(tmp("nextn.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("nextn.log"), [
        LOAD_PASS_MMAP,
        'sched_reserve:      CUDA0 compute buffer size =   500.00 MiB',
        'h_nextn_dev_alloc:  CUDA0 h_nextn buffer size =   20.01 MiB',
        MODEL_LOADED,
    ])
    all_rows, root_rows = rows_for(log, [shard])
    roots = {r.name for r in root_rows}
    row = row_named(all_rows, "Nextn Buffer (h_nextn)")
    assert row.name not in roots and row.source == "log", row
    assert _num(row.total) == round(20.01 / 1024, 2), row
    assert _num(row.vram) == round(20.01 / 1024, 2), row
    assert row.ram == "-" and row.disk == "-", row  # placed, not guessed
    parent = row_named(all_rows, "RUNTIME")
    assert _num(parent.total) == round((500.00 + 20.01) / 1024, 2), parent
    # no item: a record's own words raise none, and no item names it
    items = [s for r in all_rows for label, body in r.notes
             for s in (label if label is not None else r.name.strip(), body)]
    assert not any("Nextn" in s for s in items), items


def test_both_contexts_nextn_buffers_are_summed():
    """A merged pair's two `h_nextn` records both reach the row.

    Each context sizes its own handoff buffer, and both are resident, so the
    row sums them - the same rule the recurrent records follow. Read from the
    chosen pass alone, a draft's buffer would leave the table while the target's
    stayed, and the `RUNTIME` parent would sum a buffer the run holds.
    """
    shard = make_gguf(tmp("nextn2.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("nextn2.log"), [
        LOAD_PASS_MMAP,
        'sched_reserve:      CUDA0 compute buffer size =  500.00 MiB',
        'h_nextn_dev_alloc:  CUDA0 h_nextn buffer size =   20.01 MiB',
        LOAD_PASS_MMAP,
        'sched_reserve:      CUDA0 compute buffer size =  250.00 MiB',
        'h_nextn_dev_alloc:  CUDA0 h_nextn buffer size =   10.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    row = row_named(all_rows, "Nextn Buffer (h_nextn)")
    assert _num(row.total) == round(30.01 / 1024, 2), row
    assert _num(row.vram) == round(30.01 / 1024, 2), row
    parent = row_named(all_rows, "RUNTIME")
    assert _num(parent.total) == round((500.00 + 250.00 + 30.01) / 1024, 2), parent


def test_total_is_sum_of_roots():
    """The TOTAL row's Total GiB equals the sum of the root categories'."""
    facts = base_facts()
    facts["cc"] = 12.0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)
    all_rows, root_rows = ll.build_rows(facts)
    total_row = next(r for r in all_rows if r.name == "TOTAL")
    roots = [r for r in root_rows if r.name != "TOTAL"]
    total = _num(total_row.total)
    assert total is not None
    root_sums = [_num(r.total) for r in roots]
    assert all(v is not None for v in root_sums)
    assert abs(total - sum(v for v in root_sums if v is not None)) < 0.01  # type: ignore[operator]


def test_the_max_mark_reaches_only_cells_that_include_a_max():
    """`<=` marks a cell, not a row: it spreads up a column and no further.

    A reader comparing this frame with a live `nvidia-smi` figure subtracts a
    column, so a mark on the wrong cell would understate a figure the log
    measured. Here the workspaces row is a maximum and the fit row is a record,
    so the runtime parent and the TOTAL row mark the columns a maximum entered
    - and the RAM column, holding only the fit record's host figure, stays
    bare in both. Nothing above the table prints the mark at all.
    """
    facts = base_facts()
    facts["fit_compute_dev"] = 1018.0
    facts["fit_compute_host"] = 120.0
    facts["ssm_bytes"] = 0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)
    facts["cc"] = 12.0
    all_rows, root_rows = ll.build_rows(facts)
    cublas = next(r for r in all_rows if r.name.strip() == "cuBLAS Workspaces")
    assert 2 in cublas.max_cols, cublas
    for name in ("Compute Buffer", "TENSORS"):
        r = next(x for x in all_rows if x.name.strip() == name)
        assert not (2 in r.max_cols or 3 in r.max_cols or 4 in r.max_cols or 5 in r.max_cols), r
    parent, total = (next(r for r in root_rows if r.name == "RUNTIME"),
                    next(r for r in all_rows if r.name == "TOTAL"))
    assert 2 in parent.max_cols and 3 in parent.max_cols, parent
    assert 4 not in parent.max_cols, parent
    assert 2 in total.max_cols and 3 in total.max_cols, total
    assert 4 not in total.max_cols, total
    out = ll.build_table(facts, color=False, footer=True)
    lines = out.splitlines()
    head = lines[:next(i for i, ln in enumerate(lines) if ln.startswith("Category"))]
    assert not any("<=" in ln for ln in head), "\n".join(head)
    # the mark is a mark a reader can misread, so the footnote says what it means
    assert any('<= in a cell: the most that line item can cost' in ln for ln in lines), out


def test_a_dash_marks_no_column_and_carries_nothing_up():
    """A row that states no figure in a column cannot make that column a maximum.

    The mark says a figure this row states is a static maximum, so a dash - no
    figure at all - marks neither its own cell nor a parent's nor the TOTAL
    row's cell: a reader subtracting the marked part of a column to compare it
    with a live `nvidia-smi` reading would be subtracting a quantity no row
    claims. Pinned on the rule itself (`_mark_cols` reading a row's cells)
    because no log's records reach the combination: each derived scratch row
    fills every column it marks, so the guard has no frame to be caught in.
    """
    both_max = ll.Row("RUNTIME", "1", "1.00", "1.00", "-", "-", "log",
                      (2, 3, 4, 5))
    assert ll._mark_cols([both_max]) == (2, 3), both_max  # RAM, DISK are dashes
    assert not ll._mark_cols([ll.Row("RUNTIME", "1", "-", "-", "-", "-",
                                     "log", (2, 3))]), "all its marks are dashes"
    # a row that marks only dashes adds nothing to what the other rows mark
    assert ll._mark_cols([both_max, ll.Row("KV CACHE", "1", "-", "-", "-",
                                           "-", "log", (4,))]) == (2, 3)
    # and the print step never sits the mark on the dash it did not measure
    line = ll._print_row(both_max, 20, None)
    assert "<=-" not in line and "<=" in line, line


def test_column_width_fits_longest_name():
    """Every data row's first column ends at the separator's column boundary."""
    facts = base_facts()
    facts["cc"] = 12.0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)
    out = ll.build_table(facts, color=False)
    lines = out.splitlines()
    sep = next(ln for ln in lines if ln.startswith("-"))
    col_w = len(sep.split()[0])
    in_table, checked = False, 0
    for ln in lines:
        if ln.startswith("Category"):
            in_table = True
            continue
        if in_table:
            if ln.startswith("-"):
                continue
            assert ln[col_w] == " ", (ln, col_w)
            checked += 1
            if ln.startswith("TOTAL"):
                break
    assert checked > 0, "no data rows found"


def test_source_off_suppresses_the_source_column():
    """--source off drops the Source column entirely: the header loses its
    Source label and every line ends at the numeric grid, where --source on
    appends two spaces plus each row's provenance past it."""
    facts = base_facts()
    facts["cc"] = 12.0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)
    kw = dict(color=False, footer=False)
    plain = ll.build_table(facts, show_source=True, **kw)
    nosrc = ll.build_table(facts, **kw)
    header = lambda text: next(l for l in text.splitlines()
                               if l.startswith("Category"))
    assert "Source" in header(plain), plain
    assert "Source" not in header(nosrc), nosrc
    grid_w = len(header(nosrc))
    assert all(len(l) == grid_w for l in nosrc.splitlines()), nosrc
    assert any(len(l) > grid_w for l in plain.splitlines()), plain


def test_placement_only_where_the_log_names_a_tensor():
    """A tensor lands in a placement column only from a record naming it.

    The fallback line names one tensor and counts a group of 8, so its bytes
    may be counted ONCE - never the named tensor's bytes times the count. This
    log prints no `load_tensors: layer N assigned to device X` record either,
    so the tensor no record names at all gets a dash: the block's layer record
    is the only other evidence that can place it, and it is not here.
    """
    facts = base_facts()
    # three categories: Experts (host 0.50 GiB), Dense FFN (host 0.25 GiB),
    # Attention (nothing placed)
    facts["categories"] = {
        "Experts": {"count": 1, "total_bytes": int(0.50 * 1024**3),
                    "device_bytes": 0, "host_bytes": int(0.50 * 1024**3),
                    "disk_bytes": 0},
        "Dense FFN": {"count": 1, "total_bytes": int(0.25 * 1024**3),
                      "device_bytes": 0, "host_bytes": int(0.25 * 1024**3),
                      "disk_bytes": 0},
        "Attention": {"count": 1, "total_bytes": int(0.125 * 1024**3),
                      "device_bytes": 0, "host_bytes": 0,
                      "disk_bytes": 0},
    }
    facts["tensors"] = {"total": int(0.875 * 1024**3), "dev": 0,
                       "host": int(0.75 * 1024**3), "disk": 0, "count": 3}
    all_rows, _roots = ll.build_rows(facts)
    experts = row_named(all_rows, "Experts")
    assert _num(experts.ram) == 0.50, experts
    assert _num(experts.vram) is None, experts
    ffn = row_named(all_rows, "Dense FFN")
    assert _num(ffn.ram) == 0.25, ("the group count must not multiply", ffn)
    attn = row_named(all_rows, "Attention")
    for cell in (attn.vram, attn.ram, attn.disk):
        assert _num(cell) is None, ("never named: a dash, not an assumed device",
                                    attn)
    tens = row_named(all_rows, "TENSORS")
    assert _num(tens.ram) == 0.75, tens
    assert _num(tens.vram) is None, tens


def test_lazy_read_lands_in_disk_column():
    """A `lazy read enabled` record puts that tensor's bytes in the DISK column."""
    facts = base_facts()
    facts["categories"] = {
        "Embeddings": {"count": 1, "total_bytes": int(1.00 * 1024**3),
                      "device_bytes": 0, "host_bytes": 0,
                      "disk_bytes": int(1.00 * 1024**3)},
    }
    facts["tensors"] = {"total": int(1.00 * 1024**3), "dev": 0, "host": 0,
                       "disk": int(1.00 * 1024**3), "count": 1}
    all_rows, _roots = ll.build_rows(facts)
    emb = row_named(all_rows, "Embeddings")
    assert _num(emb.disk) == 1.00, emb
    assert _num(emb.vram) is None, emb


def test_layer_records_place_a_blocks_tensors():
    """A block number is a placement record's address, even without a name.

    `load_tensors: layer N assigned to device X` is DEBUG output llama.cpp
    prints once per repeating layer and once more for the output layer, and
    every tensor created in a layer takes that layer's device. So a tensor the
    log never names by name is still placed by its block number: blk.0 and blk.1
    take those layers' records, and a block id past the last repeating layer (an
    MTP head's extra block) takes the output layer's record, the largest id the
    pass printed. Level is not a filter: these records are debug ones.
    """
    facts = base_facts()
    facts["categories"] = {
        "Attention": {"count": 1, "total_bytes": int(0.25 * 1024**3),
                      "device_bytes": int(0.25 * 1024**3), "host_bytes": 0,
                      "disk_bytes": 0},
        "Dense FFN": {"count": 1, "total_bytes": int(0.25 * 1024**3),
                      "device_bytes": int(0.25 * 1024**3), "host_bytes": 0,
                      "disk_bytes": 0},
        "MTP": {"count": 1, "total_bytes": int(0.125 * 1024**3),
                "device_bytes": 0, "host_bytes": int(0.125 * 1024**3),
                "disk_bytes": 0},
        "Output": {"count": 1, "total_bytes": int(0.50 * 1024**3),
                   "device_bytes": 0, "host_bytes": int(0.50 * 1024**3),
                   "disk_bytes": 0},
    }
    facts["tensors"] = {"total": int(1.125 * 1024**3), "dev": int(0.50 * 1024**3),
                       "host": int(0.625 * 1024**3), "disk": 0, "count": 4}
    all_rows, _roots = ll.build_rows(facts)
    assert _num(row_named(all_rows, "Attention").vram) == 0.25
    assert _num(row_named(all_rows, "Dense FFN").vram) == 0.25
    mtp = row_named(all_rows, "MTP")
    assert _num(mtp.ram) == 0.12, ("blk.2 is past the repeating layers,"
                                    " so it takes the output record", mtp)
    out = row_named(all_rows, "Output")
    assert _num(out.ram) == 0.50, ("the output-layer record (layer 2 = CPU)"
                                    " places output.weight", out)
    assert out.source == "GGUF + log", out
    tens = row_named(all_rows, "TENSORS")
    assert _num(tens.vram) == 0.50, tens
    assert _num(tens.ram) == 0.62, tens  # 0.125 + 0.50, both from layer records


def test_output_layer_record_places_output_weights():
    """An output head's name is placement, a llama.cpp code application.

    llama.cpp's tensor table (src/llama-arch.cpp) files `output.weight`,
    `output_norm.weight` and the six `output_hc_*` tensors under the output
    layer, so the record naming the pass's largest layer id gives their device.
    The same table files `token_embd.weight` and `per_layer_token_embd.weight`
    under the INPUT layer, which llama.cpp pins to the CPU device
    (`dev_input = { cpu_dev, ... }`, src/llama-model.cpp) without printing a
    record, so the load_mode derivation places such a name host-side
    (`test_a_dio_input_tensor_is_not_read_as_vram`) - never a dash. These facts
    carry no derivation, so what they name no record reaches prints dashes, and
    so does any name the table does not file in the output layer.
    Every llama.cpp code placement is named in the row's Source cell.
    """
    facts = base_facts()
    facts["categories"] = {
        "Output": {"count": 3, "total_bytes": int(0.75 * 1024**3),
                   "device_bytes": int(0.75 * 1024**3), "host_bytes": 0,
                   "disk_bytes": 0},
        "Embeddings": {"count": 1, "total_bytes": int(0.50 * 1024**3),
                       "device_bytes": 0, "host_bytes": 0,
                       "disk_bytes": 0},
        "Other": {"count": 1, "total_bytes": int(0.25 * 1024**3),
                  "device_bytes": 0, "host_bytes": 0,
                  "disk_bytes": 0},
    }
    facts["tensors"] = {"total": int(1.50 * 1024**3), "dev": int(0.75 * 1024**3),
                       "host": 0, "disk": 0, "count": 5}
    all_rows, _roots = ll.build_rows(facts)
    out = row_named(all_rows, "Output")
    assert _num(out.vram) == 0.75, ("all three output names take the layer"
                                     " 1 record", out)
    assert out.source == "GGUF + log", out.source
    for name in ("Embeddings", "Other"):
        row = row_named(all_rows, name)
        for cell in (row.vram, row.ram, row.disk):
            assert _num(cell) is None, (name, cell, row)


def test_a_dio_input_tensor_is_not_read_as_vram():
    """The `dio` derivation puts the input layer host-side, never in VRAM.

    llama.cpp pins the input layer to the CPU device whatever the offload count
    (`dev_input = { cpu_dev, ... }`, src/llama-model.cpp), so the pass's own
    `CUDA_Host model buffer size` carries `token_embd.weight` while its CUDA0
    buffer holds the offloaded layers only. Deriving that tensor to the device
    buffer moves host bytes into VRAM: a real `dio` log read its VRAM column
    0.95 GiB over the log's own CUDA0 figure and its RAM column the same amount
    short. The repeating layer's tensor keeps its layer record either way.
    """
    shard = make_gguf(tmp("dioint.gguf"), [
        ("token_embd.weight", (262144, 1024), I8, 0),      # 0.25 GiB, input layer
        ("blk.0.attn_q.weight", (262144, 1024), I8, 0),    # 0.25 GiB, layer 0
    ])
    log = make_log_lines(tmp("dioint.log"), [
        LOAD_PASS_DIO,
        'load_tensors: layer   0 assigned to device CUDA0, is_swa = 0',
        'load_tensors:        CUDA0 model buffer size =  256.00 MiB',
        'load_tensors:    CUDA_Host model buffer size =  256.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    emb = row_named(all_rows, "Embeddings")
    assert _num(emb.ram) == 0.25, ("the input layer's bytes are host memory", emb)
    assert _num(emb.vram) is None, ("never the device buffer", emb)
    attn = row_named(all_rows, "Attention")
    assert _num(attn.vram) == 0.25, ("the offloaded layer keeps its record", attn)
    tens = row_named(all_rows, "TENSORS")
    assert _num(tens.vram) == 0.25 and _num(tens.ram) == 0.25, tens


def test_the_models_tensors_are_placed_by_the_pass_that_loaded_them():
    """A second model's load does not place the first model's tensors.

    Two real loads: the model's, then another model's. The chosen pass is the
    second one, so its layer records and overrides name ITS tensors - reading
    them for the model's bytes places every figure the second pass states. A
    real log did exactly that: its Experts row read 44.62 GiB in VRAM while the
    pass that loaded the model stated those bytes on CUDA_Host. The model's
    placements, its MoE cache line and the header's `Buffers:` line all come from
    the pass that loaded the model; the contexts' rows still read the merged pair.
    """
    a = make_gguf(tmp("place_a.gguf"),
                  [("blk.0.ffn_down_exps.weight", (512, 1048576), I8, 0)])  # 0.50 GiB
    b = make_gguf(tmp("place_b.gguf"),
                  [("blk.9.ffn_down_exps.weight", (1024, 1048576), I8, 0)])  # 1.00 GiB
    log = make_log_lines(tmp("place.log"), [
        "srv    load_model: local path '%s'" % a,
        "llama_model_loader: loaded meta data with 5 key-value pairs"
        " and 1 tensors from %s" % a,
        LOAD_PASS_DIO,
        'load_tensors: layer   0 assigned to device CUDA0, is_swa = 0',
        'tensor blk.0.ffn_down_exps.weight (0.50 MiB iq2_xs)'
        ' buffer type overridden to CUDA_Host',
        'impl: CUDA_Host MoE cache size =  256.00 MiB for 512.00 MiB of host experts, '
        '100% of the misses on the CPU',
        'sched_reserve:      CUDA0 compute buffer size =  512.00 MiB',
        'load_tensors:        CUDA0 model buffer size =   64.00 MiB',
        'load_tensors:    CUDA_Host model buffer size =  512.00 MiB',
        "llama_model_loader: loaded meta data with 9 key-value pairs"
        " and 1 tensors from %s" % b,
        LOAD_PASS_DIO,
        'load_tensors: layer   9 assigned to device CPU, is_swa = 0',
        'impl: CUDA0 MoE cache size =  128.00 MiB for 1024.00 MiB of host experts, '
        '0% of the misses on the CPU',
        'sched_reserve:      CUDA0 compute buffer size =  256.00 MiB',
        'load_tensors:        CUDA0 model buffer size = 1024.00 MiB',
        MODEL_LOADED,
    ], levels=["info", "info", "info", "debug", "info", "info", "info", "info", "info",
               "info", "info", "debug", "info", "info", "info"])
    out = run_budget(log, [], ["--header", "on", "--source", "on"])
    rows = table_cells(out)
    exp = rows["Experts"]
    assert num(exp, "RAM GiB") == 0.50, ("the model's override places it", out)
    assert num(exp, "VRAM GiB") is None, ("the second pass's records do not", out)
    assert num(rows["MoE CACHE"], "RAM GiB") == 0.25, (
        "the model's own CUDA_Host cache line, not the second pass's CUDA0 one", out)
    assert num(rows["MoE CACHE"], "VRAM GiB") is None, out
    lines = out.splitlines()
    assert any("CUDA_Host 0.50 GiB" in l for l in lines), out   # the model pass's buffers
    assert not any("CUDA0 1.00 GiB" in l for l in lines), \
        "the header read the second model's buffers:\n%s" % out
    second = rows["2ND MODEL"]
    assert num(second, "VRAM GiB") == 1.00, (
        "the second model's own CUDA0 buffer places its row", out)
    assert num(second, "RAM GiB") is None, (
        "the second model has no host buffer record", out)
    assert second["Source"] == "GGUF + log", second


def test_the_host_tier_prints_in_the_cache_rows_ram_cell():
    """The host tier is `--moe-cache-host-mib`'s own allocation, in RAM.

    llama.cpp calls it "an LRU in pinned RAM between the cache and the model
    files", so its bytes sit BESIDE the experts' - the way the device cache
    already did - and the `Experts` row keeps the placement its records state.
    The figure is the record's own: `--moe-cache-host-mib` given by hand prints
    this line, and so does a `--moe-cache-fit` that picked one, so no cell is
    derived and the row raises no footnote item.
    """
    shard = make_gguf(tmp("tier.gguf"),
                      [("blk.0.ffn_down_exps.weight", (1024, 1048576), I8, 0)])
    log = make_log_lines(tmp("tier.log"), [
        LOAD_PASS_MMAP,
        'add: tensor blk.0.ffn_down_exps.weight (size = 1024.00 MiB) lazy read enabled',
        'impl:      CUDA0 MoE cache size =  256.00 MiB for 1024.00 MiB of host experts,'
        ' 0% of the misses on the CPU',
        'impl:  CUDA_Host MoE host cache size =  512.00 MiB, 0.00 MiB of it pageable',
        'load_tensors:        CUDA0 model buffer size =   256.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    moe = row_named(all_rows, "MoE CACHE")
    assert _num(moe.vram) == 0.25, ("the cache on its own device", moe)
    assert _num(moe.ram) == 0.50, ("the tier's own figure", moe)
    assert _num(moe.total) == 0.75, moe
    exp = row_named(all_rows, "Experts")
    assert _num(exp.disk) == 1.00, ("the tier moves no expert byte", exp)
    assert _num(exp.ram) is None, ("the tier is a buffer, not a placement", exp)


def test_a_tier_beside_pinned_experts_adds_to_their_ram():
    """The same record, on a run whose experts are overridden to CUDA_Host.

    Those bytes print in RAM, and the tier's RAM is a second allocation next to
    them: carving the tier out of the experts would read a buffer as a placement
    and leave the row's Total below what the run allocated.
    """
    shard = make_gguf(tmp("ovr.gguf"),
                      [("blk.0.ffn_down_exps.weight", (1024, 1048576), I8, 0)])
    log = make_log_lines(tmp("ovr.log"), [
        LOAD_PASS_DIO,
        'tensor blk.0.ffn_down_exps.weight (1024.00 MiB iq2_xs)'
        ' buffer type overridden to CUDA_Host',
        'impl:  CUDA_Host MoE host cache size =  512.00 MiB',
        'load_tensors:    CUDA_Host model buffer size =  512.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    exp = row_named(all_rows, "Experts")
    assert _num(exp.ram) == 1.00, ("the experts stay whole", exp)
    assert _num(exp.disk) is None, exp
    moe = row_named(all_rows, "MoE CACHE")
    assert _num(moe.ram) == 0.50, ("the tier's own 0.50 GiB", moe)
    assert _num(moe.vram) is None, moe


def test_a_tier_bigger_than_the_experts_prints_its_own_figure():
    """The row states the tier; the fit is what clamps it, not the table."""
    shard = make_gguf(tmp("full.gguf"),
                      [("blk.0.ffn_down_exps.weight", (1024, 1048576), I8, 0)])
    log = make_log_lines(tmp("full.log"), [
        LOAD_PASS_MMAP,
        'add: tensor blk.0.ffn_down_exps.weight (size = 1024.00 MiB) lazy read enabled',
        'impl:  CUDA_Host MoE host cache size = 4096.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    moe = row_named(all_rows, "MoE CACHE")
    assert _num(moe.ram) == 4.00, ("the record's figure, over the 1.00 GiB experts", moe)


def test_no_tier_record_prints_no_ram_cell():
    """A run with no tier states no host allocation, so its cell stays a dash."""
    shard = make_gguf(tmp("notier.gguf"),
                      [("blk.0.ffn_down_exps.weight", (1024, 1048576), I8, 0)])
    log = make_log_lines(tmp("notier.log"), [
        LOAD_PASS_MMAP,
        'add: tensor blk.0.ffn_down_exps.weight (size = 1024.00 MiB) lazy read enabled',
        'impl:      CUDA0 MoE cache size =  256.00 MiB for 1024.00 MiB of host experts,'
        ' 0% of the misses on the CPU',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    exp = row_named(all_rows, "Experts")
    assert _num(exp.ram) is None, exp
    assert _num(exp.disk) == 1.00, exp
    moe = row_named(all_rows, "MoE CACHE")
    assert _num(moe.vram) == 0.25, moe
    assert _num(moe.ram) is None, moe


def test_a_moe_record_repeated_per_context_counts_once():
    """Both MoE records repeat per context, so their lists are not sums.

    A speculative run builds a cache per context and states the same device's
    figure twice. Adding the list would print both allocations doubled - RAM the
    run never pins - so the row reads the last figure each device printed.
    """
    shard = make_gguf(tmp("twice.gguf"),
                      [("blk.0.ffn_down_exps.weight", (1024, 1048576), I8, 0)])
    cache = ('impl:      CUDA0 MoE cache size =  256.00 MiB for 1024.00 MiB of host'
             ' experts, 0% of the misses on the CPU')
    tier = 'impl:  CUDA_Host MoE host cache size =  512.00 MiB'
    log = make_log_lines(tmp("twice.log"), [
        LOAD_PASS_MMAP,
        'add: tensor blk.0.ffn_down_exps.weight (size = 1024.00 MiB) lazy read enabled',
        cache, tier,
        'common_speculative_init_result: creating MTP draft context against the target model',
        cache, tier,
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    moe = row_named(all_rows, "MoE CACHE")
    assert _num(moe.vram) == 0.25, ("the cache once, not twice", moe)
    assert _num(moe.ram) == 0.50, ("the tier once, not twice", moe)


def test_a_cache_record_per_device_places_each_cache():
    """A tensor-split run states one cache per device, and all of them are live.

    Last-wins over the whole list would keep one device's cache and drop the
    others', so the row keeps each device's last figure and sums the devices.
    """
    shard = make_gguf(tmp("split.gguf"),
                      [("blk.0.ffn_down_exps.weight", (1024, 1048576), I8, 0)])
    log = make_log_lines(tmp("split.log"), [
        LOAD_PASS_MMAP,
        'add: tensor blk.0.ffn_down_exps.weight (size = 1024.00 MiB) lazy read enabled',
        'impl:      CUDA0 MoE cache size =  256.00 MiB for 1024.00 MiB of host experts,'
        ' 0% of the misses on the CPU',
        'impl:      CUDA1 MoE cache size =  128.00 MiB for 512.00 MiB of host experts,'
        ' 0% of the misses on the CPU',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    moe = row_named(all_rows, "MoE CACHE")
    assert _num(moe.vram) == 0.38, ("both devices' caches", moe)
    assert _num(moe.total) == 0.38, moe


def test_a_host_cache_and_a_tier_share_the_ram_cell():
    """A cache the records place on CUDA_Host sits in the row's RAM cell.

    A `CUDA_Host MoE cache size` line is a cache allocated on the host buffer,
    next to the tier's own figure: both are host RAM, and the row's Total is the
    two records' sum.
    """
    shard = make_gguf(tmp("hostc.gguf"),
                      [("blk.0.ffn_down_exps.weight", (1024, 1048576), I8, 0)])
    log = make_log_lines(tmp("hostc.log"), [
        LOAD_PASS_MMAP,
        'add: tensor blk.0.ffn_down_exps.weight (size = 1024.00 MiB) lazy read enabled',
        'impl:  CUDA_Host MoE cache size =  256.00 MiB for 1024.00 MiB of host experts,'
        ' 0% of the misses on the CPU',
        'impl:  CUDA_Host MoE host cache size =  512.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    moe = row_named(all_rows, "MoE CACHE")
    assert _num(moe.ram) == 0.75, ("the tier's 0.50 plus the cache's 0.25", moe)
    assert _num(moe.total) == 0.75, moe
    assert _num(row_named(all_rows, "Experts").disk) == 1.00


def test_a_tier_with_no_device_cache_still_prints_the_row():
    """A host tier with no device cache is a RAM allocation the table must show."""
    shard = make_gguf(tmp("tieronly.gguf"),
                      [("blk.0.ffn_down_exps.weight", (1024, 1048576), I8, 0)])
    log = make_log_lines(tmp("tieronly.log"), [
        LOAD_PASS_MMAP,
        'add: tensor blk.0.ffn_down_exps.weight (size = 1024.00 MiB) lazy read enabled',
        'impl:  CUDA_Host MoE host cache size =  512.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    moe = row_named(all_rows, "MoE CACHE")
    assert _num(moe.ram) == 0.50, moe
    assert _num(moe.vram) is None, moe


def test_a_cache_with_no_experts_category_prints_its_own_row():
    """The row is the records' own; no `Experts` category is needed to print it."""
    shard = make_gguf(tmp("nocat.gguf"),
                      [("blk.0.attn_k.weight", (512, 256), I8, 0)])
    log = make_log_lines(tmp("nocat.log"), [
        LOAD_PASS_MMAP,
        'impl:      CUDA0 MoE cache size =  256.00 MiB for 1024.00 MiB of host experts,'
        ' 0% of the misses on the CPU',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    moe = row_named(all_rows, "MoE CACHE")
    assert _num(moe.vram) == 0.25, moe


def test_chatter_after_the_load_marker_is_not_parsed():
    """The scan stops with the pass that loaded the model.

    A live log's every following second is request chatter, and on a
    log that is most of its records, none of which this table reads. So
    a record of any shape that lands after the pass's `model loaded` line is
    skipped - here a second layer record naming CPU, which would otherwise
    repartition the tensor the run's own layer record placed on CUDA0.
    """
    shard = make_gguf(tmp("stop.gguf"),
                      [("blk.0.attn_q.weight", (256, 1048576), I8, 0)])   # 0.25 GiB
    log = make_log_lines(tmp("stop.log"), [
        LOAD_PASS_MMAP,
        'load_tensors: layer   0 assigned to device CUDA0, is_swa = 0',
        MODEL_LOADED,
        'srv  update_slots: all slots are idle',
        'load_tensors: layer   0 assigned to device CPU, is_swa = 0',
    ], levels=["info", "debug", "info", "debug", "debug"])
    all_rows, _roots = rows_for(log, [shard])
    att = row_named(all_rows, "Attention")
    assert _num(att.vram) == 0.25, ("the post-load CPU record did not"
                                    " repartition it", att)
    assert _num(att.ram) is None, att


def test_the_parsed_line_reports_the_bytes_the_scan_read():
    """The header's fraction is of the file's bytes, so it can tell the truth.

    A scan that stops at the load phase keeps every record it walks, so a
    percentage taken from its own loop is ~100% however early it stopped: the
    walk sees exactly one more record than it keeps, and the `parsed …` line the
    docs point a reader at - an appended-run log cut at 1% - would print 100%
    for it. `scan_boundary` already returns a byte offset, and counting the
    records past it would decode the very chatter the stop exists to skip.
    """
    chatter = ["srv  update_slots: all slots are idle"] * 400
    shard = make_gguf(tmp("pct.gguf"),
                      [("blk.0.attn_q.weight", (256, 1024), I8, 0)])
    log = make_log_lines(tmp("pct.log"),
                         [LOAD_PASS_MMAP, MODEL_LOADED] + chatter,
                         levels=["info", "info"] + ["debug"] * len(chatter))
    stats = ll.scan_log(log)["log"]
    want = 100.0 * stats["boundary"] / stats["bytes"]
    assert want < 5.0, ("the load phase is a sliver of this log", stats)
    out = run_budget(log, [shard], ["--header", "on"])
    line = [l for l in out.splitlines() if "parsed" in l][0]
    assert line.strip() == "parsed %.0f%% of the log's bytes" % want, out


def test_a_second_run_reopens_the_scan():
    """An untruncated log still reads whole: the later run is the chosen pass.

    The stop is a raw-bytes question, and a newer `load_tensors: loading model
    tensors` marker past the last `model loaded` line is exactly the fact that
    a newer pass exists, so the parse covers both runs and the last complete
    one wins - here run 2 placed its tensor on CPU.
    """
    shard = make_gguf(tmp("two.gguf"),
                      [("blk.0.attn_q.weight", (256, 1048576), I8, 0)])   # 0.25 GiB
    log = make_log_lines(tmp("two.log"), [
        LOAD_PASS_MMAP,
        'load_tensors: layer   0 assigned to device CUDA0, is_swa = 0',
        MODEL_LOADED,
        'srv  update_slots: all slots are idle',
        LOAD_PASS_MMAP,
        'load_tensors: layer   0 assigned to device CPU, is_swa = 0',
        MODEL_LOADED,
    ], levels=["info", "debug", "info", "debug", "info", "debug", "info"])
    sel = ll.scan_log(log)
    assert (sel["chosen_pass"], sel["pass_total"]) == (2, 2), ("the scan stopped before run 2", sel)
    all_rows, _roots = rows_for(log, [shard])
    att = row_named(all_rows, "Attention")
    assert _num(att.ram) == 0.25, ("run 2's layer record wins", att)
    assert _num(att.vram) is None, att


def test_fit_record_after_the_marker_is_not_read():
    """The scan breaks at the load phase, so a fit breakdown llama.cpp prints
    AFTER `model loaded` (the shutdown one) is no longer read: a slight
    deviation in one log is not worth the hundredfold read that reading on
    would cost. The row reads the last fit breakdown the load phase prints."""
    log = tmp("fit.log")
    make_log_lines(log, [LOAD_PASS_MMAP])
    with open(log, "a") as f:
        # the load phase's fit record: the row reads this one
        f.write(json.dumps({"type": "fit_memory_breakdown",
                            "data": {"unit": "MiB", "rows": [
                                {"kind": "device", "name": "CUDA0",
                                 "total": 1000.0, "free": 500.0,
                                 "compute": 100.0}]}}) + "\n")
        f.write(rec(MODEL_LOADED, t=1002))
        # the shutdown fit record: no longer read
        f.write(json.dumps({"type": "fit_memory_breakdown",
                            "data": {"unit": "MiB", "rows": [
                                {"kind": "device", "name": "CUDA0",
                                 "total": 1000.0, "free": 500.0,
                                 "compute": 999.0}]}}) + "\n")
    L = ll.scan_log(log)
    rows = (L["log_facts"]["fit"] or {}).get("rows", [])
    dev = next((r for r in rows if r.get("kind") == "device"), None)
    assert dev is not None, "the load phase's fit record was skipped"
    assert dev.get("compute") == 100.0, \
        ("the shutdown fit record was read", dev)


def test_the_bare_words_are_not_a_marker():
    """Prompt text the model echoed holds these words; it must not read as a
    record. This repo's log contains `fit_memory_breakdown` 171 times inside
    such text, and one quote at the tail would drag the parse region to EOF.
    """
    log = make_log_lines(tmp("quote.log"), [
        LOAD_PASS_MMAP,
        MODEL_LOADED,
        'slot launch_slot_: {"type": "fit_memory_breakdown", "rows": []}',
        'srv  update_slots: the prompt said "load_tensors: loading model tensors"',
    ])
    b = ll.scan_boundary(log)
    assert b is not None and b < os.path.getsize(log), \
        ("a quoted marker extended the region", b, os.path.getsize(log))
    assert (ll.scan_log(log)["log_facts"]["fit"] is None), "the quote parsed as a record"


def test_classify_categories():
    """The name-pattern classifier, one row per shape it recognises."""
    cases = [("token_embd.weight", "Embeddings"),
             # an input-layer norm joins the row its layer is on
             ("token_embd_norm.weight", "Embeddings"),
             ("output.weight", "Output"),
             ("v.patch_mlp.layer1.weight", "Vision"),
             ("mm.0.weight", "Multimodal"),
             ("blk.3.hc_attn_down.weight", "HC"),
             ("blk.3.attn_qkv.weight", "Attention"),
             ("blk.3.post_attention_norm.weight", "Attention"),
             ("blk.3.ssm_conv1d.weight", "SSM"),
             ("per_layer_token_embd.weight", "PLE"),
             ("blk.3.ple_embedding.weight", "PLE"),
             ("blk.3.indexer.k_w", "Indexer"),
             ("blk.3.ffn_gate_inp.weight", "Router/Gate"),
             ("blk.3.ffn_down_exps.weight", "Experts"),
             # a fused gate+up expert projection: the `_exps` suffix names the
             # row, so a fused model's largest weights do not fall into Other
             ("blk.3.ffn_gate_up_exps.weight", "Experts"),
             # a norm layer's gate and down projections: the same two
             # projections llama.cpp fuses into `ffn_gate_up_exps`, only
             # named inside the norm layer, gated by the norm's own top-k
             ("blk.3.ffn_norm_gate_up.weight", "Experts"),
             ("blk.3.ffn_norm_gate_down.weight", "Experts"),
             ("blk.3.ffn_down.weight", "Dense FFN"),
             ("blk.3.engram_i", "Engram"),
             ("blk.3.loop_q_ctrl_down.weight", "Loop"),
             ("blk.64.nextn.enorm.weight", "MTP"),
             ("something.unexpected", "Other")]
    for name, want in cases:
        assert ll.classify(name) == want, (name, ll.classify(name), want)


def test_two_model_ggufs_stay_separate_models():
    """Every GGUF the log loads is a model of its own: own row, own total.

    A `-mtp` basename proves nothing, so the log's records decide: the first
    model GGUF a load names is this table's model, a later one is another
    model whose bytes never join the model's tensor categories.
    """
    a = make_gguf(tmp("model_a.gguf"),
                  [("blk.0.ffn_down_exps.weight", (512, 1048576), I8, 0)])  # 0.50 GiB
    b = make_gguf(tmp("model_b-mtp.gguf"),
                  [("blk.9.ffn_down_exps.weight", (1024, 1048576), I8, 0)])  # 1.00 GiB
    log = make_log_lines(tmp("two.log"), [
        "srv    load_model: local path '%s'" % a,
        "llama_model_loader: loaded meta data with 5 key-value pairs and 1 tensors from %s" % a,
        'print_info: file size   = 0.50 GiB (8.00 BPW)',
        'print_info: file type   = I8',
        LOAD_PASS_MMAP,
        "llama_model_loader: loaded meta data with 9 key-value pairs and 1 tensors from %s" % b,
        'print_info: file size   = 1.00 GiB (8.00 BPW)',
        MODEL_LOADED,
    ])
    out = run_budget(log, [], ["--header", "on"])
    # each block names itself on its own line, and the model's block carries
    # the log's `file type` string while the second model's block does not: that
    # record was keyed to the model file, and no figure may cross the two.
    assert any(l.startswith("  model (1 file, I8):") for l in out.splitlines()), out
    assert any(l.startswith("  second model (1 file):") for l in out.splitlines()), out
    rows = table_cells(out)
    # the model's rows hold the model's bytes only
    assert rows["TENSORS"]["Tensors"] == "1", out
    assert num(rows["Experts"], "Total GiB") == 0.50, out
    # and each file's block states its own figures
    a_block = [l for l in out.splitlines() if l.strip().startswith("total:")]
    assert any("0.50 GiB" in l and "1 tensors, 0.50 GiB" in l for l in a_block), out
    assert any("1.00 GiB" in l and "1 tensors, 1.00 GiB" in l for l in a_block), out
    assert not any("1.50 GiB" in l for l in out.splitlines()), \
        "the two models were added into one total:\n%s" % out
    # the second model has its own root row; nothing calls it a draft, because
    # the log never created a draft context.
    assert "2ND MODEL" in rows, list(rows)
    assert "DRAFT" not in rows, list(rows)


def test_explicit_shards_stay_separate_models():
    """Two whole models named as shards are still two models, not one total.

    The frame's rule is the log's records, and naming the files by hand changes
    only where the paths come from: the first model GGUF is this table's model,
    a later one is another model with its own block and its own total. Bucketing
    an explicit list by basename instead would join both files into one block,
    so the same two files would budget more than the log's own paths say.
    """
    a = make_gguf(tmp("exp_a.gguf"),
                  [("blk.0.ffn_down_exps.weight", (512, 1048576), I8, 0)])  # 0.50 GiB
    b = make_gguf(tmp("exp_b.gguf"),
                  [("blk.9.ffn_down_exps.weight", (1024, 1048576), I8, 0)])  # 1.00 GiB
    log = make_log_lines(tmp("exp_two.log"), [
        "srv    load_model: local path '%s'" % a,
        "llama_model_loader: loaded meta data with 5 key-value pairs and 1 tensors from %s" % a,
        'print_info: file size   = 0.50 GiB (8.00 BPW)',
        'print_info: file type   = I8',
        LOAD_PASS_MMAP,
        "llama_model_loader: loaded meta data with 9 key-value pairs and 1 tensors from %s" % b,
        'print_info: file size   = 1.00 GiB (8.00 BPW)',
        MODEL_LOADED,
    ])
    out = run_budget(log, [a, b], ["--header", "on"])
    lines = out.splitlines()
    # one block per GGUF, and the provenance line says where they came from
    assert any(l.startswith("  model (1 file, I8):") for l in lines), out
    assert any(l.startswith("  second model (1 file):") for l in lines), out
    assert any(l.startswith("GGUF:     named on the command line") for l in lines), out
    rows = table_cells(out)
    # the model's tensor categories hold the model's bytes only
    assert rows["TENSORS"]["Tensors"] == "1", out
    assert num(rows["Experts"], "Total GiB") == 0.50, out
    # each block states its own total, and neither is the two files added up
    totals = [l for l in lines if l.strip().startswith("total:")]
    assert any("0.50 GiB" in l and "1 tensors, 0.50 GiB" in l for l in totals), out
    assert any("1.00 GiB" in l and "1 tensors, 1.00 GiB" in l for l in totals), out
    assert not any("1.50 GiB" in l for l in lines), \
        "the two models were added into one total:\n%s" % out
    assert "2ND MODEL" in rows, list(rows)


def test_explicit_shards_pull_in_the_log_projector():
    """A list of the model's shards pulls in the log's projector.

    The run's projector is part of its load: a `loaded multimodal model`
    record states it outright, so a command line that names only the model's
    shards keeps the projector in the frame as its own block, with its own
    total, and the `GGUF:` line says where it came from. The log spells the
    file under a mount root the shell cannot open, so it is resolved beside
    the command line's own files.
    """
    a = make_gguf(tmp("exp_proj_a.gguf"),
                  [("blk.0.ffn_down_exps.weight", (512, 1048576), I8, 0)])  # 0.50 GiB
    make_gguf(tmp("mmproj-exp_proj.gguf"),
              [("mm.1.bias", (5120, 1, 1, 1), I8, 0)])  # the projector, beside the model
    log = make_log_lines(tmp("exp_proj.log"), [
        "srv    load_model: local path '%s'" % a,
        "llama_model_loader: loaded meta data with 5 key-value pairs and 1 tensors from %s" % a,
        'print_info: file size   = 0.50 GiB (8.00 BPW)',
        'print_info: file type   = I8',
        LOAD_PASS_MMAP,
        'mtmd_model_loader: n_tensors:    298',
        'load_tensors: loaded 298 tensors from /models/hub/mmproj-exp_proj.gguf',
        'load_hparams: model size:       512.00 MiB',
        'load_hparams: metadata size:   1.00 MiB',
        'mtmd_context: CPU compute buffer size =  256.00 MiB',
        "srv    load_model: [mtmd] estimated worst-case memory usage of mmproj "
        "is 768.00 MiB (took 4.43 ms)",
        "srv    load_model: [mtmd] adding 256.00 MiB to fit_params_target for device CPU",
        "srv    load_model: loaded multimodal model, '/models/hub/mmproj-exp_proj.gguf'",
        MODEL_LOADED,
    ])
    out = run_budget(log, [a], ["--header", "on", "--source", "on"])
    lines = out.splitlines()
    # the projector is its own block, with its own total, and the provenance
    # line names where it came from
    assert any(l.startswith("  projector (1 file):") for l in lines), out
    assert any(l.startswith("GGUF:     named on the command line, "
                            "projector located from the log")
               for l in lines), out
    rows = table_cells(out)
    # the table keeps the projector's rows, named by their own records: a root
    # row with children states no source, and each child names its own.
    assert "PROJECTOR" in rows, list(rows)
    assert rows["PROJECTOR"]["Source"] == "", rows
    assert rows["Projector Tensors"]["Tensors"] == "298", rows
    assert num(rows["Projector Tensors"], "Total GiB") == 0.50, rows
    assert rows["Projector Tensors"]["Source"] == "GGUF + log", rows
    assert num(rows["Projector Compute"], "Total GiB") == 0.25, rows
    assert rows["Projector Compute"]["Source"] == "log", rows
    assert num(rows["PROJECTOR"], "Total GiB") == 0.75, rows


def test_an_explicit_shard_budgets_its_whole_split():
    """One shard named on the command line is that whole split model, both files.

    `llama-server -m` slurps the siblings, so a panel that walked only the file
    typed here would report half the model. The expansion happens before the
    grouping, so the block is the one model the log's records state, and it keeps
    that model's own figures.
    """
    head = tmp("ex-00001-of-00002.gguf")
    tail = tmp("ex-00002-of-00002.gguf")
    make_gguf(head, [("blk.0.ffn_down_exps.weight", (512, 1048576), I8, 0)])
    make_gguf(tail, [("blk.1.ffn_down_exps.weight", (512, 1048576), I8, 0)])
    log = make_log_lines(tmp("ex_split.log"), [
        "srv    load_model: local path '%s'" % head,
        "llama_model_loader: loaded meta data with 5 key-value pairs "
        "and 2 tensors from %s" % head,
        'print_info: file size   = 1.00 GiB (8.00 BPW)',
        'print_info: file type   = I8',
        LOAD_PASS_MMAP,
        MODEL_LOADED,
    ])
    out = run_budget(log, [head], ["--header", "on"])
    # one block, both shards listed, and the log's figures for that model on
    # its total line: they come from the head's records, which is the path the
    # siblings are entered under.
    assert "model (2 files, I8):" in out, out
    assert "(log: 2 tensors, 1.00 GiB)" in out, out
    rows = table_cells(out)
    assert rows["TENSORS"]["Tensors"] == "2", out
    assert num(rows["Experts"], "Total GiB") == 1.00, out


def test_per_file_config_attribution():
    """A file's tensor count and size are keyed to THAT file, not to the log."""
    a = make_gguf(tmp("cfg_a.gguf"),
                  [("token_embd.weight", (1024, 1048576), I8, 0)])
    b = make_gguf(tmp("cfg_b.gguf"),
                  [("output.weight", (1024, 1048576), I8, 0)])
    log = make_log_lines(tmp("cfg.log"), [
        "llama_model_loader: loaded meta data with 3 key-value pairs and 7 tensors from %s" % a,
        'print_info: file size   = 1.00 GiB (8.00 BPW)',
        'llama_model_loader: model name:   First Model',
        "llama_model_loader: loaded meta data with 3 key-value pairs and 99 tensors from %s" % b,
        'print_info: file size   = 9.00 GiB (8.00 BPW)',
        LOAD_PASS_MMAP,
        MODEL_LOADED,
    ])
    out = run_budget(log, [], ["--header", "on"])
    # the header describes the model file, and the model file's own figures:
    # the block's parenthetical counts the model file's tensors (7), never
    # the second file's 99
    assert "(log: 7 tensors, 1.00 GiB)" in out, out
    assert "Model:    First Model (log)" in out, out
    # the second file keeps its own count and size, on its own block
    assert any("99 tensors, 9.00 GiB" in l for l in out.splitlines()), out
    assert not any("99 tensors" in l and "cfg_a" in l for l in out.splitlines()), out


def test_last_complete_pass():
    """The fit trial's pass is never read for the per-pass rows."""
    shard = make_gguf(tmp("pass.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("pass.log"), [
        LOAD_PASS_NONE,
        'llama_kv_cache: size = 9999.00 MiB ( 99 cells,  1 layers,  1/1 seqs),'
        ' K (f16): 4999.00 MiB, V (f16): 5000.00 MiB',
        LOAD_PASS_MMAP,
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
        ' K (f16): 50.00 MiB, V (f16): 50.00 MiB',
        MODEL_LOADED,
    ])
    out = run_budget(log, [shard])
    sel = ll.scan_log(log)
    assert (sel["chosen_pass"], sel["pass_total"]) == (2, 2), out  # the trial is not read
    assert "9999" not in out, out
    assert "KV CACHE" in out, out
    rows = table_cells(out)
    # the cell prints two decimals, so compare with that much tolerance
    kv_gib = num(rows["KV CACHE"], "Total GiB")
    assert kv_gib is not None
    assert abs(kv_gib - 100.0 / 1024) < 0.005, out


def test_echoed_prompt_lines_do_not_create_passes():
    """Prompt echoes of earlier log lines are not new passes.

    A `Parsed message` dump prints its JSON with literal newlines, so
    an excerpt of the load phase appears as physical lines starting
    with a timestamp, after a separator line. Anchoring the prefix
    alone cannot tell them from real records; the echoed timestamps
    restart at 0.00 while the real log is already at 15.x, so the
    non-decreasing-timestamp rule drops them. Without it, the echo's
    `model loaded` would be chosen and its 9999 MiB KV would appear.
    """
    shard = make_gguf(tmp("echo.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = tmp("echo.log")
    with open(log, "w") as f:
        f.write("0.00.385.468 I load_tensors: loading model tensors, this can take a while... (load_mode = none)\n")
        f.write("0.00.385.469 I llama_kv_cache: size = 100.00 MiB (100 cells, 1 layers, 1/1 seqs), K (f16): 50.00 MiB, V (f16): 50.00 MiB\n")
        f.write("0.00.385.470 I load_tensors: loading model tensors, this can take a while... (load_mode = mmap)\n")
        f.write("0.00.385.471 I llama_kv_cache: size = 100.00 MiB (100 cells, 1 layers, 1/1 seqs), K (f16): 50.00 MiB, V (f16): 50.00 MiB\n")
        f.write("0.00.385.472 I srv  server_run_i: model loaded\n")
        f.write("15.25.581.047 D slot print_timing: id  0 | task 0 | n_gen = 402\n")
        f.write("====21550====\n")
        f.write("0.03.743.635 I load_tensors: loading model tensors, this can take a while... (load_mode = dio)\n")
        f.write("0.03.743.636 I llama_kv_cache: size = 9999.00 MiB (99 cells, 1 layers, 1/1 seqs), K (f16): 4999.00 MiB, V (f16): 5000.00 MiB\n")
        f.write("0.03.743.637 I srv  server_run_i: model loaded\n")
        f.write("15.25.582.047 D slot print_timing: id  0 | task 0 | n_gen = 762\n")
    out = run_budget(log, [shard])
    sel = ll.scan_log(log)
    assert (sel["chosen_pass"], sel["pass_total"]) == (2, 2), out
    assert "9999" not in out, out
    # the boundary stops at the first `model loaded`, not the echo's copy:
    # only the five load-phase lines were read, the rest of the file was not.
    b = ll.scan_boundary(log)
    assert b is not None and b < os.path.getsize(log), (b, os.path.getsize(log))
    # only the five load-phase lines were parsed; `total` counts the one
    # line just past the boundary that the stop check inspected.
    assert sel["log"]["records"] == 5 and sel["log"]["total"] == 6, sel["log"]
    assert sel["log"]["boundary"] == b, sel["log"]
    rows = table_cells(out)
    kv_gib = num(rows["KV CACHE"], "Total GiB")
    assert kv_gib is not None
    assert abs(kv_gib - 100.0 / 1024) < 0.005, out


def test_the_mmap_kv_record_splits_device_and_disk():
    """A pass that states LLAMA_KV_MMAP_DIR's record splits the KV row's bytes.

    The QSA layers' K/V sit in a mapped sparse file (src/llama-kv-cache.cpp),
    and the log states that file's own size beside the device's buffer record,
    which covers the device layers only. The instance row keeps its name from
    the `size =` record; its bytes split between the buffer record's VRAM cell
    and the file's DISK cell - the CPU_Mapped rule counts file pages - and the
    printed total is the records' sum, standing above the raw `size =` figure
    because the file pads every tensor to a 4 KiB page. The record's directory
    prints nowhere: the DISK column already says these bytes are file pages.
    """
    shard = make_gguf(tmp("mmapkv.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("mmapkv.log"), [
        LOAD_PASS_MMAP,
        'llama_kv_cache:       mmap KV buffer size =  13.60 MiB (7 layers, file-backed in /var/kv)',
        'llama_kv_cache:      CUDA0 KV buffer size =  86.40 MiB',
        'llama_kv_cache: size = 96.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
        ' K (q8_0): 48.00 MiB, V (q8_0): 48.00 MiB',
        MODEL_LOADED,
    ])
    out = run_budget(log, [shard], ["--source", "on"])
    rows = table_cells(out)
    parent = rows["KV CACHE"]
    inst = next(r for n, r in rows.items()
                if r["is_root"] is False and "Layers" in n)
    assert not any(n.startswith("mmap KV") for n in rows), rows  # no separate row
    assert "/var/kv" not in out, out  # the record's directory prints nowhere
    # the instance row keeps its name from the size record; its bytes split
    assert num(inst, "VRAM GiB") == round(86.40 / 1024, 2), inst
    assert num(inst, "DISK GiB") == round(13.60 / 1024, 2), inst
    # the printed total is the records' sum, above the size record's 96.00
    assert num(inst, "Total GiB") == round((86.40 + 13.60) / 1024, 2), inst
    # the parent sums the instance row
    assert num(parent, "Total GiB") == round((86.40 + 13.60) / 1024, 2), parent
    assert num(parent, "VRAM GiB") == round(86.40 / 1024, 2), parent
    assert num(parent, "DISK GiB") == round(13.60 / 1024, 2), parent
    assert parent["Source"] == "", parent  # a parent with children names no source


def test_the_plain_buffer_needle_does_not_swallow_the_mmap_record():
    """The file-backed record is read once, by its own needle.

    The mmap line also matches the plain `KV buffer size` needle's shape, and
    a plain match would count the file's bytes as a device buffer beside the
    row that already carries them: the parent's VRAM cell would hold the
    file's bytes and its DISK cell the same bytes again. With the mmap label
    excluded from the plain needle, the file's bytes print once, in DISK.
    """
    shard = make_gguf(tmp("swallow.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("swallow.log"), [
        LOAD_PASS_MMAP,
        'llama_kv_cache:       mmap KV buffer size =  13.60 MiB (7 layers, file-backed in /var/kv)',
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
        ' K (q8_0): 50.00 MiB, V (q8_0): 50.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    parent = row_named(all_rows, "KV CACHE")
    assert _num(parent.disk) == round(13.60 / 1024, 2), parent
    assert _num(parent.vram) is None, parent
    assert _num(parent.total) == round(13.60 / 1024, 2), parent


def test_a_draft_contexts_mmap_record_is_the_drafts():
    """A draft context's mmap record is the draft's, tagged by context.

    The MTP draft context maps its one layer too, and prints its own mmap
    record after the `creating MTP draft context` line. Tagged by context like
    the compute and recurrent records, the draft's file-backed bytes land in the
    draft's own instance row - beside the target's, each carrying its context's
    split - and the parent sums both.
    """
    shard = make_gguf(tmp("draftmmap.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("draftmmap.log"), [
        LOAD_PASS_MMAP,
        'llama_kv_cache:       mmap KV buffer size =  13.60 MiB (7 layers, file-backed in /var/kv)',
        'llama_kv_cache:      CUDA0 KV buffer size =  86.40 MiB',
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
        ' K (q8_0): 50.00 MiB, V (q8_0): 50.00 MiB',
        "common_speculative_init_result: creating MTP draft context"
        " against the target model '/m.gguf'",
        'llama_kv_cache:       mmap KV buffer size =   2.00 MiB (1 layers, file-backed in /var/kv)',
        'llama_kv_cache:      CUDA0 KV buffer size =  18.00 MiB',
        'llama_kv_cache: size =  20.00 MiB (  40 cells,  1 layers,  1/1 seqs),'
        ' K (f16): 10.00 MiB, V (f16): 10.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, root_rows = rows_for(log, [shard])
    roots = {r.name for r in root_rows}
    assert not any(r.name.strip().startswith("mmap KV") for r in all_rows)
    inst = [r for r in all_rows if r.name not in roots and "Layers" in r.name]
    assert len(inst) == 2, inst  # the target's and the draft's
    # each instance row carries its own context's split, not the other's
    vr = sorted(x for x in (_num(r.vram) for r in inst) if x is not None)
    dk = sorted(x for x in (_num(r.disk) for r in inst) if x is not None)
    assert vr == [round(18.00 / 1024, 2), round(86.40 / 1024, 2)], vr
    assert dk == [round(2.00 / 1024, 2), round(13.60 / 1024, 2)], dk
    parent = row_named(all_rows, "KV CACHE")
    assert _num(parent.disk) == round((13.60 + 2.00) / 1024, 2), parent
    assert _num(parent.vram) == round((86.40 + 18.00) / 1024, 2), parent
    assert _num(parent.total) == round((86.40 + 13.60 + 18.00 + 2.00) / 1024, 2), parent


def test_rotation_stays_on_device_under_file_backed_kv():
    """The rotation matrices of file-backed layers stay on the device.

    llama.cpp allocates them on the layer's device buffer, not the file-backed
    cache (init_rotation, src/llama-kv-cache.cpp), so the Rotation Buffers row
    reads its own record's placement: VRAM, beside the instance row whose bytes
    split into VRAM and DISK. The parent's figure is the instance row's sum.
    """
    shard = make_gguf(tmp("rotkv.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("rotkv.log"), [
        LOAD_PASS_MMAP,
        'llama_kv_cache:       mmap KV buffer size =  13.60 MiB (7 layers, file-backed in /var/kv)',
        'llama_kv_cache:      CUDA0 KV buffer size =  86.40 MiB',
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
        ' K (q8_0): 50.00 MiB, V (q8_0): 50.00 MiB',
        'init_rotation:       CUDA0 rotation buffer size =   1.25 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    rot = row_named(all_rows, "Rotation Buffers")
    assert _num(rot.vram) == round(1.25 / 1024, 2), rot
    assert _num(rot.disk) is None, rot
    parent = row_named(all_rows, "KV CACHE")
    assert _num(parent.total) == round((86.40 + 13.60) / 1024, 2), parent


def test_kv_without_mmap_keeps_its_size_total():
    """Without the mmap record, the `size =` record is still the printed total.

    The buffer records sit beside the instance rows in every KV cache log, and
    switching the total to them without the file-backed record would change
    every frame that never used LLAMA_KV_MMAP_DIR: the split is the record's,
    not the table's.
    """
    shard = make_gguf(tmp("nommap.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("nommap.log"), [
        LOAD_PASS_MMAP,
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
        ' K (q8_0): 50.00 MiB, V (q8_0): 50.00 MiB',
        'llama_kv_cache:      CUDA0 KV buffer size =  86.40 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    assert _num(row_named(all_rows, "KV CACHE").total) == round(100.0 / 1024, 2)
    assert not any(r.name.strip().startswith("mmap KV") for r in all_rows)


def test_place_of_reads_the_buffer_types():
    """A buffer type's name says its column: `CPU_Mapped` file pages, a host
    name host memory, a backend name the device."""
    assert ll.place_of("CPU_Mapped") == "disk"
    assert ll.place_of("CUDA_Host") == "host"
    assert ll.place_of("CUDA0") == "device"


def test_the_indexer_record_names_the_next_cache():
    """The indexer record names the row from its cell count alone.

    The cache the record names is the NEXT `size =` record, and the row's quants
    come from that cache's own figures: the indexer needle reads the name and
    nothing else.
    """
    shard = make_gguf(tmp("idxnotype.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("idxnotype.log"), [
        LOAD_PASS_MMAP,
        'operator(): creating indexer KV cache, size = 250112 cells',
        'llama_kv_cache: size =  40.00 MiB ( 250112 cells,  1 layers,  1/1 seqs),'
        ' K (q4_0): 40.00 MiB, V (q4_0):  0.00 MiB',
        MODEL_LOADED,
    ])
    all_rows, _roots = rows_for(log, [shard])
    assert row_named(all_rows, "Indexer (1 Layers, 250K: q4_0)").total is not None
    assert not any(r.name.strip().startswith("1 Layers") for r in all_rows), all_rows


def test_a_cache_whose_labels_disagree_states_no_column():
    """Layer records naming two columns leave every placement cell a dash.

    One cache whose layer records name a host buffer and a device cannot print
    one placement column - its bytes are in both - so the row sums them in Total
    and dashes every column, and its Source cell says the placement is mixed.
    """
    shard = make_gguf(tmp("mixedkv.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("mixedkv.log"), [
        LOAD_PASS_MMAP,
        'llama_kv_cache: layer 0: dev = CPU',
        'llama_kv_cache: layer 1: dev = CUDA0',
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  2 layers,  1/1 seqs),'
        ' K (q4_0): 50.00 MiB, V (q4_0): 50.00 MiB',
        MODEL_LOADED,
    ], levels=["info", "debug", "debug", "info", "info"])
    all_rows, _roots = rows_for(log, [shard])
    parent = row_named(all_rows, "KV CACHE")
    assert _num(parent.total) == round(100.0 / 1024, 2), parent
    for cell in (parent.vram, parent.ram, parent.disk):
        assert _num(cell) is None, ("two columns: no cell claims one", parent)
    inst = next(r for r in all_rows if "Layers" in r.name and not r.name.startswith("KV"))
    assert inst.source == "log (mixed placement)", inst


def test_quoted_indexer_chatter_is_not_parsed():
    """A quoted indexer record is not that record.

    A verbose log quotes the server's own traffic inside prompt text the model
    echoed, and the needles are anchored at the msg start like every other: an
    indented copy of the indexer record stays off the table, so the cache keeps
    the plain instance name.
    """
    shard = make_gguf(tmp("noiseidx.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = tmp("noiseidx.log")
    with open(log, "w") as f:
        f.write(rec(LOAD_PASS_MMAP))
        f.write(rec('  operator(): creating indexer KV cache, size = 250112 cells',
                    level="debug"))
        f.write(rec('llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,'
                    '  1/1 seqs), K (q4_0): 50.00 MiB, V (q4_0): 50.00 MiB'))
        f.write(rec(MODEL_LOADED))
    out = run_budget(log, [shard])
    assert "Indexer" not in out, out


def test_quoted_mmap_kv_is_not_parsed():
    """A quoted mmap record is not that record.

    The needle is anchored at the msg start like every other: an indented copy
    of the mmap record inside echoed traffic does not parse, and its figure
    stays off the table.
    """
    shard = make_gguf(tmp("noisekv.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = tmp("noisekv.log")
    with open(log, "w") as f:
        f.write(rec(LOAD_PASS_MMAP))
        f.write(rec('  llama_kv_cache:       mmap KV buffer size = 9999.00 MiB'
                    ' (7 layers, file-backed in /EVIL/kv)', level="debug"))
        f.write(rec('llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
                    ' K (q8_0): 50.00 MiB, V (q8_0): 50.00 MiB'))
        f.write(rec(MODEL_LOADED))
    out = run_budget(log, [shard])
    assert "9999" not in out and "/EVIL/" not in out, out


def test_quoted_patterns_in_noise_are_not_parsed():
    """Debug chatter that QUOTES a scanned line is not that line.

    A verbose log echoes the server's HTTP traffic, and that traffic quotes
    the very records the parsers look for: patterns stay anchored at the
    msg start, and a line over a MiB is skipped without reading it.
    """
    shard = make_gguf(tmp("noise.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = tmp("noise.log")
    with open(log, "w") as f:
        f.write(rec('srv    update_meta_info: model name:   Fake Model'))  # indented msg
        f.write(rec('  llama_kv_cache: size = 8888.00 MiB ( 1 cells, 1 layers, 1/1 seqs),'
                    ' K (f16): 4444.00 MiB, V (f16): 4444.00 MiB', level="debug"))
        f.write(rec('print_info: file size   = 0.10 GiB (8.00 BPW)'))
        f.write(rec('llama_model_loader: loaded meta data with 3 key-value pairs'
                    ' and 1 tensors from /EVIL/x.gguf'))
        f.write('{"type":"log","time":1,"level":"debug","msg":"'
                + 'load_tensors: loading model tensors, this can take a while'
                  '... (load_mode = none) ' + "x" * (2 << 20) + '"}\n')
        f.write(rec(LOAD_PASS_MMAP))
        f.write(rec(MODEL_LOADED))
    out = run_budget(log, [shard])
    assert "8888" not in out and "Fake Model" not in out and "/EVIL/" not in out, out
    # the megabyte of quoted text quotes the pass-open line without being one
    assert ll.scan_log(log)["pass_total"] == 1, out


def _needle_names():
    """The registry's needles by their registry name, for a readable failure."""
    return {id(v): k for k, v in vars(ll).items()
            if k.startswith("RE_") and hasattr(v, "pattern")}


def test_the_prefix_filter_reads_what_the_walk_reads():
    """The literal filter drops only needles that would have failed anyway.

    A needle is anchored at `^` and opens with literal text, so a record that
    does not start with that literal cannot match it - the filter is equivalent
    to trying every needle, not a heuristic that can miss one. Two things make
    that true, and both are pinned here: the derived prefix is a literal head
    of the pattern (so a needle that matches always starts with it), and no
    needle carries a flag that makes its head non-literal - `re.IGNORECASE`
    matches `tensor ...` against a `^Tensor` needle whose prefix then fails
    `startswith`, and `re.VERBOSE` strips the spaces the prefix carries. Either
    would drop a matching needle silently: no dash, no row.
    """
    names = _needle_names()
    for needle, prefix, _scope, _handler in ll._NEEDLES:
        name = names.get(id(needle))
        assert prefix, name                             # a needle with no literal
        assert needle.pattern.startswith("^" + prefix), name
        assert not any(c in ll._METACHARS for c in prefix), name
        assert not needle.flags & ~(re.UNICODE | re.DOTALL), name
        for msg in CORPUS:
            if needle.match(msg):
                assert msg.startswith(prefix), (name, msg)


def test_needle_shapes_are_the_stated_set():
    """Which needles carry `$`, and the ones that deliberately do not.

    A needle with `$` reads a whole record and nothing more; one without it
    reads a prefix of a longer line. The set is a decision, so it is pinned:
    adding a `$` to a needle that was reading a prefix stops that needle from
    reading its record, which is how a row goes missing with no dash to point
    at - the failure the fit-block reader counts unread rows for. The fit
    needles are in the same set: `RE_FIT_ROWISH` carries no `$` because a row
    it cannot read still belongs to the block.
    """
    names = _needle_names()
    needles = [n for n, _s, _h in ll._RECORDS]
    needles += [v for k, v in vars(ll).items() if k.startswith("RE_FIT")]
    whole = sorted(names[id(n)] for n in needles if n.pattern.endswith("$"))
    assert whole == ["RE_BUFFER", "RE_FALLBACK", "RE_FIT_LINE", "RE_FIT_PLAIN",
                     "RE_KVINDEXER", "RE_KVMMAP", "RE_LAYERNET", "RE_LOADED",
                     "RE_LORA_BUF", "RE_LORA_COUNT", "RE_LORA_TENSOR",
                     "RE_MMPROJ_NAME", "RE_MODEL_NAME", "RE_OVERRIDE"]


def test_dashes_not_zeros():
    """A value with no source prints a labelled dash, and no row at all if
    the whole line item has no source."""
    facts = base_facts()
    facts["kv_rows"] = [kv_row(100.0)]
    all_rows, _roots = ll.build_rows(facts)
    names = {r.name.strip() for r in all_rows}
    assert "MoE CACHE" not in names, sorted(names)  # the log never printed a MoE cache line
    assert row_named(all_rows, "KV CACHE").vram == "-"
    assert "Rotation Buffers" not in names  # no rotation record in this log
    tens = row_named(all_rows, "TENSORS")
    assert tens.vram == "-" and tens.ram == "-" and tens.disk == "-", tens


def test_the_frame_names_no_pass():
    """A load pass is a fact of the parser, not of the frame.

    The pass index used to be printed three times over: `Load:` numbered the
    pass every log-sourced row reads, the fit row numbered the one its record
    printed in, and every placement cell said "the pass's". None of it is a
    quantity, and a reader comparing two frames compares the `Log:` and `parsed`
    lines, not an index the log itself does not print. The scan still chooses
    the last complete pass, and the placement records still come from that one
    pass only, so the selection is proven by what the table reads - here the
    100 MiB KV of the real load, never the trial's 9999 - not by a label.
    """
    shard = make_gguf(tmp("once.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = tmp("once.log")
    make_log_lines(log, [
        LOAD_PASS_NONE,
        'llama_kv_cache: size = 9999.00 MiB ( 99 cells,  1 layers,  1/1 seqs),'
        ' K (f16): 4999.00 MiB, V (f16): 5000.00 MiB',
        LOAD_PASS_MMAP,
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
        ' K (f16): 50.00 MiB, V (f16): 50.00 MiB',
    ])
    with open(log, "a") as f:  # the fit record the load phase prints
        f.write(json.dumps({"type": "fit_memory_breakdown",
                            "data": {"unit": "MiB", "rows": [
                                {"kind": "device", "name": "CUDA0",
                                 "compute": 300.0}]}}) + "\n")
        f.write(rec(MODEL_LOADED, t=1007))
    out = run_budget(log, [shard], ["--header", "on", "--source", "on"])
    assert "pass" not in out, out  # no pass index, and no "the pass's" clause
    rows = table_cells(out)
    assert rows["COMPUTE BUFFER"]["Source"] == "log fit", rows["COMPUTE BUFFER"]
    assert rows["KV CACHE"]["Source"] == "", rows["KV CACHE"]
    # the load line still says what that pass did, in the log's own words
    load = [ln for ln in out.splitlines() if ln.startswith("Load:")]
    assert load and "load_mode = mmap" in load[0], out


def test_a_split_model_shard_count_is_not_an_extra_gguf():
    """`additional N GGUFs metadata loaded` counts the split model's OWN shards.

    llama.cpp states one `loaded meta data ... from` path for a split model, so
    those N loads are the shard files the block above already lists; printing
    the count again read as a model this frame never lists. Only a surplus -
    metadata for a GGUF no listed file explains - earns a line.
    """
    # a split model's own shards: the log states one path (llama.cpp names the
    # head shard) and `locate_gguf_split` expands it to both files, so the
    # model block lists two and the `additional 1` has nothing left to report.
    a = make_gguf(tmp("sp-00001-of-00002.gguf"),
                  [("blk.0.ffn_down_exps.weight", (512, 1048576), I8, 0)])
    make_gguf(tmp("sp-00002-of-00002.gguf"),
              [("blk.1.ffn_down_exps.weight", (512, 1048576), I8, 0)])
    for name, extra, want in (("shard", 1, False), ("surplus", 3, True)):
        log = make_log_lines(tmp("%s.log" % name), [
            "srv    load_model: local path '%s'" % a,
            "llama_model_loader: loaded meta data with 5 key-value pairs "
            "and 2 tensors from %s" % a,
            "llama_model_loader: additional %d GGUFs metadata loaded" % extra,
            MODEL_LOADED,
        ])
        out = run_budget(log, [], ["--header", "on"])
        assert "model (2 files)" in out, out
        stated = "more GGUF's metadata loaded" in out
        assert stated == want, (name, extra, out)
        if want:
            # the surplus is the count this frame cannot account for, not the
            # log's raw N: 3 loads for 2 listed shards leaves 2 to name.
            assert "(log: 2 more GGUF's metadata loaded by that run," \
                " not among the files listed above)" in out, out


def test_an_appended_ple_shard_is_the_models_own_file():
    """`--ple` is appended into the loader, so its tensors are the model's.

    llama.cpp names an appended GGUF with `appended extra GGUF shard <path>`
    and merges its tensors into the model's own list, so the `loaded meta data`
    line's tensor count already includes them. Reading no record from it left
    the model's largest tensor off the table and its block short by that file's
    bytes - a 103 GiB PLE the header could not name. The file joins the model's
    group and its block, and its tensors join the model's categories; opening it
    as another group would print it as a second model with its own total.
    """
    shard = make_gguf(tmp("ple-model.gguf"),
                      [("blk.0.ffn_down_exps.weight", (512, 1048576), I8, 0)])
    ple = make_gguf(tmp("ple-engram.gguf"),
                    [("per_layer_token_embd.weight", (129280, 5120), I8, 0)])
    log = make_log_lines(tmp("ple.log"), [
        "srv    load_model: local path '%s'" % shard,
        "llama_model_loader: appended extra GGUF shard %s"
        " (declared split numbering ignored)" % ple,
        "llama_model_loader: additional 1 GGUFs metadata loaded",
        "llama_model_loader: loaded meta data with 5 key-value pairs "
        "and 2 tensors from %s" % shard,
        LOAD_PASS_MMAP,
        MODEL_LOADED,
    ])
    for args in ([shard], []):  # named on the command line, and located from the log
        out = run_budget(log, args, ["--header", "on"])
        assert "model (2 files)" in out and "ple-engram.gguf" in out, out
        assert "second model" not in out and "draft model" not in out, out
        # the appended file is one of the count, so nothing is left unlisted
        assert "more GGUF's metadata loaded" not in out, out
        rows = table_cells(out)
        assert rows["TENSORS"]["Tensors"] == "2", rows["TENSORS"]
        ple_gib = num(rows["PLE"], "Total GiB")
        assert ple_gib is not None and ple_gib > 0.5, rows["PLE"]
        all_gib = num(rows["TENSORS"], "Total GiB")
        assert all_gib is not None and all_gib > ple_gib, rows["TENSORS"]


def test_recurrent_state_one_buffer_folds_to_the_row():
    """One RS buffer whose cells all equal its parent's row says nothing extra.

    The buffer's own row is dropped - a parent repeating a child's every cell
    adds a line and names no memory the child does not name - and what stays is
    a leaf row, so it keeps that child's Source cell: `log`, the record the
    figure came from. Two buffers, or one that does not fill its parent, stay
    listed as the parts they are, and then the parent names no source at all.
    """
    def frame(name, msgs):
        shard = make_gguf(tmp("rs_%s.gguf" % name),
                          [("token_embd.weight", (4096, 256), I8, 0)])
        log = make_log_lines(tmp("rs_%s.log" % name), msgs)
        return rows_for(log, [shard])[0]

    one = frame("one", [
        LOAD_PASS_MMAP,
        'llama_memory_recurrent: size = 100.00 MiB',
        'llama_memory_recurrent: CUDA0 RS buffer size = 100.00 MiB',
        MODEL_LOADED,
    ])
    # the fold dropped the buffer's own row: no row carries it, and the row
    # that stays is a leaf keeping the child's record as its Source
    assert not any("RS Buffer" in r.name for r in one), [r.name for r in one]
    assert row_named(one, "RECURRENT STATE").source == "log"

    two = frame("two", [
        LOAD_PASS_MMAP,
        'llama_memory_recurrent: size = 150.00 MiB',
        'llama_memory_recurrent: CUDA0 RS buffer size = 100.00 MiB',
        'llama_memory_recurrent: CPU RS buffer size = 50.00 MiB',
        MODEL_LOADED,
    ])
    row_named(two, "RS Buffer (CUDA0)")   # raises if the fold did not happen
    row_named(two, "RS Buffer (CPU)")
    # with both buffers listed under it, the parent states no source: those rows
    # are the records it sums
    assert row_named(two, "RECURRENT STATE").source == ""


def test_rows_with_sub_rows_state_no_source():
    """A root row whose figures sit in the rows under it names no source.

    Its cells are those rows' cells added up, and each row under it says which
    record it read, so a Source cell on the parent restates them - and a `log +
     llama.cpp code` there would name sources for a figure that is nothing but its
    children's arithmetic. A row that stays alone keeps its source: the fold
    (one child that IS the whole row) leaves a leaf row, not a parent, and the
     `TOTAL` row is not a category either, so it prints no Source cell at all.
    """
    facts = base_facts()
    facts["kv_rows"] = [kv_row(100.0), kv_row(50.0)]
    all_rows, root_rows = ll.build_rows(facts)
    assert row_named(all_rows, "KV CACHE").source == ""
    assert row_named(all_rows, "TENSORS").source == ""
    # the instances' own Source cells, which the root row no longer restates
    assert row_named(all_rows, "1 Layers (100K: f16)").source == "log"
    # the rule over the whole frame: the rows carrying no Source are exactly
    # the root categories, plus TOTAL (not a category, so it names no source).
    blank = sorted(r.name.strip() for r in all_rows if r.source == "")
    roots = sorted(r.name.strip() for r in root_rows) + ["TOTAL"]
    assert blank == roots, (blank, roots)


def test_row_titles_spell_their_level():
    """A root row's name is CAPITALIZED, a child's is Title Cased.

    The caps are what tells a reader which level a row is when their eye skips
    the indentation, so the two forms must stay distinct. An acronym is never
    respelled at either level - `SSM Scratch`, `PLE`, `MTP`, `cuBLAS Workspaces`
    keep their caps and `MoE` keeps its lower `o`, since respelling one spells
    a different word - and a parenthetical quotes a record's own identifier
    (`q8_0`, `CUDA0`), so it sits outside the rule. Walked over every log in
    the logs directory, whose frames carry the odd titles no fixture builds
    (`2ND MODEL`, `Engram`, `MTP`), and over the fold's promoted roots, which
    only a one-child runtime block prints.
    """
    def parts(name):
        """The words a title spells, excluding any parenthetical's contents."""
        head = name.partition("(")[0]
        for word in head.split():
            for part in word.split("/"):
                if any(c.isalpha() for c in part):  # `12` and `/` spell nothing
                    yield part

    def offenders(name, is_root):
        bad = []
        for part in parts(name):
            if part in ll.MIXED_ACRONYMS:
                continue  # a mixed-case acronym carries its own spelling
            if part.isupper():
                continue  # an all-caps acronym: `SSM`, `PLE`, `KV`, `RS`, `2ND`
            if not is_root and part[0].isupper() and part[1:].islower():
                continue  # a Title Cased word at the child level
            bad.append(part)
        return bad

    def check_rows(all_rows, root_rows, where):
        bad = [(r.name, offenders(r.name, r in root_rows))
               for r in all_rows if r.name != "TOTAL" and offenders(r.name, r in root_rows)]
        assert not bad, (where, bad)

    def check_frame(out, where):
        bad = [(n, offenders(n, r["is_root"]))
               for n, r in table_cells(out).items() if offenders(n, r["is_root"])]
        assert not bad, (where, bad, out)

    # the fold's promoted roots: `cuBLAS WORKSPACES` where a fit record is absent,
    # `COMPUTE BUFFER` where the log states no `CUDA : ARCHS` figure
    facts = base_facts()
    facts["cc"] = 12.0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)
    all_rows, root_rows = ll.build_rows(facts)
    assert any(r.name == "cuBLAS WORKSPACES" for r in root_rows)
    check_rows(all_rows, root_rows, "a runtime block folded to the workspaces row")
    facts = base_facts()
    facts["fit_compute_dev"] = 300.0
    facts["fit_compute_host"] = None
    facts["ssm_bytes"] = 0
    facts["cublas_bytes"] = 0
    facts["cc"] = None
    all_rows, root_rows = ll.build_rows(facts)
    assert any(r.name == "COMPUTE BUFFER" for r in root_rows)
    check_rows(all_rows, root_rows, "a runtime block folded to the fit row")
    # the indexer cache's own name, at the child level as it prints and as a
    # promoted root would spell it
    facts = base_facts()
    facts["kv_rows"] = [kv_row(100.0, place="device", indexer=True)]
    all_rows, root_rows = ll.build_rows(facts)
    check_rows(all_rows, root_rows, "an indexer KV instance row")
    assert ll.as_root("Indexer (1 Layers, 250K: q4_0)") == "INDEXER (1 Layers, 250K: q4_0)"
    logs_dir, names = available_logs()
    if not names:
        raise Skip("no log in the logs directory (%s) to walk" % logs_dir)
    rendered = []
    for n in names:
        # A log naming absolute paths needs no locator. A log whose shards this
        # machine does not hold cannot yield a frame, so only that tool error
        # is tolerated - anything else is a real failure and must fail the rule.
        out, err, code = run_cli(os.path.join(logs_dir, n))
        if code != 0:
            reason = err.strip().splitlines()[0] if err.strip() else ""
            assert "no model GGUF found" in reason, (n, err)
            continue
        check_frame(out, n)
        rendered.append(n)
    if not rendered:
        raise Skip("no log in %s rendered a frame to walk (%s)" % (logs_dir, names))

    # and the re-spelling the fold uses keeps the acronym exemption
    assert ll.as_root("Compute Buffer") == "COMPUTE BUFFER"
    assert ll.as_root("MoE CACHE") == "MoE CACHE"
    assert ll.as_root("RS Buffer (CUDA0)") == "RS BUFFER (CUDA0)"


def test_no_header_line_restates_the_table():
    """The model's file, its size and its tensor count get one home each.

    The GGUF block lists the file, its size and the log's own figures for it,
    and the table's TENSORS row holds the same bytes; what the header keeps is
    the AGREEMENT between the two sources. A frame that printed the figures
    again in the header had four copies of one number and no extra claim.
    """
    a = make_gguf(tmp("home.gguf"),
                  [("token_embd.weight", (1024, 1048576), I8, 0)])
    log = make_log_lines(tmp("home.log"), [
        "srv    load_model: local path '%s'" % a,
        "llama_model_loader: loaded meta data with 3 key-value pairs "
        "and 1 tensors from %s" % a,
        'print_info: file size   = 1.00 GiB (8.00 BPW)',
        'print_info: file type   = I8',
        LOAD_PASS_MMAP,
        MODEL_LOADED,
    ])
    out = run_budget(log, [], ["--header", "on"])
    for ln in out.splitlines():
        assert not ln.startswith(("Model file:", "File:", "Tensors:")), ln
    # the block states the file, the log's figures and the type it is quantised
    # as; a source states no figure stays a dash, never 0.00
    assert "home.gguf" in out and "(log: 1 tensors, 1.00 GiB)" in out, out
    assert "model (1 file, I8):" in out, out
    # no percentages, no warnings: the frame's cells are the only figures
    # (the `parsed` line names a fraction, not a table figure)
    assert not any("%" in ln for ln in out.splitlines()
                   if not ln.strip().startswith("parsed")), out
    assert not any("WARNING" in ln for ln in out.splitlines()), out


def test_the_model_block_prints_only_a_log_disagreement():
    """The model's log figures get one home: the block's own parenthetical.

    The parenthetical's tensor count IS the block's record's count, and its
    size is the same figure whenever the log's own `print_info: file size`
    and the chosen pass's buffer totals round to the same GiB, so the block
    restated both six lines away. A model whose two log records DISAGREE is
    the case worth a line - the frame has to show the two figures a reader
    would subtract - and a second model keeps its parenthetical, since the
    model block's parenthetical sizes the model alone.
    """
    a = make_gguf(tmp("one.gguf"),
                  [("token_embd.weight", (1024, 1048576), I8, 0)])
    b = make_gguf(tmp("two.gguf"),
                  [("output.weight", (1024, 1048576), I8, 0)])
    out = run_budget(make_log_lines(tmp("agree.log"), [
        "srv    load_model: local path '%s'" % a,
        "llama_model_loader: loaded meta data with 3 key-value pairs and 1 tensors"
        " from %s" % a,
        'print_info: file size   = 1.00 GiB (8.00 BPW)',
        "llama_model_loader: loaded meta data with 3 key-value pairs and 2 tensors"
        " from %s" % b,
        'print_info: file size   = 9.00 GiB (8.00 BPW)',
        LOAD_PASS_MMAP,
        'load_tensors: CUDA0 model buffer size =  1024.00 MiB',
        MODEL_LOADED,
    ]), [], ["--header", "on"])
    totals = [ln.strip() for ln in out.splitlines()
              if ln.strip().startswith("total:")]
    assert any(t.endswith("GiB") for t in totals), out  # the model's, bare
    assert not any("1 tensors, 1.00 GiB" in t for t in totals), out
    assert any("(log: 2 tensors, 9.00 GiB)" in t for t in totals), out
    # the same model, two log records that do not agree on its size
    out2 = run_budget(make_log_lines(tmp("gap.log"), [
        "srv    load_model: local path '%s'" % a,
        "llama_model_loader: loaded meta data with 3 key-value pairs and 1 tensors"
        " from %s" % a,
        'print_info: file size   = 5.00 GiB (8.00 BPW)',
        LOAD_PASS_MMAP,
        'load_tensors: CUDA0 model buffer size =  1024.00 MiB',
        MODEL_LOADED,
    ]), [], ["--header", "on"])
    assert any("log's own records disagree: 1 tensors, 5.00 GiB" in ln
               for ln in out2.splitlines()), out2


def test_the_footnote_explains_only_the_llama_cpp_source_rows_it_prints():
    """A llama.cpp code figure has a footnote entry only when its row is in the frame.

    The footnote's job is to say where a figure that no record states comes
    from; an entry for a row the frame never printed sends the reader looking
    for a number that is not there. SSM Scratch needs the GGUF header's ssm
    fields, cuBLAS Workspaces the log's `CUDA : ARCHS`, and the output-layer
    entry a placement the pass's records only reach through that step.
    """
    facts = base_facts()
    all_rows, root_rows = ll.build_rows(facts)
    assert not any("RUNTIME" in r.name for r in all_rows)
    assert not any("cuBLAS" in r.name for r in all_rows)
    out = ll.build_table(facts, color=False, footer=True)
    assert "(llama.cpp code)" not in out, out  # no llama.cpp code row, so no item
    assert not any("state_size" in ln for ln in out.splitlines()), out

    # with a CUDA arch in the log, the workspaces row appears - and only its entry
    facts = base_facts()
    facts["cc"] = 90.0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)
    all_rows, root_rows = ll.build_rows(facts)
    assert any(r.name == "cuBLAS WORKSPACES" for r in root_rows)
    out2 = ll.build_table(facts, color=False, footer=True)
    lines = out2.splitlines()
    idx = next(i for i, ln in enumerate(lines)
               if ln.startswith(" - cuBLAS WORKSPACES (llama.cpp code): "))
    entry = [lines[idx]]
    for ln in lines[idx + 1:]:
        if ln.startswith(" - ") or not ln.strip():
            break
        entry.append(ln)
    joined = " ".join(entry)
    assert "8 streams" in joined, out2
    assert "32 MiB for CUDA ARCHS" in joined and "9000" in joined, out2  # names THIS log's figure
    assert [ln for ln in out2.splitlines() if "maximum stream count" in ln], out2
    assert not any("state_size" in ln for ln in out2.splitlines()), out2
    assert not any("8 x 4" in ln for ln in out2.splitlines()), out2


def test_the_footnote_lists_only_what_this_frame_prints():
    """Each footnote item names a mark or figure in THIS frame, in reading order.

    The footnote used to carry the same lines whatever the table showed, so a
    reader met a mark explained in a frame that has no such mark, and had to
    work out whether they were reading the wrong table. The items are also one
    markdown list, ordered the way the reader meets them: the `<=` mark in a
    cell, then the llama.cpp code figures in the order their rows print.
    """
    facts = base_facts()
    facts["cc"] = None
    facts["cublas_bytes"] = 0
    facts["ssm_bytes"] = 0
    out = ll.build_table(facts, color=False, footer=True)
    items = [ln for ln in out.splitlines() if ln.startswith(" - ")]
    assert not items, out  # no marks, no derived rows: the list is empty

    # a frame with both scratch rows: their items follow the rows' own order
    facts = base_facts()
    facts["ssm_bytes"] = 1_000_000_000
    facts["cc"] = 12.0
    facts["cublas_bytes"] = int(8 * 32 * 1024 * 1024)
    all_rows, _root_rows = ll.build_rows(facts)
    out2 = ll.build_table(facts, color=False, footer=True)
    items2 = [ln for ln in out2.splitlines()
              if ln.startswith(" - ")]

    def label(ln):
        if ln.startswith(" - "):
            return ln.split(" - ")[1].split(":")[0]
        return ""
    want = [r.name.strip() for r in all_rows
           if r.name.strip() in ("SSM Scratch", "cuBLAS Workspaces")]
    got = [label(ln) for ln in items2
           if label(ln) in ("SSM Scratch (llama.cpp code)",
                            "cuBLAS Workspaces (llama.cpp code)")]
    assert want == ["SSM Scratch", "cuBLAS Workspaces"], (want, got, out2)
    assert got == ["SSM Scratch (llama.cpp code)", "cuBLAS Workspaces (llama.cpp code)"], (got, out2)
    # the marks come before the llama.cpp code figures: a reader meets them in the table
    first_derived = next(i for i, ln in enumerate(items2) if "(llama.cpp code)" in ln)
    assert all("llama.cpp code" not in ln for ln in items2[:first_derived]), items2
    assert any("<= in a cell" in ln for ln in items2[:first_derived]), out2


def test_the_other_row_names_its_unclassified_tensors():
    """The unclassified bucket explains itself where its figure is printed."""
    facts = base_facts()
    facts["categories"] = {
        "Other": {"count": 2, "total_bytes": int(1.00 * 1024**3) + int(0.012 * 1024**3),
                  "device_bytes": 0, "host_bytes": 0,
                  "disk_bytes": 0},
    }
    facts["tensors"] = {"total": int(1.00 * 1024**3) + int(0.012 * 1024**3),
                       "dev": 0, "host": 0, "disk": 0, "count": 2}
    all_rows, _roots = ll.build_rows(facts)
    other = row_named(all_rows, "Other")
    assert other.count == "2", other
    assert other.source == "GGUF + log", other
    out = ll.build_table(facts, color=False)
    assert not any("WARNING" in ln for ln in out.splitlines()), out


def test_cli_exit_codes():
    """Bad input exits non-zero naming the problem; nothing about the input defaults."""
    missing = tmp("nope.log")
    _out, err, code = run_cli()
    assert code == 1 and "no log given" in err, (code, err)
    assert "a log path is required" in err, (code, err)  # names what is required
    _out, err, code = run_cli("--frobnicator")
    assert code == 2 and "unrecognized arguments" in err, (code, err)
    _out, err, code = run_cli(missing)
    assert code == 1 and "log file not found" in err, (code, err)
    good = make_log_lines(tmp("good.log"),
                          [MODEL_LOADED])
    _out, err, code = run_cli(good, tmp("nope.gguf"))
    assert code == 1 and "shard file not found" in err, (code, err)


def test_read_only_contract():
    """Reading the input files may not perturb them.

    The budget table costs its numbers only while nothing it touches changes:
    the GGUFs, the log and the scan's own mapping are all opened read-only.
    Checked against the parse tree, so a comment explaining that llama.cpp opens
    its own log with fopen(path, "w") passes while a Python open in write mode
    would not. `check.py` is exempt on purpose: its goldens are writes, into the
    directory its caller names.
    """
    allowed = {"argparse", "ctypes", "json", "math", "os", "re", "struct",
               "sys", "time", "typing", "mmap",
               # dataclasses builds the row value type: a name and a default,
               # no file, no process, no socket - the same kind of import as
               # `typing`, and here for `Row`, whose fields the tests read.
               "dataclasses",
               # snapshot is a local module this checkout owns: the dispatcher
               # imports it lazily for the `snapshot` subcommand. No file, no
               # process, no socket in llama_lens.py itself - the writes,
               # subprocess, and HTTP live in snapshot.py, outside this scan,
               # exactly as check.py is exempt.
               "snapshot"}
    forbidden_calls = {"system", "popen", "remove", "unlink", "rmdir", "makedirs",
                       "mkdir", "rename", "symlink", "link", "chmod", "utime", "kill",
                       "fsync", "ftruncate", "truncate", "urlopen", "Request",
                       "HTTPConnection", "HTTPSConnection", "Popen", "check_output",
                       "check_call", "run", "getoutput", "connect", "send", "recv"}
    forbidden_names = {"O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND",
                       "PROT_WRITE", "MAP_WRITE", "ACCESS_WRITE", "ACCESS_DEFAULT"}

    src_name = "llama_lens.py"
    src_text = open(os.path.join(HERE, src_name), "rb").read().decode()
    problems = []
    for node in ast.walk(ast.parse(src_text)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    problems.append((node.lineno, "import " + alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] not in allowed:
                problems.append((node.lineno, "from " + node.module))
        elif isinstance(node, ast.Call):
            attr = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if attr in forbidden_calls:
                problems.append((node.lineno, "call " + attr))
            if attr == "open":
                mode = None
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    mode = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                        mode = kw.value.value
                if mode is not None and isinstance(mode, str) and any(c in mode for c in "wax+"):
                    problems.append((node.lineno, "open mode %r" % mode))
            if attr == "mmap" and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Name) and \
                    node.func.value.id == "mmap":
                # the scan boundary's mapping of the log: read-only, never the
                # ACCESS_DEFAULT that would let a stray write through.
                if "ACCESS_READ" not in ast.dump(node):
                    problems.append((node.lineno, "mmap without ACCESS_READ"))
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
            problems.append((node.lineno, node.attr))
    assert not problems, problems
    assert "PROT_WRITE" not in src_text


def make_plain_log(path, msgs, levels=None, color=False):
    """Write plain-text log lines from the given msg strings.

    Each line is `<timestamp> <level> <message>`, the default llama.cpp
    log format. The timestamp is a dotted decimal, the level a single
    char (I=info), and the message the source + content that the
    JSONL record's `msg` field carries.

    `color=True` writes the colored shape a plain log carries when llama.cpp
    believes it is on a terminal - `--log-file` included, since the color
    choice is the process's, not the stream's: the timestamp carries a
    \x1b[34m prefix and the level letter a \x1b[32m one, each closed by an
    \x1b[0m reset, so the line opens with an escape and the bare
    `<timestamp> <level> ` shape exists only once the codes are stripped.
    """
    levels = levels or ["I"] * len(msgs)
    with open(path, "w") as f:
        for i, (m, lvl) in enumerate(zip(msgs, levels)):
            if color:
                f.write("\x1b[34m0.00.%03d.%03d\x1b[0m \x1b[32m%s \x1b[0m%s\n"
                        % (i, i, lvl, m))
            else:
                f.write("0.00.%03d.%03d %s %s\n" % (i, i, lvl, m))
    return path


def test_plain_log_parses_the_same_facts():
    """A plain-text log parses the same facts as its JSONL twin."""
    log = tmp("plain.log")
    msgs = [
        'load_tensors: layer 0 assigned to device CUDA0',
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs), '
        'K (f16): 50.00 MiB, V (f16): 50.00 MiB',
        'llama_memory_recurrent: size = 50.00 MiB',
        MODEL_LOADED,
    ]
    make_plain_log(log, msgs)
    L = ll.scan_log(log)
    assert L["log_facts"]["model_loaded"]
    assert L["log_facts"]["load_modes"] == []
    assert L["load_passes"][0]["kv_seq"] is not None
    assert L["load_passes"][0]["recurrent"] is not None


def test_a_colored_plain_log_parses_the_same_facts():
    """A color-coded plain log parses the same facts as its color-free twin.

    A plain log written while llama.cpp thinks it is on a terminal is
    color-coded, and the codes wrap the timestamp: the line opens with
    \x1b[34m, so the `<timestamp> <level> ` shape a record test wants only
    appears once `_strip_ansi` has run. Testing that shape against the raw
    line drops EVERY line of such a log: the frame then prints an empty
    table - every log-sourced cell a dash, exit 0 - for the very format
    `_strip_ansi` documents. The fit block is in here for the same reason:
    its header line carries codes, and its device lines are continuation
    lines the block reader strips for itself.
    """
    msgs = [
        'load_tensors: loading model tensors, this can take a while... (load_mode = mmap)',
        'sched_reserve:      CUDA0 compute buffer size =  546.02 MiB',
        'sched_reserve:  CUDA_Host compute buffer size =  311.78 MiB',
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs), '
        'K (f16): 50.00 MiB, V (f16): 50.00 MiB',
        "common_memory_breakdown_print: | memory breakdown [MiB] | total    free     self   model   context   compute    unaccounted |",
        "common_memory_breakdown_print: |   - CUDA0 (RTX 5080)   | 15868 = 13696 + (11713 =  8089 +    3144 +     479) +       -9541 |",
        "common_memory_breakdown_print: |   - Host               |                    540 =   265 +       0 +     275                |",
        MODEL_LOADED,
    ]
    plain = make_plain_log(tmp("plain_twin.log"), msgs)
    colored = make_plain_log(tmp("plain_colored.log"), msgs, color=True)
    a, b = ll.scan_log(plain), ll.scan_log(colored)
    assert b["log"]["records"] == a["log"]["records"] > 0, (a["log"], b["log"])
    assert b["log_facts"]["model_loaded"], b["log_facts"]
    assert b["log_facts"]["load_modes"] == ["mmap"], b["log_facts"]["load_modes"]
    # the same chosen pass, record for record: the codes cost no fact
    assert b["chosen_pass"] == a["chosen_pass"], (a["chosen_pass"], b["chosen_pass"])
    assert (b["load_passes"][b["chosen_pass"]]
            == a["load_passes"][a["chosen_pass"]]), b["load_passes"][b["chosen_pass"]]
    assert (b["log_facts"]["fit"]["rows"] == a["log_facts"]["fit"]["rows"]
            and len(b["log_facts"]["fit"]["rows"]) == 2), b["log_facts"]["fit"]


def test_plain_fit_block_is_parsed():
    """The multi-line fit breakdown block parses to the same rows as JSONL.

    Uses the newer common_memory_breakdown_print format that the live
    plain log emits: a header line plus device lines with | separators
    and a trailing |.
    """
    log = tmp("plain_fit.log")
    lines = [
        "common_memory_breakdown_print: | memory breakdown [MiB] | total    free     self   model   context   compute    unaccounted |",
        "common_memory_breakdown_print: |   - CUDA0 (RTX 5080)   | 15868 = 13696 + (11713 =  8089 +    3144 +     479) +       -9541 |",
        "common_memory_breakdown_print: |   - Host               |                    540 =   265 +       0 +     275                |",
        MODEL_LOADED,
    ]
    make_plain_log(log, lines)
    L = ll.scan_log(log)
    assert L["log_facts"]["model_loaded"]
    fit = L["log_facts"]["fit"]
    assert fit is not None
    assert len(fit["rows"]) == 2
    cuda = fit["rows"][0]
    assert cuda["kind"] == "device"
    assert cuda["name"] == "CUDA0"
    assert cuda["total"] == 15868
    assert cuda["free"] == 13696
    assert cuda["compute"] == 479.0
    host = fit["rows"][1]
    assert host["kind"] == "host"
    assert host["name"] == "Host"
    # a host row states no device total and has no free figure: its four numbers
    # are `self = model + context + compute`, the same columns the JSONL twin
    # gives a `kind: "host"` row, and `compute` is the figure the Compute Buffer
    # row's RAM cell prints.
    assert host["self"] == 540 and host["model"] == 265 and host["context"] == 0
    assert host["compute"] == 275.0, host
    assert "total" not in host and "free" not in host, host


def test_plain_fit_block_old_format_is_parsed():
    """The older fit memory breakdown: header with : separators still parses.

    A Host line states `self = model + context + compute` and no device total
    or free figure, so its four numbers add up (`1759 = 1084 + 300 + 375`).
    Reading them as `total` / `free` / `context` / `unaccounted` instead loses
    the `compute` column, which is the figure the Compute Buffer row's RAM cell
    prints.
    """
    log = tmp("plain_fit_old.log")
    lines = [
        "fit memory breakdown:",
        "  - CUDA0 (RTX 5080)  : 15868 = 13752 + (13092 = 12291 +  222 + 579) + -1023",
        "  - Host             :  1759 =  1084 +   300 +   375",
        MODEL_LOADED,
    ]
    make_plain_log(log, lines)
    L = ll.scan_log(log)
    assert L["log_facts"]["model_loaded"]
    fit = L["log_facts"]["fit"]
    assert fit is not None
    assert len(fit["rows"]) == 2
    cuda = fit["rows"][0]
    assert cuda["kind"] == "device"
    assert cuda["name"] == "CUDA0"
    assert cuda["total"] == 15868
    assert cuda["free"] == 13752
    assert cuda["compute"] == 579.0
    host = fit["rows"][1]
    assert host["kind"] == "host"
    assert host["name"] == "Host"
    assert host["self"] == 1759 and host["model"] == 1084 and host["context"] == 300
    assert host["compute"] == 375.0, host
    assert "total" not in host and "free" not in host, host


def test_a_padded_fit_block_is_parsed():
    """A newer build right-aligns the parenthesised figure; the needle reads it.

    Its device line reads `( 8558 =  1264 +     267 +    7026)` - a space
    between the `(` and the `self` value where the older build's digits touched
    it. A needle insisting they touch matched no row of such a block, and the
    block reader stops at the first line it does not recognise, so such a run
    printed no `Compute Buffer` row at all: a parse gap dressed up as a
    category the run never allocated. The figures are a real run's.
    """
    log = tmp("plain_fit_padded.log")
    lines = [
        "common_memory_breakdown_print: | memory breakdown [MiB] "
        "| total    free     self   model   context   compute    unaccounted |",
        "common_memory_breakdown_print: |   - CUDA0 (RTX 5080)   "
        "| 15868 = 14324 + ( 8558 =  1264 +     267 +    7026) +       -7014 |",
        "common_memory_breakdown_print: |   - Host               "
        "|                  15625 = 15535 +       0 +      90                |",
        MODEL_LOADED,
    ]
    make_plain_log(log, lines)
    fit = ll.scan_log(log)["log_facts"]["fit"]
    assert fit is not None, "the padded block parsed as no record"
    assert fit["unparsed_rows"] == 0, fit
    assert len(fit["rows"]) == 2, fit
    cuda, host = fit["rows"]
    assert cuda["name"] == "CUDA0" and cuda["kind"] == "device"
    assert cuda["total"] == 15868 and cuda["free"] == 14324
    assert cuda["self"] == 8558 and cuda["model"] == 1264
    assert cuda["context"] == 267 and cuda["compute"] == 7026.0, cuda
    assert cuda["unaccounted"] == -7014, cuda
    assert host["name"] == "Host" and host["compute"] == 90.0, host


def test_an_unread_fit_row_prints_a_dash_naming_it():
    """A row of an opened block the needles cannot read stays on the page.

    The block reader used to stop at the first line it did not recognise, so
    one column more in llama.cpp's device line took the whole `Compute Buffer`
    row off the table with nothing to say why. Reading on and counting that
    row keeps the figures the block does state, prints a dash for the one it
    does not, and names the unread row in the Source cell.
    """
    shard = make_gguf(tmp("unread.gguf"),
                      [("blk.0.ffn_down_exps.weight", (512, 1024), I8, 0)])
    log = tmp("unread.log")
    lines = [
        LOAD_PASS_NONE,
        "cmn  common_param: system_info: n_threads = 8 (n_threads_batch = 8) / 16 "
        "| CUDA : ARCHS = 1200 | USE_GRAPHS = 1",
        "common_memory_breakdown_print: | memory breakdown [MiB] "
        "| total    free     self   model   context   compute    unaccounted |",
        # four figures inside the parens where both needles spell three sums:
        # neither reads this line, and the Host line under it still does.
        "common_memory_breakdown_print: |   - CUDA0 (RTX 5080)   "
        "| 15868 = 14324 + ( 8558 =  1264 +     267 +    7026 + 5) +       -7014 |",
        "common_memory_breakdown_print: |   - Host               "
        "|                  15625 = 15535 +       0 +      90                |",
        MODEL_LOADED,
    ]
    make_plain_log(log, lines)
    fit = (ll.scan_log(log)["log_facts"]["fit"] or {})
    assert fit.get("unparsed_rows") == 1, fit
    assert len(fit.get("rows", [])) == 1, fit
    all_rows, _roots = rows_for(log, [shard])
    row = row_named(all_rows, "Compute Buffer")
    assert row.source == "log fit (1 row unread)", row
    assert _num(row.vram) is None, row  # the unread row's figure: a dash
    host_mib = _num(row.ram)
    assert host_mib is not None and abs(host_mib - 90.0 / 1024) < 0.005, row


def test_a_plain_fit_block_hosts_its_compute_in_the_ram_cell():
    """The plain block fills the same cells the JSONL twin does.

    Its two line shapes are its two row kinds: a device line states
    `total = free + (self = model + context + compute) + unaccounted`, a Host
    line only `self = model + context + compute`. That last number is the host
    row's `compute` - the figure the `Compute Buffer` row prints in its RAM
    cell and adds into its Total - and reading the four numbers as the device
    row's columns instead lost it, leaving the RAM cell a dash.
    """
    shard = make_gguf(tmp("plain_ram.gguf"),
                      [("blk.0.ffn_down_exps.weight", (512, 1024), I8, 0)])
    log = tmp("plain_ram.log")
    lines = [
        LOAD_PASS_NONE,
        "cmn  common_param: system_info: n_threads = 8 (n_threads_batch = 8) / 16 "
        "| CUDA : ARCHS = 1200 | USE_GRAPHS = 1",
        'llama_kv_cache: size = 100.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
        ' K (f16): 50.00 MiB, V (f16): 50.00 MiB',
        "common_memory_breakdown_print: | memory breakdown [MiB] "
        "| total    free     self   model   context   compute    unaccounted |",
        "common_memory_breakdown_print: |   - CUDA0 (RTX 5080)   "
        "| 15868 = 14007 + (10522 =  1264 +     267 +    8990) +       -8661 |",
        "common_memory_breakdown_print: |   - Host               "
        "|                  15625 = 15535 +       0 +      90                |",
        MODEL_LOADED,
    ]
    make_plain_log(log, lines)
    all_rows, _roots = rows_for(log, [shard])
    fit = row_named(all_rows, "Compute Buffer")
    assert fit.source == "log fit", fit
    for cell, want in ((fit.total, 8990.0 + 90.0), (fit.vram, 8990.0),
                       (fit.ram, 90.0)):
        got = _num(cell)
        assert got is not None, (cell, fit)
        assert abs(got - want / 1024) < 0.005, (cell, fit)


def test_a_quoted_fit_block_in_prompt_text_opens_no_block():
    """Prompt text that quotes a fit block is not one.

    A verbose log echoes the conversation the server is serving, and that
    conversation quotes whole fit blocks - the header line and all - as escaped
    `\\n` inside one JSON line. The block needle is anchored at the msg start,
    so a quoted header opens no block and the quoted figures reach no cell.
    """
    shard = make_gguf(tmp("quoted.gguf"),
                      [("blk.0.ffn_down_exps.weight", (512, 1024), I8, 0)])
    log = tmp("quoted.log")
    lines = [
        ('Parsed message: {"role":"assistant","content":'
         '"the log has a block:\\n'
         'common_memory_breakdown_print: | memory breakdown [MiB] '
         '| total free self model context compute unaccounted |\\n'
         'common_memory_breakdown_print: |   - Host               '
         '| 999999 = 1 + 2 + 999999                |"}'),
        "cmn  common_param: system_info: n_threads = 8 (n_threads_batch = 8) / 16 "
        "| CUDA : ARCHS = 1200 | USE_GRAPHS = 1",
        "common_memory_breakdown_print: | memory breakdown [MiB] "
        "| total    free     self   model   context   compute    unaccounted |",
        "common_memory_breakdown_print: |   - CUDA0 (RTX 5080)   "
        "| 15868 = 14007 + (10522 =  1264 +     267 +    8990) +       -8661 |",
        "common_memory_breakdown_print: |   - Host               "
        "|                  15625 = 15535 +       0 +      90                |",
        MODEL_LOADED,
    ]
    with open(log, "w") as f:
        for i, l in enumerate(lines):
            f.write("%03d.00.%03d.%03d D %s\n" % (i, i, i, l))
    out = run_budget(log, [shard])
    assert "999999" not in out, out
    fit = table_cells(out)["Compute Buffer"]
    host_mib = num(fit, "RAM GiB")
    assert host_mib is not None, fit  # a quoted block would leave it a dash
    assert abs(host_mib - 90.0 / 1024) < 0.005, fit


def test_build_table_from_facts():
    """build_table returns the printed table text from a facts dict, no log needed.

    A small facts dict exercises the TENSORS, KV CACHE, RECURRENT STATE, and
    RUNTIME blocks plus the TOTAL row and the footnote; the returned
    text carries the `<=` mark on the two scratch cells and names the sources.
    """
    facts = {
        "categories": {"q8_0": {"count": 10, "total_bytes": 1_000_000_000,
                                "device_bytes": 500_000_000, "host_bytes": 0,
                                "disk_bytes": 500_000_000}},
        "tensors": {"total": 1_000_000_000, "dev": 500_000_000, "host": 0,
                   "disk": 500_000_000, "count": 10},
        "kv_rows": [kv_row(100.0, dev=100.0, layers=32, k_quant="q8_0",
                           v_quant="q4_0", v_mib=50.0)],
        "rotation": [],
        "rot_mib": 0.0,
        "recur_mib": 50.0, "recur_place": "device", "rs_rows": [],
        "fit_compute_dev": 100.0, "fit_compute_host": 50.0, "fit_unread_rows": 0,
        "compute_rows": [], "nextn_mib": None, "nextn_place": None,
        "moe": [], "moe_host": [],
        "proj_nt": None,
        "proj_total_mib": None, "proj_model_mib": None,
        "proj_compute_mib": None, "proj_place": "device",
        "proj_tensors": {},
        "draft_bytes": 0, "draft_tensors": {},
        "draft_buf": [],
        "draft_ctx": False,
        "lora_bytes": None, "lora_tensors": {},
        "lora_buf": [], "lora_count": None,
        "ssm_bytes": 1_000_000_000, "cublas_bytes": 256_000_000,
        "cc": 12.0,
    }
    text = ll.build_table(facts, color=False, footer=True)

    # The header line
    assert "Category" in text
    assert "Tensors" in text
    assert "Total GiB" in text

    # TENSORS root row and its child
    assert "TENSORS" in text
    assert "  q8_0" in text

    # KV CACHE with its instance row
    assert "KV CACHE" in text
    assert "32 Layers (100K: q8_0/q4_0)" in text

    # RECURRENT STATE
    assert "RECURRENT STATE" in text

    # RUNTIME with its children
    assert "RUNTIME" in text
    assert "  Compute Buffer" in text
    assert "  SSM Scratch" in text
    assert "  cuBLAS Workspaces" in text

    # The TOTAL row
    assert "TOTAL" in text

    # The `<=` mark on the SSM and cuBLAS cells
    assert "<=0.93" in text  # SSM: 1_000_000_000 bytes ≈ 0.93 GiB
    assert "<=0.24" in text  # cuBLAS: 256_000_000 bytes ≈ 0.24 GiB

    # The footnote
    assert "How to read the table:" in text
    assert "<= in a cell" in text
    assert "SSM Scratch" in text
    assert "cuBLAS Workspaces" in text
    # The SSM footnote names the GGUF header's inputs
    assert "ssm.state_size" in text
    # The cuBLAS footnote names this log's own CUDA ARCHS figure
    assert "CUDA ARCHS" in text


def _color_facts():
    """A facts dict with three TENSORS categories of different sizes, so the
    gradient has a min, a median, and a max to colour."""
    f = base_facts()
    f["categories"] = {
        "Small": {"count": 1, "total_bytes": 268435456,   # 0.25 GiB
                  "device_bytes": 268435456, "host_bytes": 0,
                  "disk_bytes": 0},
        "Mid":   {"count": 1, "total_bytes": 536870912,   # 0.50 GiB
                  "device_bytes": 0, "host_bytes": 536870912,
                  "disk_bytes": 0},
        "Large": {"count": 1, "total_bytes": 1073741824,  # 1.00 GiB
                  "device_bytes": 0, "host_bytes": 0,
                  "disk_bytes": 1073741824},
    }
    f["tensors"] = {"total": 1879008192, "dev": 268435456,
                   "host": 536870912, "disk": 1073741824, "count": 3}
    return f


def test_color_gradient_applies_per_column():
    """Each GiB column is coloured by the fraction of the column's TOTAL
    that each row occupies: 100% is red, 0% is green. Every row (root
    and child) is coloured; a parent's fraction is the sum of its
    children's, so the percentages add up."""
    f = _color_facts()
    out = ll.build_table(f, color=True)
    ansi = re.findall(r"\x1b\[[0-9;]*m", out)
    assert ansi, "no ANSI codes in the colored output"
    # The TOTAL row must not be coloured: strip it and check the rest.
    lines = out.splitlines()
    total_idx = next(i for i, ln in enumerate(lines) if ln.startswith("TOTAL"))
    total_line = lines[total_idx]
    assert "\x1b[" not in total_line, ("the TOTAL row carries a colour",
                                       total_line)
    # Root rows carry a colour; children do too.
    tensors_line = next(ln for ln in lines if ln.startswith("TENSORS"))
    assert "\x1b[" in tensors_line, ("the TENSORS root row is not coloured",
                                     tensors_line)
    small_line = next(ln for ln in lines if "Small" in ln)
    assert "\x1b[" in small_line, ("a child row is not coloured",
                                   small_line)
    # The TENSORS root row is the largest Total: it should be red
    # (PALETTE[0], \x1b[38;5;196m) or close to it.
    assert "\x1b[38;5;196m" in tensors_line \
        or "\x1b[38;5;200m" in tensors_line, \
        ("the TENSORS root row is not red", tensors_line)


def test_color_excludes_total_and_dashes():
    """The TOTAL row and every dash carry no ANSI code at all."""
    f = _color_facts()
    out = ll.build_table(f, color=True)
    lines = out.splitlines()
    total_idx = next(i for i, ln in enumerate(lines) if ln.startswith("TOTAL"))
    assert "\x1b[" not in lines[total_idx], ("TOTAL row is coloured",
                                               lines[total_idx])
    # Dashes: find a row that has a dash in a GiB column and confirm
    # the dash itself is not coloured.
    for ln in lines:
        if "\x1b[" in ln:
            # Every coloured line must have its colour only on a numeric cell,
            # never on a dash.
            for m in re.finditer(r"\x1b\[[0-9;]*m", ln):
                after = ln[m.end():m.end() + 1]
                assert after != "-", ("a dash is coloured", ln)


def test_color_off_strips_ansi():
    """With color=False the output carries no ANSI escape at all."""
    f = _color_facts()
    out = ll.build_table(f, color=False)
    assert "\x1b[" not in out, ("color=False still carries ANSI",
                                out[:200])
    # And the numbers are still there, just uncoloured.
    assert "0.25" in out and "0.50" in out and "1.00" in out


def test_field_value_types():
    """_read_field_value parses every scalar type the GGUF spec defines."""
    buf = bytearray(64)
    # UINT8
    buf[0] = 42
    val, off = gr._read_field_value(buf, 0, gr.UINT8)
    assert val == 42 and off == 1
    # INT8
    struct.pack_into("<b", buf, 1, -42)
    val, off = gr._read_field_value(buf, 1, gr.INT8)
    assert val == -42 and off == 2
    # UINT16
    struct.pack_into("<H", buf, 2, 1234)
    val, off = gr._read_field_value(buf, 2, gr.UINT16)
    assert val == 1234 and off == 4
    # INT16
    struct.pack_into("<h", buf, 4, -1234)
    val, off = gr._read_field_value(buf, 4, gr.INT16)
    assert val == -1234 and off == 6
    # UINT32
    struct.pack_into("<I", buf, 6, 123456)
    val, off = gr._read_field_value(buf, 6, gr.UINT32)
    assert val == 123456 and off == 10
    # INT32
    struct.pack_into("<i", buf, 10, -123456)
    val, off = gr._read_field_value(buf, 10, gr.INT32)
    assert val == -123456 and off == 14
    # FLOAT32
    struct.pack_into("<f", buf, 14, 3.14)
    val, off = gr._read_field_value(buf, 14, gr.FLOAT32)
    assert abs(val - 3.14) < 1e-6 and off == 18  # type: ignore[operator]
    # BOOL
    buf[18] = 1
    val, off = gr._read_field_value(buf, 18, gr.BOOL)
    assert val is True and off == 19
    # UINT64
    struct.pack_into("<Q", buf, 19, 2 ** 40)
    val, off = gr._read_field_value(buf, 19, gr.UINT64)
    assert val == 2 ** 40 and off == 27
    # INT64
    struct.pack_into("<q", buf, 27, -(2 ** 40))
    val, off = gr._read_field_value(buf, 27, gr.INT64)
    assert val == -(2 ** 40) and off == 35
    # FLOAT64
    struct.pack_into("<d", buf, 35, 2.71)
    val, off = gr._read_field_value(buf, 35, gr.FLOAT64)
    assert abs(val - 2.71) < 1e-10 and off == 43  # type: ignore[operator]


def test_field_value_array():
    """_read_field_value parses an ARRAY of sub-values."""
    buf = bytearray(64)
    struct.pack_into("<I", buf, 0, gr.UINT32)  # sub-type
    struct.pack_into("<Q", buf, 4, 3)  # count
    struct.pack_into("<I", buf, 12, 100)
    struct.pack_into("<I", buf, 16, 200)
    struct.pack_into("<I", buf, 20, 300)
    val, off = gr._read_field_value(buf, 0, gr.ARRAY)
    assert val == [100, 200, 300] and off == 24


def test_field_value_errors():
    """_read_field_value raises on unknown types and oversized values."""
    buf = bytearray(64)
    # Unknown type
    buf[0] = 99
    try:
        gr._read_field_value(buf, 0, 99)
        assert False, "unknown type did not raise"
    except ValueError:
        pass
    # ARRAY with oversized count
    struct.pack_into("<I", buf, 0, gr.UINT32)
    struct.pack_into("<Q", buf, 4, 1024 * 1024 * 1024 + 1)
    try:
        gr._read_field_value(buf, 0, gr.ARRAY)
        assert False, "oversized array did not raise"
    except ValueError:
        pass


def test_read_string_oversized():
    """_read_string raises when the declared length exceeds the limit."""
    buf = bytearray(64)
    struct.pack_into("<Q", buf, 0, 1024 * 1024 * 1024 + 1)
    try:
        gr._read_string(buf, 0)
        assert False, "oversized string did not raise"
    except ValueError as e:
        assert "exceeds limit" in str(e), f"unexpected message: {e}"


def test_parse_gguf_empty_file():
    """parse_gguf_header raises on an empty file."""
    p = tmp("empty.gguf")
    with open(p, "wb") as f:
        f.write(b"")
    try:
        gr.parse_gguf_header(p)
        assert False, "empty file did not raise"
    except ValueError as e:
        assert "empty" in str(e).lower(), f"unexpected message: {e}"


def test_parse_gguf_bad_magic():
    """_parse_gguf_buffer raises on a bad magic number."""
    buf = bytearray(64)
    struct.pack_into("<I", buf, 0, 0xDEAD)
    try:
        gr._parse_gguf_buffer(buf)
        assert False, "bad magic did not raise"
    except ValueError:
        pass


def test_parse_gguf_bad_version():
    """_parse_gguf_buffer raises on an unsupported version."""
    buf = bytearray(64)
    struct.pack_into("<I", buf, 0, gr.GGUF_MAGIC)
    struct.pack_into("<I", buf, 4, 1)
    try:
        gr._parse_gguf_buffer(buf)
        assert False, "bad version did not raise"
    except ValueError:
        pass


def test_parse_gguf_padding():
    """_parse_gguf_buffer applies alignment padding before data_offset."""
    # A minimal GGUF with one KV field and zero tensors, alignment 8.
    buf = bytearray(256)
    struct.pack_into("<I", buf, 0, gr.GGUF_MAGIC)
    struct.pack_into("<I", buf, 4, 2)  # version 2
    struct.pack_into("<Q", buf, 8, 0)  # tensor_count
    struct.pack_into("<Q", buf, 16, 1)  # kv_count
    # KV field: key="general.alignment", value=8 (UINT32)
    key = b"general.alignment"
    struct.pack_into("<Q", buf, 24, len(key))
    buf[32:32 + len(key)] = key
    struct.pack_into("<I", buf, 32 + len(key), gr.UINT32)
    struct.pack_into("<I", buf, 36 + len(key), 8)
    result = gr._parse_gguf_buffer(buf)
    assert result["alignment"] == 8
    # data_offset must be a multiple of alignment
    assert result["data_offset"] % 8 == 0


def test_locate_gguf_split_not_found():
    """locate_gguf_split returns None when the file is not there."""
    assert gr.locate_gguf_split("/nonexistent/path.gguf") is None
    assert gr.locate_gguf_split("") is None


def test_locate_gguf_split_single_file():
    """locate_gguf_split returns one entry for a non-split file."""
    p = tmp("single.gguf")
    with open(p, "wb") as f:
        f.write(b"")
    result = gr.locate_gguf_split(p)
    assert result == [(p, "single.gguf")]


def test_locate_gguf_split_multi_file():
    """locate_gguf_split collects siblings of a split model."""
    d = WORK.name
    for i in range(3):
        p = os.path.join(d, "model-0000%d-of-00003.gguf" % i)
        with open(p, "wb") as f:
            f.write(b"")
    result = gr.locate_gguf_split(os.path.join(d, "model-00001-of-00003.gguf"))
    assert len(result) == 3  # type: ignore[argument]
    names = [n for _p, n in result]  # type: ignore[operator]
    assert names == ["model-00000-of-00003.gguf",
                     "model-00001-of-00003.gguf",
                     "model-00002-of-00003.gguf"]


def test_every_rows_total_equals_vram_plus_ram_plus_disk():
    """For every row, Total GiB = VRAM GiB + RAM GiB + DISK GiB.

    A dash is a zero; the `<=` mark lives in the row's `max_cols`, not its
    cell, so the equality is checked on the cells as built. The equality
    holds within a cent: a parent's cells are its children's bytes summed
    once, so its Total can print a cent above or below the sum of its
    own column cells.
    """
    GiB = 1024 ** 3
    facts = base_facts()
    facts["categories"] = {
        "Attention": {"count": 1, "total_bytes": GiB,
                      "device_bytes": GiB, "host_bytes": 0, "disk_bytes": 0},
        "Dense FFN": {"count": 1, "total_bytes": GiB,
                      "device_bytes": 0, "host_bytes": GiB, "disk_bytes": 0},
        "Output": {"count": 1, "total_bytes": GiB,
                  "device_bytes": 0, "host_bytes": 0, "disk_bytes": GiB},
    }
    facts["tensors"] = {"total": 3 * GiB, "dev": GiB, "host": GiB,
                       "disk": GiB, "count": 3}
    facts["kv_rows"] = [kv_row(1000.0, place="device")]
    facts["rot_mib"] = 0.0
    facts["recur_mib"] = 500.0
    facts["recur_place"] = "host"
    facts["fit_compute_dev"] = 700.0
    facts["fit_compute_host"] = 200.0
    facts["moe"] = []
    facts["cc"] = None
    # A LoRA adapter: its Total is the file bytes, and its VRAM cell is the
    # buffer record's MiB — the equality holds only when the record lands.
    facts["lora_bytes"] = 304 * 1024 * 1024
    facts["lora_tensors"] = {}
    facts["lora_buf"] = [("CUDA0", 304.0)]
    facts["lora_count"] = 512
    all_rows, _roots = ll.build_rows(facts)
    for row in all_rows:
        total = _num(row.total)
        vram = _num(row.vram)
        ram = _num(row.ram)
        disk = _num(row.disk)
        if total is None:
            continue  # a dash Total: the row has no figure to check
        vram = 0.0 if vram is None else vram
        ram = 0.0 if ram is None else ram
        disk = 0.0 if disk is None else disk
        assert abs(total - (vram + ram + disk)) <= 0.02, \
               (row.name, total, vram, ram, disk, row)


def _lora_frame(name):
    """The model + LoRA fixture the four LoRA tests share: a 0.50 GiB model
    and a 304 MiB adapter, both named by the log's own records, so the caller
    passes no shards - the adapter is located from the log. Returns the log
    path; each test runs it through run_budget or rows_for as it needs.
    """
    model = make_gguf(tmp("lora_%s_model.gguf" % name),
                      [("blk.0.ffn_down.weight", (512, 1048576), I8, 0)])  # 0.50 GiB
    lora = make_gguf(tmp("lora_%s_adp.gguf" % name),
                     [("blk.0.attn_q.lora_a", (256, 1048576), I8, 0),
                      ("blk.0.attn_q.lora_b", (256, 1048576), I8, 0),
                      ("blk.0.attn_v.lora_a", (256, 1048576), I8, 0),
                      ("blk.0.attn_v.lora_b", (256, 1048576), I8, 0)])
    lora = _pad_gguf(lora, 304 * 1024 * 1024)  # 304.00 MiB, the adapter's size
    return make_log_lines(tmp("lora_%s.log" % name), [
        "srv    load_model: local path '%s'" % model,
        "llama_model_loader: loaded meta data with 5 key-value pairs and 1 tensors from %s" % model,
        'print_info: file size   = 0.50 GiB (8.00 BPW)',
        'print_info: file type   = I8',
        LOAD_PASS_MMAP,
        "llama_adapter_lora_init: loading lora adapter from '%s'" % lora,
        "llama_adapter_lora_init_impl: lora for 'blk.0.attn_q.lora_a' -> 'CUDA0'",
        "llama_adapter_lora_init_impl: lora for 'blk.0.attn_q.lora_b' -> 'CUDA0'",
        "llama_adapter_lora_init_impl: lora for 'blk.0.attn_v.lora_a' -> 'CUDA0'",
        "llama_adapter_lora_init_impl: lora for 'blk.0.attn_v.lora_b' -> 'CUDA0'",
        "llama_adapter_lora_init_impl:      CUDA0 LoRA buffer size =   304.00 MiB",
        "llama_adapter_lora_init_impl: loaded 4 tensors from lora file",
        MODEL_LOADED,
    ])


def test_lora_block_prints_its_own_total():
    """A log that loads a LoRA adapter prints a lora block with its own total.

    The LoRA is neither a model nor a projector: its tensors never join a
    model's categories, so it gets its own header block and its own total,
    keyed to the `loading lora adapter from` record.
    """
    log = _lora_frame("block")
    out = run_budget(log, [], ["--header", "on"])
    lines = out.splitlines()
    # the lora block names itself on its own line
    assert any(l.startswith("  lora (1 file):") for l in lines), out
    # and its total states the lora file's bytes, not the model's
    a_block = [l for l in lines if l.strip().startswith("total:")]
    assert any("0.30 GiB" in l and "4 tensors, 304.00 MiB" in l for l in a_block), out
    assert not any("0.80 GiB" in l for l in lines), \
        "the lora was added into the model's total:\n%s" % out


def test_lora_row_not_folded_into_tensors():
    """The LoRA adapter is its own root row, not part of TENSORS.

    Its tensors never join a model's categories, so the TENSORS row holds
    the model's bytes only, and the LoRA prints as a separate root row
    with its own total.
    """
    log = _lora_frame("fold")
    all_rows, _roots = rows_for(log, [])
    # the model's TENSORS row holds the model's bytes only
    tens = row_named(all_rows, "TENSORS")
    assert tens.count == "1"
    assert _num(tens.total) == 0.50
    # the LoRA is its own root row, with its own total
    lora = row_named(all_rows, "LoRA ADAPTER")
    assert _num(lora.total) == 0.30
    # and the TOTAL row sums both
    assert _num(row_named(all_rows, "TOTAL").total) == 0.80


def test_lora_placement_from_records():
    """The LoRA's VRAM figure comes from the log's buffer-size record.

    The `CUDA0 LoRA buffer size` record states the bytes on the device;
    the per-tensor `lora for` records confirm the device. A CPU variant
    would print `CPU LoRA buffer size` and land in the DISK column.
    """
    log = _lora_frame("place")
    all_rows, _roots = rows_for(log, [])
    lora = row_named(all_rows, "LoRA ADAPTER")
    # the LoRA's VRAM cell holds the buffer-size figure
    assert _num(lora.vram) == 0.30, lora
    # and its RAM and DISK cells are dashes
    assert lora.ram == "-" and lora.disk == "-", lora


def test_lora_no_max_mark_no_footnote():
    """The LoRA row carries no `<=` mark and raises no footnote item.

    Its figure is a record's figure, not a static maximum, so no `<=`
    mark appears on its cells and no footnote item explains it.
    """
    log = _lora_frame("mark")
    all_rows, _roots = rows_for(log, [])
    lora = row_named(all_rows, "LoRA ADAPTER")
    # no `<=` mark on the LoRA's cells: the mark lives in max_cols, not the cell
    assert not lora.max_cols, lora
    # and no footnote item names the LoRA: items are raised by the rows themselves
    items = [s for r in all_rows for label, body in r.notes
             for s in (label if label is not None else r.name.strip(), body)]
    assert not any("LoRA" in s for s in items), items


def test_no_lora_prints_no_lora_row():
    """A log without a LoRA adapter prints no LoRA row.

    The LoRA block and row appear only when the log's records name a
    LoRA file; a log that loads no adapter prints neither.
    """
    model = make_gguf(tmp("nolora_model.gguf"),
                      [("blk.0.ffn_down.weight", (512, 1048576), I8, 0)])  # 0.50 GiB
    log = make_log_lines(tmp("nolora.log"), [
        "srv    load_model: local path '%s'" % model,
        "llama_model_loader: loaded meta data with 5 key-value pairs and 1 tensors from %s" % model,
        'print_info: file size   = 0.50 GiB (8.00 BPW)',
        'print_info: file type   = I8',
        LOAD_PASS_MMAP,
        MODEL_LOADED,
    ])
    out = run_budget(log, [], ["--header", "on"])
    lines = out.splitlines()
    # no lora block and no LoRA row
    assert not any(l.startswith("  lora (") for l in lines), out
    rows = table_cells(out)
    assert "LoRA ADAPTER" not in rows, list(rows)


def _root_names(all_rows):
    """The root rows' printed names, in print order. A root row is a name the
    table CAPITALIZED, so an indented child is left out, and TOTAL is reached
    apart from the root rows, so it is left out too."""
    return [r.name for r in all_rows
            if not r.name.startswith("  ") and r.name != "TOTAL"]


def _sort_facts(kv_place, kv_mib=409.6):
    """A facts dict with two root rows whose figures order differently per
    column: TENSORS is the bigger Total (0.75 GiB) but splits its placement
    0.25 GiB VRAM / 0.25 GiB RAM, while the KV row (0.40 GiB) states one
    place only - so a VRAM or RAM sort flips the two rows. Its TENSORS
    children - Embeddings 0.50 GiB with no placement, Attention 0.25 GiB on
    VRAM - rank alike under the Total sort, and a VRAM sort reorders them:
    Embeddings states no VRAM, so its dash sinks below Attention's figure.
    """
    f = base_facts()
    f["categories"] = {
        "Embeddings": {"count": 1, "total_bytes": 536870912,   # 0.50 GiB
                       "device_bytes": 0, "host_bytes": 268435456,
                       "disk_bytes": 0},
        "Attention":  {"count": 1, "total_bytes": 268435456,   # 0.25 GiB
                       "device_bytes": 268435456, "host_bytes": 0,
                       "disk_bytes": 0},
    }
    f["tensors"] = {"total": 805306368, "dev": 268435456,    # 0.25 GiB VRAM
                    "host": 268435456, "disk": 0, "count": 2}  # 0.25 GiB RAM
    f["kv_rows"] = [kv_row(kv_mib, place=kv_place)]   # 409.6 MiB = 0.40 GiB
    return f


def test_sort_vram_orders_root_rows():
    """--sort vram orders the root rows by their VRAM cell, largest
    first, and ranks the children under them alike: Embeddings states no
    VRAM, so its dash sinks below Attention's 0.25 GiB."""
    all_rows, _roots = ll.build_rows(_sort_facts("device"), "vram")
    assert _root_names(all_rows) == ["KV CACHE", "TENSORS"]
    kids = [r.name for r in all_rows if r.name.startswith("  ")]
    # The children rank by VRAM too: the KV row's 0.40 GiB above Attention's
    # 0.25 GiB above Embeddings's dash - the built Total order (Embeddings
    # first) does not stand.
    assert kids == ["  1 Layers (100K: f16)", "  Attention", "  Embeddings"], kids


def test_sort_name_orders_rows_alphabetically():
    """`name` orders the rows alphabetically, not by figure: KV CACHE prints
    above TENSORS (K before T) where the Total order prints TENSORS first,
    and the children rank by name - Attention above Embeddings - with the
    parent itself staying first and TOTAL last."""
    all_rows, _roots = ll.build_rows(_sort_facts("device"), "name")
    assert _root_names(all_rows) == ["KV CACHE", "TENSORS"]
    kids = [r.name for r in all_rows if r.name.startswith("  ")]
    # `1` sorts before `A`, so the KV instance row leads the children alike
    assert kids == ["  1 Layers (100K: f16)", "  Attention", "  Embeddings"], kids
    assert all_rows[-1].name == "TOTAL"


def test_sort_ram_orders_root_rows():
    """--sort ram orders the root rows by their RAM cell, largest
    first: the host-placed KV row (0.40 GiB) above TENSORS's 0.25 GiB."""
    all_rows, _roots = ll.build_rows(_sort_facts("host"), "ram")
    assert _root_names(all_rows) == ["KV CACHE", "TENSORS"]


def test_sort_disk_sinks_dash_rows():
    """A dash cell sinks below every figure: the KV row states no placement,
    so a disk sort prints TENSORS's 0.25 GiB first and the KV row last -
    though the default VRAM order prints the KV row (1.00 GiB) first too:
    neither row states VRAM, so the exact-total tie-break decides.
    TOTAL stays the last row of the frame."""
    f = base_facts()
    f["categories"] = {"Embeddings": {"count": 1, "total_bytes": 536870912,
                                      "device_bytes": 0, "host_bytes": 0,
                                      "disk_bytes": 268435456}}
    f["tensors"] = {"total": 536870912, "dev": 0, "host": 0,
                    "disk": 268435456, "count": 1}
    f["kv_rows"] = [kv_row(1024.0)]        # 1.00 GiB, every placement cell a dash
    default, _ = ll.build_rows(f)
    assert _root_names(default) == ["KV CACHE", "TENSORS"]
    disk, _ = ll.build_rows(f, "disk")
    assert _root_names(disk) == ["TENSORS", "KV CACHE"]
    assert row_named(disk, "KV CACHE").disk == "-"
    assert disk[-1].name == "TOTAL"


def test_default_sort_is_the_vram_order():
    """Without the flag the frame prints in VRAM order: the root rows by
    their VRAM cell, largest first - and `--sort vram` is that same order."""
    f = _sort_facts("device")
    default, _ = ll.build_rows(f)
    explicit, _ = ll.build_rows(f, "vram")
    assert [r.name for r in default] == [r.name for r in explicit]
    assert [r.name for r in default] == ["KV CACHE", "  1 Layers (100K: f16)",
                                         "TENSORS", "  Attention", "  Embeddings",
                                         "TOTAL"]


def test_default_sort_ranks_children_too():
    """The default VRAM sort ranks the children under their parents, not just
    the roots: RUNTIME's children are built Nextn (0.06 GiB) before SSM
    (0.25 GiB), and the VRAM sort prints SSM above Nextn."""
    f = base_facts()
    f["categories"] = {}
    f["tensors"] = {"total": 0, "dev": 0, "host": 0, "disk": 0, "count": 0}
    f["nextn_mib"] = 61.44        # 0.06 GiB
    f["nextn_place"] = "device"
    f["ssm_bytes"] = 268435456    # 0.25 GiB
    default, _ = ll.build_rows(f)
    kids = [r.name.strip() for r in default if r.name.startswith("  ")]
    assert kids == ["SSM Scratch", "Nextn Buffer (h_nextn)"]


def test_sort_total_tie_break_keeps_the_exact_order():
    """Two root rows whose totals round to the same cell but differ exactly
    print in exact-total order under the total sort. Both Total cells print
    "0.50", but the KV row's exact figure (0.500390625 GiB) is above
    TENSORS's (0.50 GiB), so the tie-break - the exact total - puts the KV
    row first; without it the two alike cells would fall back to build order
    and could invert."""
    f = base_facts()
    f["categories"] = {"Embeddings": {"count": 1, "total_bytes": 536870912,
                                      "device_bytes": 0, "host_bytes": 0,
                                      "disk_bytes": 0}}
    f["tensors"] = {"total": 536870912, "dev": 0, "host": 0, "disk": 0,
                    "count": 1}          # 0.50 GiB exactly
    f["kv_rows"] = [kv_row(512.4)]   # 0.500390625 GiB, rounds to "0.50"
    all_rows, _roots = ll.build_rows(f, "total")
    assert row_named(all_rows, "KV CACHE").total == "0.50"
    assert row_named(all_rows, "TENSORS").total == "0.50"
    assert _root_names(all_rows) == ["KV CACHE", "TENSORS"]


def test_sort_footnote_follows_the_rows():
    """The footnote lists its items in the order the reader meets them, so a
    sorted frame lists them in the sorted order: once RUNTIME (0.49 GiB VRAM)
    sorts above TENSORS (0.10 GiB VRAM), RUNTIME's derived rows are listed
    before TENSORS's load_mode derivation."""
    f = base_facts()
    f["categories"] = {"Embeddings": {"count": 1, "total_bytes": 1073741824,
                                      "device_bytes": 107374182,
                                      "host_bytes": 966367642,
                                      "disk_bytes": 0, "by_derived": 1}}
    f["tensors"] = {"total": 1073741824, "dev": 107374182,
                    "host": 966367642, "disk": 0, "count": 1}
    f["ssm_bytes"] = 268435456
    f["cublas_bytes"] = 256000000
    f["cc"] = 9.0          # the cuBLAS row raises its item only with a stated cc

    def items(sort):
        out = ll.build_table(f, color=False, footer=True, sort=sort)
        return [ln[3:].split(":")[0] for ln in out.splitlines()
                if ln.startswith(" - ")]

    assert items("total") == ["<= in a cell", "load_mode derivation",
                              "SSM Scratch (llama.cpp code)",
                              "cuBLAS Workspaces (llama.cpp code)"]
    assert items("vram") == ["<= in a cell", "SSM Scratch (llama.cpp code)",
                             "cuBLAS Workspaces (llama.cpp code)",
                             "load_mode derivation"]


def test_invalid_sort_exits_nonzero():
    """A value outside the four columns exits non-zero naming the choices."""
    shard = make_gguf(tmp("badsort.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("badsort.log"), [LOAD_PASS_MMAP, MODEL_LOADED])
    _out, err, code = run_cli("--sort", "bogus", log, shard)
    assert code != 0
    assert "invalid choice" in err and "total" in err, err


def test_sort_flag_reorders_the_cli_frame():
    """--sort reaches the printed table: the KV row - device-placed by
    its per-layer `dev = ` record, 0.39 GiB VRAM under a 0.39 GiB Total -
    prints above TENSORS (0.25 GiB VRAM under a 0.50 GiB Total) once VRAM
    sorts, which is the default frame's order; `--sort total` restores the
    historical TENSORS-first order."""
    shard = make_gguf(tmp("sortcli.gguf"), [
        ("token_embd.weight", (8192, 32768), I8, 0),      # input layer: unplaced
        ("blk.0.ffn_down.weight", (8192, 32768), I8, 0),  # layer 0: CUDA0
    ])
    log = make_log_lines(tmp("sortcli.log"), [
        LOAD_PASS_MMAP,
        "load_tensors: layer 0 assigned to device CUDA0",
        # the cache's own records print before its size line, as they do in a
        # real log: the per-layer device record, then the buffer record
        'llama_kv_cache: layer 0: dev = CUDA0',
        'llama_kv_cache:      CUDA0 KV buffer size =  386.40 MiB',
        'llama_kv_cache: size = 400.00 MiB ( 100 cells,  1 layers,  1/1 seqs),'
        ' K (q8_0): 200.00 MiB, V (q8_0): 200.00 MiB',
        MODEL_LOADED,
    ])

    def root_order(args):
        out, _err, code = run_cli(*args)
        assert code == 0, out
        rows = table_cells(out)
        return [n for n in rows if rows[n]["is_root"] and n != "TOTAL"]

    # the default frame sorts by VRAM: KV CACHE's 0.39 GiB above TENSORS's
    # 0.25 GiB
    assert root_order([log, shard]) == ["KV CACHE", "TENSORS"]
    # `total` is the order the table has always printed: TENSORS's 0.50 GiB
    # Total above KV CACHE's 0.39 GiB
    assert root_order(["--sort", "total", log, shard]) == ["TENSORS", "KV CACHE"]
    assert root_order(["--sort", "vram", log, shard]) == ["KV CACHE", "TENSORS"]
    # `name` reaches the printed frame too: alphabetical, KV CACHE (K) above
    # TENSORS (T), the same order the VRAM default prints.
    assert root_order(["--sort", "name", log, shard]) == ["KV CACHE", "TENSORS"]


def test_default_frame_omits_header_footer_and_source():
    """The default render prints just the table: no header block, no footnote,
    no Source column. `--header on` restores the header and the Log:/parsed
    input-fingerprint lines check.py's render note reads."""
    shard = make_gguf(tmp("defaultframe.gguf"),
                      [("token_embd.weight", (4096, 256), I8, 0)])
    log = make_log_lines(tmp("defaultframe.log"), [
        "srv    load_model: local path '%s'" % shard,
        LOAD_PASS_MMAP,
        MODEL_LOADED,
    ])
    out = run_budget(log, [shard])
    lines = out.splitlines()
    # the default frame is the bare table: no header block, no footnote
    assert not any(l.startswith(("Model:", "Log:", "  model (")) for l in lines), out
    assert not any("How to read the table:" in l for l in lines), out
    # and no Source column in the table's own header line
    assert "Source" not in next(l for l in lines if l.startswith("Category")), out
    # the table itself is still printed
    assert any(l.startswith("TENSORS") for l in lines), out
    # --header on brings the header block and the fingerprint lines back
    out2 = run_budget(log, [shard], ["--header", "on"])
    assert any(l.startswith("Model:") for l in out2.splitlines()), out2
    assert any(l.startswith("Log:") for l in out2.splitlines()), out2


if __name__ == "__main__":
    names = [n for n in list(globals())
             if n.startswith("test_") and callable(globals()[n])]
    width = max(len(n) for n in names)
    failed = []
    skipped = 0
    total_time = 0.0
    for name in names:
        t0 = time.perf_counter()
        try:
            globals()[name]()
        except Skip as why:
            elapsed = time.perf_counter() - t0
            total_time += elapsed
            skipped += 1
            print("%-*s: %-4s %5.2fs  (%s)" % (width, name, "SKIP", elapsed, why))
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            total_time += elapsed
            failed.append(name)
            traceback.print_exc()
            print("%-*s: %-4s %5.2fs  (%s: %s)" % (width, name, "FAIL", elapsed, type(exc).__name__, exc))
        else:
            elapsed = time.perf_counter() - t0
            total_time += elapsed
            print("%-*s: %-4s %5.2fs" % (width, name, "OK", elapsed))
    if failed:
        print("FAIL (%d of %d tests): %s  %5.2fs" % (len(failed), len(names),
                                                      ", ".join(failed), total_time))
        raise SystemExit(1)
    print("OK  (%d tests%s)  %5.2fs" % (len(names),
                                       "" if not skipped else ", %d skipped" % skipped,
                                       total_time))
