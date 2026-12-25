#!/usr/bin/env python3
"""
llama_lens.py - one-time static memory budget analysis for a llama.cpp run.

Reads a llama.cpp verbose log and the model's GGUF shards, classifies tensors
by name pattern into sub-categories, and prints one budget table of root
categories (TENSORS, MoE CACHE, PROJECTOR, DRAFT / 2ND MODEL, LoRA ADAPTER,
KV CACHE, RECURRENT STATE, RUNTIME) with the TENSORS sub-categories (tensor
types) under the TENSORS row and the runtime items - Compute Buffer (one per
context: a speculative run reserves a buffer for its target and one for its
draft), Nextn Buffer, SSM Scratch, cuBLAS Workspaces - under the RUNTIME row.
Every printed number names where it came from (GGUF, log, llama.cpp code) in a
trailing Source column; a value with no source is a labelled dash, never a guess.

A KV CACHE instance row's bytes come from the records that state them: a
`<buf> KV buffer size` record's MiB beside the file-backed record's, which
splits LLAMA_KV_MMAP_DIR's mapped sparse file into DISK as the CPU_Mapped rule
counts file pages. A cache whose records state no bytes keeps its `size =`
figure and takes the placement of that cache's own labels. The `operator():
creating indexer KV cache` record names the cache that follows it as the K-only
indexer, so its row says so.

The MoE CACHE row is the run's two MoE allocations, each read from the record
that states it: the device cache (`impl: <buf> MoE cache size`, what
`--moe-cache-mib` gave or `--moe-cache-fit` picked) and the host tier
(`impl: <buf> MoE host cache size`, what `--moe-cache-host-mib` gave or the fit
picked) - llama.cpp's "LRU in pinned RAM between the cache and the model files".
Both are buffers of their own, so the row sits beside the TENSORS `Experts` row,
whose cells stay the tensors' own placement; the cache's size moves between runs
of one config, and printing it inside `Experts` read that as the experts' own
cost changing. Both records repeat per context, so the row takes the last figure
each device printed and places it by that record's device.

The DRAFT / 2ND MODEL row keeps a separate GGUF's file total. When two real
model loads exist, the chosen pass's own `<buf> model buffer size` records place
that row's VRAM, RAM and DISK cells; a single-pass run leaves them unattributed
rather than guessing which buffers belong to the second GGUF.

Usage:
    python3 llama_lens.py [--color on|off] [--header on|off] [--footer on|off]
                             [--source on|off]
                             [--sort total|vram|ram|disk|name] <log> [<shard> ...]

    <log> is required. Shards are optional: explicit args > located from the
    log's local paths (expanded to their split siblings) plus the GGUFs the
    loader appended (`appended extra GGUF shard`, a `--ple` file), which are the
    model's own files. A bad flag, a missing
    file, or an unlocatable model exits non-zero. The first option of every
    flag is its default: --color on, --header off, --footer off, --source off,
    --sort vram. --sort orders the table's rows - the roots and the children
    under them - by its column, largest first; a dash cell sinks below every
    figure. The default (vram) ranks both by the VRAM column; `--sort total`
    keeps the root order the table has always printed. `name` orders the rows
    alphabetically instead: two configs' frames then print in the same order,
    so a diff lights up only the changed cells.

    snapshot subcommand (saves frames across llama-swap config reloads):
        python3 llama_lens.py snapshot compare [MODEL_ID] [--log PATH] [--api URL]
        python3 llama_lens.py snapshot list [MODEL_ID] [--all] [--api URL]
        python3 llama_lens.py snapshot diff <MODEL_ID> <tsA> [<tsB>]
    compare renders the live log in-process (the diffable params: header,
    footer, source, color off, sort=name), diffs it against the latest saved
    frame, and saves frame.txt/meta.json/log-copy under snapshots/<MODEL_ID>/<ts>/.
    The log default is --log, else $MONITOR_DIR/logs/<MODEL_ID>.log, else this
    checkout's logs/; compare auto-detects the loaded model from llama-swap's
    /v1/models when MODEL_ID is omitted. The renderer is render_frame_text,
    called in-process - no subprocess, no --tool.
"""
import argparse
import json
import mmap
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from typing import Callable, NamedTuple, TypedDict

# ---------------------------------------------------------------------------
# GGUF constants (mirrors ggml/src/gguf.h)
# ---------------------------------------------------------------------------
GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_DEFAULT_ALIGNMENT = 32
QK_K = 256

# GGUFValueType (metadata value types)
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)

# GGMLQuantizationType -> (block_size, type_size)
QUANT_SIZES = {
    0:  (1, 4),    # F32
    1:  (1, 2),    # F16
    2:  (32, 2 + 16),      # Q4_0
    3:  (32, 2 + 2 + 16),  # Q4_1
    6:  (32, 2 + 4 + 16),  # Q5_0
    7:  (32, 2 + 2 + 4 + 16),  # Q5_1
    8:  (32, 2 + 32),    # Q8_0
    9:  (32, 2 + 2 + 32),  # Q8_1
    10: (256, 2 + 2 + QK_K // 16 + QK_K // 4),      # Q2_K
    11: (256, 2 + QK_K // 4 + QK_K // 8 + 12),      # Q3_K
    12: (256, 2 + 2 + QK_K // 2 + 12),              # Q4_K
    13: (256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),  # Q5_K
    14: (256, 2 + 2 + QK_K // 2 + QK_K // 4 + QK_K // 16),  # Q6_K
    15: (256, 4 + QK_K + QK_K // 8),                # Q8_K
    16: (256, 2 + QK_K // 4),                       # IQ2_XXS
    17: (256, 2 + QK_K // 4 + QK_K // 32),          # IQ2_XS
    18: (256, 2 + QK_K // 4 + QK_K // 8),           # IQ3_XXS
    19: (256, 2 + QK_K // 8 + QK_K // 16),          # IQ1_S
    20: (32, 2 + 16),                              # IQ4_NL
    21: (256, 2 + QK_K // 4 + QK_K // 8 + QK_K // 32 + 4),  # IQ3_S
    22: (256, 2 + QK_K // 4 + QK_K // 16),         # IQ2_S
    23: (256, 2 + 2 + QK_K // 2 + QK_K // 64),     # IQ4_XS
    24: (1, 1),   # I8
    25: (1, 2),   # I16
    26: (1, 4),   # I32
    27: (1, 8),   # I64
    28: (1, 8),   # F64
    29: (256, QK_K // 8 + QK_K // 16 + QK_K // 32),  # IQ1_M
    30: (1, 2),   # BF16
    34: (256, 2 + 4 * 13),  # TQ1_0
    35: (256, 2 + 64),     # TQ2_0
    39: (32, 1 + 16),      # MXFP4
    40: (64, 4 + 32),      # NVFP4
    41: (128, 2 + 16),     # Q1_0
    42: (64, 2 + 16),      # Q2_0
    43: (1, 1),            # F8_E4M3
}

# ---------------------------------------------------------------------------
# GGUF parsing helpers
# ---------------------------------------------------------------------------


def _read_u32(buf, off):
    return struct.unpack_from("<I", buf, off)[0]


def _read_u64(buf, off):
    return struct.unpack_from("<Q", buf, off)[0]


def _read_string(buf, off):
    """Read a GGUF string: uint64 length + UTF-8 bytes. Returns (value, new_offset)."""
    slen = _read_u64(buf, off)
    off += 8
    if slen > 1024 * 1024 * 1024:
        raise ValueError("string length exceeds limit")
    val = buf[off:off + slen].decode("utf-8", errors="replace")
    return val, off + slen


_FIXED_FIELD_READERS = {
    UINT8: (lambda b, o: b[o], 1),
    INT8: (lambda b, o: struct.unpack_from("<b", b, o)[0], 1),
    UINT16: (lambda b, o: struct.unpack_from("<H", b, o)[0], 2),
    INT16: (lambda b, o: struct.unpack_from("<h", b, o)[0], 2),
    UINT32: (lambda b, o: _read_u32(b, o), 4),
    INT32: (lambda b, o: struct.unpack_from("<i", b, o)[0], 4),
    FLOAT32: (lambda b, o: struct.unpack_from("<f", b, o)[0], 4),
    BOOL: (lambda b, o: b[o] != 0, 1),
    UINT64: (lambda b, o: _read_u64(b, o), 8),
    INT64: (lambda b, o: struct.unpack_from("<q", b, o)[0], 8),
    FLOAT64: (lambda b, o: struct.unpack_from("<d", b, o)[0], 8),
}


def _read_field_value(buf, off, raw_type):
    """Parse a metadata value of the given type. Returns (value, new_offset)."""
    if raw_type == STRING:
        return _read_string(buf, off)
    fixed = _FIXED_FIELD_READERS.get(raw_type)
    if fixed is not None:
        read, size = fixed
        return read(buf, off), off + size
    if raw_type == ARRAY:
        # array: uint32 sub-type, uint64 count, then count × sub-values
        sub_type = _read_u32(buf, off)
        off += 4
        count = _read_u64(buf, off)
        off += 8
        if count > 1024 * 1024 * 1024:
            raise ValueError("array length exceeds limit")
        vals = []
        for _ in range(count):
            v, off = _read_field_value(buf, off, sub_type)
            vals.append(v)
        return vals, off
    raise ValueError(f"unknown metadata type {raw_type}")


# ---------------------------------------------------------------------------
# GGUF header parsing
# ---------------------------------------------------------------------------
def parse_gguf_header(path: str) -> dict:
    """Parse the GGUF header from a file. Returns a dict:
    {
        "fields": {key: value, ...},   # all KV metadata
        "tensors": [
            {"name": str, "shape": [d0, d1, ...], "dtype": int,
              "n_bytes": int, "data_offset": int},
            ...
        ],
        "data_offset": int,             # start of tensor data
        "alignment": int,
    }
    """
    if os.path.getsize(path) == 0:
        raise ValueError("empty GGUF file")
    with open(path, "rb") as f:
        # Header only: map the file read-only instead of reading it. A shard is
        # tens of GB, and an mmap keeps that data out of RAM while supporting
        # the same struct.unpack_from calls and slices the helpers below use.
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            return _parse_gguf_buffer(buf)


def _parse_gguf_buffer(buf):
    """Parse a GGUF header from an open read-only buffer (see parse_gguf_header)."""
    off = 0
    # Magic
    magic = _read_u32(buf, off)
    if magic != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    off += 4
    # Version
    version = _read_u32(buf, off)
    off += 4
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    # Tensor count, KV count
    tensor_count = _read_u64(buf, off)
    off += 8
    kv_count = _read_u64(buf, off)
    off += 8

    # KV fields
    fields = {}
    for _ in range(kv_count):
        key, off = _read_string(buf, off)
        raw_type = _read_u32(buf, off)
        off += 4
        val, off = _read_field_value(buf, off, raw_type)
        fields[key] = val

    # Tensor info
    tensors = []
    for _ in range(tensor_count):
        name, off = _read_string(buf, off)
        n_dims = _read_u32(buf, off)
        off += 4
        dims = []
        for _ in range(n_dims):
            dims.append(_read_u64(buf, off))
            off += 8
        dtype = _read_u32(buf, off)
        off += 4
        offset_tensor = _read_u64(buf, off)
        off += 8
        # Compute n_bytes
        n_elems = 1
        for d in dims:
            n_elems *= d
        bs, ts = QUANT_SIZES.get(dtype, (1, 1))
        n_bytes = n_elems * ts // bs
        tensors.append({
            "name": name,
            "shape": dims,
            "dtype": dtype,
            "n_bytes": n_bytes,
            "data_offset": offset_tensor,
        })

    # Alignment padding
    alignment = fields.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
    padding = off % alignment
    if padding != 0:
        off += alignment - padding
    data_offset = off

    return {
        "fields": fields,
        "tensors": tensors,
        "data_offset": data_offset,
        "alignment": alignment,
    }


# ---------------------------------------------------------------------------
# Plain-file locator (positional shard args, log-spelled paths)
# ---------------------------------------------------------------------------
SPLIT_RE = re.compile(r"^(.*-)(\d+)-of-(\d+)(\.gguf)$")


def locate_gguf_split(path: str) -> list | None:
    """The GGUF files a named path points at, plus the siblings of a split
    model — the path being a positional shard arg or one the log itself spells.

    A residency panel on a 6-file model that walked one file would report a
    third of the model, so the `name-0000K-of-0000N.gguf` siblings are collected
    and sorted by their part number. A single-file model returns one entry.
    Returns a list of (path, name) tuples, or None when the file is not there.
    """
    if not path or not os.path.isfile(path):
        return None
    name = os.path.basename(path)
    m = SPLIT_RE.match(name)
    if not m:
        return [(path, name)]
    parts = _split_parts(m.group(1), m.group(3), os.path.dirname(path))
    return [(p, n) for _no, p, n in parts] or [(path, name)]


def _split_parts(stem, total, directory):
    # scan the directory instead of synthesising names: HF pads the part number
    # to 5 digits, but a hand-split model need not be, and a missing part must
    # not silently shorten the residency panel.
    try:
        names = os.listdir(directory)
    except OSError:
        names = []
    parts = []
    for n in names:
        mm = SPLIT_RE.match(n)
        if mm and mm.group(1) == stem and mm.group(3) == total:
            parts.append((int(mm.group(2)), os.path.join(directory, n), n))
    parts.sort()
    return parts


MIB = 1024 * 1024
GIB = 1024 ** 3
MAPPED_BUFT = "CPU_Mapped"  # llama.cpp's mmap'd buffer type name

# 8-color red→green palette for the table's GiB columns: index 0 is dark
# red (highest value), index 7 is green (lowest). `_color` interpolates
# linearly across the eight by a cell's share of its column's total.
PALETTE = [
    "\033[38;5;196m",  # dark red
    "\033[31m",         # red
    "\033[38;5;202m",  # red
    "\033[38;5;208m",  # orange
    "\033[38;5;214m",  # orange-yellow
    "\033[33m",         # yellow
    "\033[38;5;220m",  # yellow-green
    "\033[32m",         # green
]


def _div(value: float | None, divisor: float) -> float | None:
    """None-preserving division by a fixed divisor."""
    return value / divisor if value is not None else None


def _mib(m: float | None) -> float | None:
    """A record's MiB figure as GiB, None-preserving."""
    return _div(m, 1024.0)


def _gib(b: float | None) -> float | None:
    """A byte figure as GiB, None-preserving."""
    return _div(b, GIB)


def _gib_if(b: float | None) -> float | None:
    """A byte figure as GiB, with zero as a dash: an empty placement
    column prints `-`, not `0.00`."""
    return _div(b, GIB) if b else None


def _place_sum(pairs, place: str) -> float:
    """The MiB figures `pairs` ((device-or-label, size) pairs) place on
    `place`, summed; no pair on that place sums to 0."""
    return sum(s for _l, s in pairs if place_of(_l) == place)


def _fmt(value: float | None) -> str:
    """A table cell: None prints as a dash."""
    return "-" if value is None else "%.2f" % value


def _fmt_ctx(n: int) -> str:
    """A context length: 100096 prints as 100K, 32 as 32."""
    if n <= 0:
        return "?"
    if n >= 1000:
        return "%dK" % round(n / 1000)
    return str(n)


def _color(display: str, raw_value, column_total) -> str:
    """Wrap a formatted cell in a green→red gradient by percentage.

    The color encodes what fraction of the column's TOTAL the cell
    occupies: 100% is red, 0% is green, and the gradient interpolates
    linearly between.
    """
    if column_total <= 0:
        return display
    pct = raw_value / column_total
    pct = max(0.0, min(1.0, pct))
    idx = int(round((1.0 - pct) * 7))
    idx = max(0, min(idx, 7))
    return "%s%s\033[0m" % (PALETTE[idx], display)


def _place(value: float | None, place: str | None, col: str) -> float | None:
    """A placement column: the value if the place matches, else None.

    `place` is None when no record says where the row's bytes sit, which is
    every column's dash - not a 0 in one of them.
    """
    return value if place == col else None


def _is_jsonl(path: str) -> bool:
    """Whether the log's first line opens a JSON record."""
    with open(path, "rb") as f:
        return f.readline().lstrip()[:1] == b"{"


def _stat_key(path: str) -> tuple[int, int] | None:
    """The (st_dev, st_ino) identity of a file, or None if it cannot be stat'ed."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
# Every per-block tensor name is `blk.N.<family>`, and thirteen rules below
# name that shape. One fragment, spelled once: a rule that re-spells it is a
# rule that can drift from the others when the name shape changes.
_BLK = r"^blk\.\d+\."


def _blk(*families: str) -> "Callable[[str], object]":
    """Whether a tensor sits in block N under one of these name shapes.

    A family is a literal prefix (`hc_`) or a shape (`ffn_\\w+_exps`); the
    alternatives are one alternation, not one `re.match` each.
    """
    pat = re.compile(_BLK + "(?:" + "|".join(families) + ")")
    return lambda n: pat.match(n)


# The PLE rule needs both a name equality and a block family, so its block
# half is compiled beside the others rather than inside the rule's lambda.
PLE_BLOCK = _blk("ple_")


_CLASSIFY_RULES = (
    ("Embeddings", lambda n: n in ("token_embd.weight", "token_embd_norm.weight",
                                  "rope_freqs.weight")),
    ("Output", lambda n: n.startswith("output")),
    ("Vision", lambda n: n.startswith("v.")),
    ("Multimodal", lambda n: n.startswith("mm.")),
    ("HC", _blk("hc_")),
    ("Attention", _blk("attn_", "post_attention_norm", "post_ffw_norm")),
    ("SSM", _blk("ssm_")),
    ("PLE", lambda n: n == "per_layer_token_embd.weight" or PLE_BLOCK(n)),
    ("Indexer", _blk(r"indexer\.")),
    ("Router/Gate", _blk("ffn_gate_inp", r"ffn_\w+_shexp", "exp_probs_b")),
    # the `_exps` suffix is what names this row, not which projection the name
    # spells: llama.cpp also fuses two of the three expert projections into
    # one tensor (`ffn_gate_up_exps`), and a rule that lists only `down|gate|up`
    # leaves a fused model's largest weights in `Other`. The `_shexp` router
    # names are already taken by the rule above.
    ("Experts", _blk(r"ffn_\w+_exps")),
    # the norm layer's gate and down projections are the expert projections
    # gated by the norm's own top-k (a `norm_gate_rank` tensor): the same two
    # projections llama.cpp fuses into `ffn_gate_up_exps`, only named inside
    # the norm layer (`blk.N.ffn_norm_gate_up.weight`,
    # `blk.N.ffn_norm_gate_down.weight`)
    ("Experts", _blk(r"ffn_norm_gate_(up|down)\.weight")),
    ("Dense FFN", _blk(r"ffn_(down|gate|up)\.weight", r"ffn_norm\.")),
    ("ShortConv", _blk(r"shortconv\.")),
    ("Engram", _blk("engram_")),
    # a per-block family like the two above: this GGUF's own names are
    # `loop_q_ctrl_*`, `loop_k_ctrl_*`, `loop_v_ctrl_*`, `loop_msg_query` and
    # `loop_ffn_ctrl_*`, and they appear in every block - a name no rule knows
    # would otherwise bury 156 of this model's tensors in `Other`, which is the
    # row that says "this table predates this name", not "this model is odd".
    ("Loop", _blk("loop_")),
    ("MTP", _blk(r"nextn\.")),
)


def classify(name: str) -> str:
    """Map a GGUF tensor name to a category string."""
    for category, predicate in _CLASSIFY_RULES:
        if predicate(name):
            return category
    return "Other"


# Row titles spell their level: a root row's name is CAPITALIZED, a child's is
# Title Cased, and a mixed-case name is never respelled at either level -
# `MOE` would be a different word, and `CUBLAS` is not cuBLAS. The exemption
# list is the table's own mixed-case names; every other acronym (`SSM`, `PLE`,
# `MTP`, `KV`, `HC`, `FFN`) is already all caps, so upper-casing leaves it be.
MIXED_ACRONYMS = ("MoE", "ShortConv", "cuBLAS", "LoRA")


def as_root(name: str) -> str:
    """Re-spell a child's title as a root row's, for the fold that promotes one.

    Called only on the runtime children (`Compute Buffer`, `SSM Scratch`,
    `cuBLAS Workspaces`): `MIXED_ACRONYMS` keeps a child's own mixed-case
    spelling - cuBLAS - while the rest upper-cases, so no name a record
    states is respelled; a parenthetical is left alone either way, because it
    quotes a record's own identifier (`q8_0`, `CUDA0`) rather than naming a
    category.
    """
    head, sep, quoted = name.strip().partition("(")
    title = " ".join(w.upper() if w not in MIXED_ACRONYMS else w
                     for w in head.split())
    if quoted and head.endswith(" "):
        # the space before a parenthetical belongs to the title: `RS Buffer
        # (CUDA0)` re-spells as `RS BUFFER (CUDA0)`, never `RS BUFFER(CUDA0)`
        title += " "
    return title + sep + quoted


def place_of(label: str) -> str:
    """Which placement column a llama.cpp backend or buffer-type label
    belongs in.

    `CPU_Mapped` is the mmap'd buffer type (load_mode = mmap): those bytes are
    the file's pages, counted as DISK here and measured live by the
    residency panel. CUDA_Host / CPU are allocated host memory; anything else
    naming a backend (CUDA0, MPS0, ...) is a device.
    """
    if label is None:
        return None
    lab = label.strip()
    if lab == MAPPED_BUFT:
        return "disk"
    if lab in ("CPU", "CUDA_Host", "HOST", "Host", "SYS"):
        return "host"
    return "device"


def place_of_labels(labels: list) -> str | None:
    """One placement column for a set of labels, or None / 'mixed'.

    A row gets a placement cell only when every label the log gives for it
    agrees on one column; two backends means the row cannot print one number.
    """
    kinds = {place_of(l) for l in labels if l}
    if not kinds:
        return None
    if len(kinds) > 1:
        return "mixed"
    return kinds.pop()


def file_kind(name: str) -> str:
    """What a shard's BASENAME can tell: a projector, or a file that is not.

    Only `mmproj` is a basename fact: llama.cpp names the vision projector
    that way, and its tensors never join a model's categories. A `-mtp.gguf`
    suffix decides nothing about which MODEL a file is - such a file can
    carry a whole model, block_count + nextn layers, `general.type = model`
    - so no suffix check stands in for the log's own records, which decide
    model vs a second model in log order.
    """
    base = os.path.basename(name)
    if base.startswith("mmproj"):
        return "projector"
    return "model"


# ---------------------------------------------------------------------------
# Log scan: records, load passes, then one pass' values
# ---------------------------------------------------------------------------
# Every pattern is anchored at the start of the record's msg. A verbose log's
# debug records echo the server's own HTTP traffic, and that traffic can quote
# the very lines being searched for; an unanchored search over such records
# invents load passes, tensor counts and file paths (a log does).
#
# Shape: a needle that must not swallow trailing text carries `$`; one that
# reads a prefix of a longer line does not. Which is which is a decision, not
# an accident - a needle that gains a `$` is a needle that stops reading a
# record, so `test_needle_shapes_are_the_stated_set` pins the set.
#
# A source prefix is spelled four or five times over, so each is named once:
# a format change is then a one-line edit, and the same literal is what
# `_dispatch` filters on (see `_literal_prefix`). No fragment carries trailing
# whitespace, so every pattern below reads exactly as it did before.
SRC_KV = r"^llama_kv_cache:"
SRC_LOAD_TENSORS = r"^load_tensors:"
SRC_LOAD_MODEL = r"^srv    load_model:"
SRC_LORA_IMPL = r"^llama_adapter_lora_init_impl:"
SRC_MODEL_LOADER = r"^llama_model_loader:"
SRC_PRINT_INFO = r"^print_info:"
SRC_MTMD_LOADER = r"^mtmd_model_loader:"
SRC_RECURRENT = r"^llama_memory_recurrent:"
SRC_HPARAMS = r"^load_hparams:"
SRC_IMPL = r"^impl:"
# Every figure a needle reads is `[\d.]+` - MiB, GiB, BPW and the percentages
# alike. It is permissive on purpose: a figure a needle refuses is a record
# the row prints a dash for.
NUM = r"[\d.]+"
MI_B = "(" + NUM + ") MiB"
RE_PASS = re.compile(
    SRC_LOAD_TENSORS + r" loading model tensors, this can take a while\.\.\."
    r" \(load_mode = (\w+)\)")
RE_LOADED = re.compile(r"^srv  server_run_i: model loaded$")
RE_HFREF = re.compile(SRC_LOAD_MODEL + r" loading model '([^']+)'")
RE_LOCAL = re.compile(SRC_LOAD_MODEL + r" local path '([^']+)'")
RE_MMFILE = re.compile(SRC_LOAD_MODEL + r" loaded multimodal model, '([^']+)'")
RE_META = re.compile(
    SRC_MODEL_LOADER + r" loaded meta data with (\d+) key-value pairs and (\d+) tensors from (\S+)")
RE_MULTI_META = re.compile(SRC_MODEL_LOADER + r" additional (\d+) GGUFs? metadata loaded")
# A `--ple` file, or any file this flag appends, is the loader's OWN file: it
# joins the merged tensor list the `loaded meta data` line counts (the log's
# `using 1043 registered tensors instead of 1042 declared tensors` says the
# same), so its tensors are the model's and its bytes belong to the model's
# block. A split model's shards are silent - the head shard's `local path`
# stands for them - so this record is the only name a file the loader appended
# ever gets, and reading nothing from it leaves the model's largest tensor off
# the table.
RE_EXTRA_SHARD = re.compile(SRC_MODEL_LOADER + r" appended extra GGUF shard (\S+)")
RE_FILESIZE = re.compile(SRC_PRINT_INFO + r" file size\s+= (" + NUM + r") GiB \((" + NUM + r") BPW\)")
RE_FILETYPE = re.compile(SRC_PRINT_INFO + r" file type\s+= (.+)")
RE_SYSINFO = re.compile(r"^cmn\s+common_param: system_info:.*CUDA\s*:\s*ARCHS\s*=\s*(\d+)")
RE_OVERRIDE = re.compile(
    r"^tensor (\S+) \(" + MI_B + r" (\w+)\) buffer type overridden to (\S+)$")
RE_FALLBACK = re.compile(
    r"^done_getting_tensors: tensor '(\S+)' \((\w+)\) \(and (\d+) others\) "
    r"cannot be used with preferred buffer type (\S+), using (\S+) instead$")
RE_LAZY = re.compile(r"^add: tensor (\S+) \(size = " + MI_B + r"\) lazy read enabled")
RE_BUFFER = re.compile(SRC_LOAD_TENSORS + r"\s+(\S+) model buffer size =\s+" + MI_B + "$")
RE_LAYERNET = re.compile(
    SRC_LOAD_TENSORS + r" layer\s+(-?\d+) assigned to device (\S+)(?:, is_swa = \d+)?$")
RE_BLK = re.compile(r"^blk\.(\d+)\.")
# Which nameless (non-block) tensors llama.cpp loads with the OUTPUT layer: its
# tensor table (src/llama-arch.cpp) says `output.weight` and `output_norm.weight`
# plus the six `output_hc_*` head tensors are LLM_TENSOR_LAYER_OUTPUT, so the
# record naming the pass's largest layer id - `dev_output =
# get_layer_buft_list(n_layer_all)` - names their device. The same table puts
# `token_embd.weight` and `per_layer_token_embd.weight` in the INPUT layer, and
# llama.cpp pins that layer to the CPU device (`dev_input = { cpu_dev, ... }`,
# src/llama-model.cpp) with no printed record, so no layer record can place an
# input tensor: the load_mode derivation below is the only figure a `none`/`dio`
# pass gives it, and that figure is host-side. Under `mmap` there is no
# derivation, so an input tensor the log never names prints dashes.
RE_OUTLAYER = re.compile(r"^output(?:_norm|_hc_(?:fn|base|scale|norm|down|up))?\.weight$")
# The same table's INPUT-layer names, every one a GGUF can carry. The dot
# alternative keeps `token_embd_norm` / `token_embd_proj` out (both
# LLM_TENSOR_LAYER_REPEATING - llama.cpp's own comment puts the norms on the
# first layer, not the input layer), and the end anchor lets the suffix-less
# names (`masked_embd_centroids`) match too.
RE_INPUT = re.compile(r"^(?:token_embd|position_embd|token_types|value_embd"
                      r"|per_layer_token_embd|mask_embd|masked_embd_(?:centroids|ordering))"
                      r"(?:\.|$)")
RE_MTMD_NT = re.compile(SRC_MTMD_LOADER + r" n_tensors:\s+(\d+)")
RE_KV = re.compile(
    SRC_KV + r" size =\s+" + MI_B + r" \(\s*(\d+) cells,\s+(\d+) layers,\s+([\d/]+) seqs\), "
    r"K \((\w+)\):\s+" + MI_B + r", V \((\w+)\):\s+" + MI_B)
# The indexer cache's own record (src/llama-memory-hybrid-idx.cpp): the cache
# it names is the NEXT `size =` record, so this needle reads the row's NAME and
# nothing else - the cache's cells, quants and bytes are that record's own
# figures.
RE_KVINDEXER = re.compile(r"^operator\(\): creating indexer KV cache, size =\s+\d+ cells\s*$")
# The plain-buffer needle must not swallow the file-backed record below: that
# record has its own needle, and a plain match would count the file's bytes as
# a device buffer beside the row that already carries them.
RE_KVBUFFER = re.compile(SRC_KV + r"\s+(?!mmap\s)(\S+) KV buffer size =\s+" + MI_B)
RE_KVDEV = re.compile(SRC_KV + r" layer\s+\d+: dev = (\S+)")
# LLAMA_KV_MMAP_DIR (src/llama-kv-cache.cpp): the K/V of the QSA layers sit in
# a sparse, unlinked file in <dir>, mapped to host memory and used as a CPU
# buffer. The record states the file's own size - every tensor padded to a
# 4 KiB page - the layer count it holds, and the directory verbatim. The
# per-layer `dev = ` record above still names the device for those layers: it
# prints before the in-file decision, so it does not place them.
RE_KVMMAP = re.compile(
    SRC_KV + r"\s+mmap KV buffer size =\s+" + MI_B +
    r" \((\d+) layers, file-backed in (.+)\)\s*$")
RE_RECURRED = re.compile(SRC_RECURRENT + r" size =\s+" + MI_B)
RE_RSBUF = re.compile(SRC_RECURRENT + r"\s+(\S+) RS buffer size =\s+" + MI_B)
RE_ROTATION = re.compile(r"^init_rotation:\s+(\S+) rotation buffer size =\s+" + MI_B)
RE_COMPUTE = re.compile(r"^sched_reserve:\s+(\S+) compute buffer size =\s+" + MI_B)
# The nextn/MTP hidden-state rows: llama.cpp allocates them in their own ggml
# context (`ctx_h_nextn_dev`, inside `h_nextn_dev_alloc`, src/llama-context.cpp)
# on the model's output device (`h_nextn_dev_dev = model.dev_output()`) for the
# TARGET context, and the draft reads them, so they sit in no fit block column
# and no other row counts them.
RE_NEXTN = re.compile(r"^h_nextn_dev_alloc:\s+(\S+) h_nextn buffer size =\s+" + MI_B)
RE_MOE = re.compile(  # one per device that builds a cache, and one per context
    SRC_IMPL + r"\s+(\S+) MoE cache size =\s+" + MI_B + r" for " + MI_B +
    r" of host experts, (\d+)% of the misses on the CPU")
RE_MOE_GROUP = re.compile(
    SRC_IMPL + r"\s*(\d+) layers, (\w+):\s+(\d+) slots \((" + NUM + r")%, (" + NUM +
    r") tokens worth\)")
# The MoE host tier (--moe-cache-host-mib): llama.cpp's "an LRU in pinned RAM
# between the cache and the model files, for host experts that the RAM cannot
# hold" (common/common.cpp, src/llama-moe-cache.cpp) - so its bytes sit BESIDE
# the experts' own, as an allocation of its own, the way the device cache does.
# The `impl:` record is the one that reads it: a hand-given value states this
# line, and `--moe-cache-fit` prints the line it picked, whereas the fit block's
# own `--moe-cache-host-mib : 0` says only that pinned host experts need no
# tier. The tail states how much of it is pageable, which the row does not read.
RE_MOE_HOST = re.compile(SRC_IMPL + r"\s+(\S+) MoE host cache size =\s+" + MI_B)
RE_OFFLOAD = re.compile(SRC_LOAD_TENSORS + r" offloaded (\d+)/(\d+) layers to GPU")
RE_MTMD_TOTAL = re.compile(
    SRC_LOAD_MODEL + r" \[mtmd\] estimated worst-case memory usage of mmproj is " + MI_B)
RE_MTMD_ADD = re.compile(SRC_LOAD_MODEL + r" \[mtmd\] adding " + MI_B +
                         r" to fit_params_target for device (\S+)")
RE_MTMD_COMPUTE = re.compile(r"^mtmd_context:\s+(\S+) compute buffer size =\s+" + MI_B)
RE_HPARAMS_SIZE = re.compile(SRC_HPARAMS + r" model size:\s+" + MI_B)
RE_HPARAMS_META = re.compile(SRC_HPARAMS + r" metadata size:\s+" + MI_B)
RE_MTMD_TENSORS = re.compile(SRC_LOAD_TENSORS + r" loaded (\d+) tensors from (\S+)")
RE_DRAFT_CTX = re.compile(r"^common_speculative_init_result: creating MTP draft context against the target model")
RE_DRAFT_IMPL = re.compile(r"^spec common_specu: adding speculative implementation '([^']+)'")
RE_LORA_LOAD = re.compile(r"^llama_adapter_lora_init: loading lora adapter from '([^']+)'")
RE_LORA_TENSOR = re.compile(
    SRC_LORA_IMPL + r" lora for '([^']+)'\s*->\s*'([^']+)'\s*$")
RE_LORA_BUF = re.compile(
    SRC_LORA_IMPL + r"\s+(\S+) LoRA buffer size =\s+" + MI_B + r"\s*$")
RE_LORA_COUNT = re.compile(SRC_LORA_IMPL + r" loaded (\d+) tensors from lora file\s*$")
RE_MMPROJ_NAME = re.compile(SRC_MTMD_LOADER + r" model name:\s+(.+)$")
RE_MODEL_NAME = re.compile(SRC_MODEL_LOADER + r" model name:\s+(.+)$")
# The plain-text fit breakdown block: one line per device, the compute
# value the Compute Buffer row reads. The JSONL shape is a single record;
# the plain-text shape is a multi-line block. Two spellings of the block
# exist: the older `fit memory breakdown:` header with `:` separators, and
# the newer `common_memory_breakdown_print: | memory breakdown` header
# with `|` separators and a trailing `|`. And two shapes of line: a
# device line states `total = free + (self = model + context + compute)
# + unaccounted`, while the Host line states only `self = model +
# context + compute` - a host has no device total and no free figure.
# That is exactly how the JSONL twin spells them: a `kind: "device"` row
# carries `total`/`free`/`self`/`model`/`context`/`compute`/`unaccounted`,
# a `kind: "host"` row only `self`/`model`/`context`/`compute`. Two shapes,
# so two needles: a single regex whose groups would mean a different column
# on each line is how the Host row's `compute` used to land in the
# `unaccounted` slot, print nothing, and leave the RAM cell a dash.
# The columns' own widths belong to llama.cpp and drift with its build: a
# newer one right-aligns the parenthesised `self` figure, so a device line
# reads `( 8558 =  1264 +     267 +    7026)` - a space inside the paren
# where the older build's digits touched it. So the needles allow
# whitespace on either side of that figure: a needle insisting they touch
# the `(` matched no row of such a block, and because the block reader
# stops at the first line it does not recognise, the whole `Compute Buffer`
# row went missing instead of printing a dash - which is why the reader
# also counts a row of an opened block that neither needle reads.
RE_FIT_LINE = re.compile(  # the device line's parenthesised shape
    r"^\s*-\s+(\S+)\s*(?:\(([^)]+)\))?\s*[|:]\s*"
    r"(-?\d+)\s*=\s*(-?\d+)\s*\+\s*"
    r"\(\s*(-?\d+)\s*=\s*(-?\d+)\s*\+\s*(-?\d+)\s*\+\s*(-?\d+)\s*\)\s*\+\s*"
    r"(-?\d+)\s*\|?\s*$")
RE_FIT_PLAIN = re.compile(  # the host line's bare shape
    r"^\s*-\s+(\S+)\s*(?:\(([^)]+)\))?\s*[|:]\s*"
    r"(-?\d+)\s*=\s*(-?\d+)\s*\+\s*(-?\d+)\s*\+\s*(-?\d+)\s*\|?\s*$")
RE_FIT_ROWISH = re.compile(  # a row of an opened block, parsed or not
    r"^\s*-\s+\S+.*\d\s*=\s*-?\d")


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from a line.

    A plain-text log is color-coded: the timestamp and the
    level letter each carry an \\x1b[34m / \\x1b[32m prefix and an \\x1b[0m
    reset. The reset after the level letter is glued to the message, so the
    \\S+ \\S+ prefix strip alone leaves a leading \\x1b[0m on every msg and
    defeats every anchored RE_* pattern. Stripping the escapes first restores
    the bare <timestamp> <level> <message> shape the patterns expect; a
    color-free line is unchanged by this.
    """
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def _fit_row(line_text):
    """Parse one fit-block line; returns the row dict, or None."""
    m = RE_FIT_LINE.match(line_text)
    if m:
        # llama.cpp spells the host row's name `Host` - the JSONL twin's
        # `"name": "Host"` - and every other row of the block names a
        # device backend, so the name says which kind of row this is while
        # the shape says which columns it carries.
        name = m.group(1)
        return {"kind": "host" if name == "Host" else "device",
                "name": name,
                "description": m.group(2),
                "total": int(m.group(3)),
                "free": int(m.group(4)),
                "self": int(m.group(5)),
                "model": int(m.group(6)),
                "context": int(m.group(7)),
                "compute": float(int(m.group(8))),
                "unaccounted": int(m.group(9))}
    m = RE_FIT_PLAIN.match(line_text)
    if not m:
        return None
    # the bare shape is the host line's: its four numbers are self, model,
    # context, compute, and it states no total or free figure at all, so
    # the row carries no such key - the same keys the JSONL twin gives a
    # `kind: "host"` row. The name still decides the kind, so a device row
    # printed without its parens would join the device column, not the host's.
    return {"kind": "host" if m.group(1) == "Host" else "device",
            "name": m.group(1),
            "self": int(m.group(3)),
            "model": int(m.group(4)),
            "context": int(m.group(5)),
            "compute": float(int(m.group(6)))}


def _read_fit_block(f, pos):
    """Read a multi-line fit breakdown block; returns (rows, unread, pos)."""
    rows = []
    unread = 0
    while True:
        line = f.readline()
        if not line:
            break
        pos += len(line)
        line_text = line.decode("utf-8", "replace").rstrip("\n")
        # strip the ANSI color codes, then the prefix
        line_text = _strip_ansi(line_text)
        line_text = re.sub(r"^\S+ \S+ ", "", line_text)
        # the newer block carries a common_memory_breakdown_print: |
        # prefix on each device line; strip it so RE_FIT_LINE sees
        # the bare `- CUDA0 ...` shape.
        line_text = re.sub(r"^common_memory_breakdown_print: \|", "", line_text)
        row = _fit_row(line_text)
        if row is not None:
            rows.append(row)
            continue
        if RE_FIT_ROWISH.match(line_text):
            # A row of this block that neither needle reads -
            # llama.cpp changed a column's shape. Reading on
            # and counting it keeps the rows that do parse,
            # so the Compute Buffer row prints the figures
            # it has and names the row it does not; ending
            # the block here would take the category off the
            # page with no dash for a reader to point at.
            unread += 1
            continue
        # the line that ended the block is not a fit
        # row: seek back so the outer loop reads it.
        f.seek(pos - len(line))
        pos -= len(line)
        break
    return rows, unread, pos


def _plain_message(raw, last_ts):
    """Return ``(message, timestamp)`` for one plain-text log record.

    A plain-text line joins the parse only after ANSI codes are stripped and
    its ``<timestamp> <level> <msg>`` shape is recognized.  A decreasing
    timestamp is an echoed record, not a new run; invalid or echoed lines leave
    the previous timestamp unchanged.  The message prefix is removed only
    after that shape check so quoted log lines cannot open a new pass.
    """
    text = _strip_ansi(raw.decode("utf-8", "replace"))
    ts_match = re.match(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) [A-Z] ", text)
    if not ts_match:
        return None, last_ts
    ts = tuple(int(g) for g in ts_match.groups())
    if last_ts is not None and ts < last_ts:
        return None, last_ts
    msg = re.sub(r"^\S+ \S+ ", "", text.rstrip("\n"))
    return msg, ts


def iter_records(path: str):
    """Yield (record, byte offset just past its line) for every line.

    The log is JSONL or plain text, detected from the first line. A JSONL
    line is a JSON dict; a plain-text line is the `msg` content directly.
    The fit breakdown is a multi-line block in plain text, a single JSON
    record in JSONL. A line over a MiB is not read: it is the prompt text
    the model echoed, and decoding it is pure cost - the scan boundary is
    located from raw bytes before any line is read, so such a quote cannot
    drag the parse to the file's tail.

    A plain-text line joins the parse only as a record: after the ANSI codes
    are stripped it must read `<timestamp> <level> <msg>`, and its timestamp
    must not go backwards. That is what keeps an echoed copy of a log line -
    a prompt dump prints its text as continuation lines, which carry no
    prefix of their own, and a pasted log excerpt carries the whole prefix of
    a line it is quoting - from opening a load pass the run never made.
    """
    is_json = _is_jsonl(path)
    last_ts = None
    with open(path, "rb") as f:
        pos = 0
        while True:
            raw = f.readline()
            if not raw:
                break
            pos += len(raw)
            if len(raw) > MIB:
                continue
            if is_json:
                try:
                    d = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(d, dict):
                    continue
                yield d, pos
            else:
                msg, last_ts = _plain_message(raw, last_ts)
                if msg is None:
                    continue
                if (msg.strip() == "fit memory breakdown:"
                        or re.match(r"^common_memory_breakdown_print: \| memory breakdown", msg)):
                    rows, unread, pos = _read_fit_block(f, pos)
                    yield {"type": "fit_memory_breakdown", "msg": None,
                           "data": {"unit": "MiB", "rows": rows,
                                    "unparsed_rows": unread}}, pos
                    continue
                yield {"type": None, "msg": msg}, pos


# The load-phase markers, spelled as the log's own format spells them.
# A JSONL record carries the `"msg":"..."` prefix - both spellings are
# searched, llama.cpp writes it compact and a hand-written log spaces it -
# and a plain-text line is the message itself, whose end-of-line newline is
# what a quoted echo does not carry. A bare spelling is never searched: an
# unanchored hunt for the words is unsafe, because a log holds them inside
# prompt text the model itself echoed, and one such quote at the file's tail
# would widen the parsed region and drag the boundary to EOF. A quote that
# does carry the field shape only ever widens the region, and the anchored
# RE_* patterns still decide what counts.
LOADED_MARKS = (b'"msg":"srv  server_run_i: model loaded',
                b'"msg": "srv  server_run_i: model loaded')
LOADED_MARKS_PLAIN = (b'srv  server_run_i: model loaded\n',)


def _last_at(mm: "mmap.mmap", marks: tuple) -> int:
    """The byte offset of the last record of that shape, or -1."""
    hit = -1
    for mark in marks:
        hit = max(hit, mm.rfind(mark))
    return hit


def _first_at(mm: "mmap.mmap", marks: tuple) -> int:
    """The byte offset of the first record of that shape, or -1."""
    hit = -1
    for mark in marks:
        pos = mm.find(mark)
        if pos >= 0 and (hit < 0 or pos < hit):
            hit = pos
    return hit


def scan_boundary(path: str) -> int | None:
    """The byte offset to stop parsing at, or None to parse the whole file.

    The scan breaks at the load phase. Every fact the table reads belongs
    to a load pass - the fit breakdown the Compute Buffer row reads is the
    one the load phase prints, and a record llama.cpp prints after the
    load (the shutdown breakdown, the request chatter) is no longer read:
    a slight deviation in one log is not worth the hundredfold read that
    reading on would cost.

    A plain-text log's first `model loaded` is the real load phase: the
    server loads before it serves, so every prompt echo of that line comes
    after it, and a `find` over a read-only mapping stops at the first hit
    instead of scanning the whole file for a later echo copy. A plain-text log
    is one run - llama.cpp opens its `--log-file` with `fopen(path, "w")`
    (common/log.cpp, `set_file`) - so the first load phase is the only one:
    a log assembled by appending runs (`llama-server >> run.log`) is outside
    this tool, and its frame reports the first run; the header's `parsed X%`
    line is the tell, at ~1% for a log cut that early - a fraction of the file's
    BYTES, since `boundary` is a byte offset and counting the records past it
    would decode the very chatter this stop exists to skip.
    A JSONL log's echoes are escaped inside one record, so the last
    `model loaded` (`rfind`) is the last genuine load, including a
    second run appended to the log.
    """
    if not os.path.getsize(path):
        return None                      # an empty log: nothing to stop at
    is_json = _is_jsonl(path)
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            loaded = _last_at(mm, LOADED_MARKS) if is_json else _first_at(mm, LOADED_MARKS_PLAIN)
        finally:
            mm.close()
    if loaded < 0:
        return None                      # no completed pass: read all
    with open(path, "rb") as f:
        # the anchor lands inside a record's line, so read on to that line's
        # end: the record worth parsing lies fully before that offset.
        f.seek(loaded)
        return loaded + len(f.readline())


def file_records(whole: dict, path: str) -> dict:
    """The bucket of log figures that describe one GGUF.

    Keyed by the path the log spells - the spelling half of every located
    (path, spelling) pair, which is how `_log_says` finds a file's figures.
    A record with no `loaded meta data` line before it (a plain-text log,
    say) has no file to name, so it lands under the None key and only ever
    prints as "the log states" beside no file.
    """
    return whole["by_file"].setdefault(path, {})


def _new_bucket():
    return {
        "load_mode": None, "loaded": False,
        "override": [], "fallback": [], "lazy": {},
        "buffers": {}, "buffer_counts": {}, "layers": {},
        "kv_seq": [], "recurrent": [], "rs_buffer": [],
        "rotation": [], "compute": [], "nextn": [], "ctx": 0, "moe": [],
        "moe_groups": [], "moe_host": [],
        "offload": None, "mtmd_hparams": None, "mtmd_compute": None,
        "mtmd_tensors": None, "mtmd_add": None, "mtmd_nt": None,
        "lora_path": None, "lora_tensors": [], "lora_buf": [], "lora_count": None,
    }


def _pick_chosen(passes: list) -> int:
    """The last complete pass, else the last that exists (0 = pre-load)."""
    chosen = 0
    complete = False
    for idx in range(1, len(passes)):
        if passes[idx]["loaded"]:
            complete = True
            chosen = idx
    if not complete and len(passes) > 1:
        chosen = len(passes) - 1
    return chosen


# Whole-log and file records, one handler per needle. A handler returns True
# when it consumed the message; `_h_hfref` returns False when the reference
# carries no repo shape, and the dispatch hands the record to the next needle.
# File records key their figures under the file the preceding `loaded meta
# data` line named (`whole["cur_file"]`).


def _h_hfref(m, w):
    if "/" in m.group(1) and ":" in m.group(1):
        w["hf_ref"] = m.group(1)
        return True
    return False


def _h_local(m, w):
    w["local_paths"].append(m.group(1))
    return True


def _h_mmfile(m, w):
    w["mmproj_paths"].append(m.group(1))
    return True


def _h_multi_meta(m, w):
    w["extra_ggufs"] = int(m.group(1))
    return True


def _h_extra_shard(m, w):
    # a file the loader appended: the model's own, joined to its group
    w["extra_shards"].append(m.group(1))
    return True


def _h_meta(m, w):
    # this line opens a file's records: what follows describes this file
    w["meta_paths"].append(m.group(3))
    w["cur_file"] = m.group(3)
    w["by_file"].setdefault(m.group(3), {})["n_tensors"] = int(m.group(2))
    return True


def _h_filesize(m, w):
    # the BPW part of the record is matched, not stored: the log's
    # `file type` line already states the quantisation and its bpw.
    file_records(w, w["cur_file"])["file_size_gib"] = float(m.group(1))
    return True


def _h_filetype(m, w):
    file_records(w, w["cur_file"])["file_type"] = m.group(1).strip()
    return True


def _h_model_name(m, w):
    file_records(w, w["cur_file"])["model_name"] = m.group(1).strip()
    return True


def _h_sysinfo(m, w):
    w["cc"] = int(m.group(1)) / 100.0
    return True


def _h_override(m, b, w): b["override"].append((m.group(1), float(m.group(2)), m.group(4)))
def _h_fallback(m, b, w): b["fallback"].append((m.group(1), m.group(2), int(m.group(3)) + 1, m.group(4), m.group(5)))
def _h_lazy(m, b, w): b["lazy"][m.group(1)] = float(m.group(2))


def _h_layernet(m, b, w):
    # One record per repeating layer, and one more for the output layer:
    # llama.cpp prints both from the same lambda (`get_layer_buft_list`,
    # src/llama-model.cpp), and the output layer's assignment is
    # `dev_output = get_layer_buft_list(n_layer_all)`. So the largest id in a
    # pass names the output layer and every smaller id names repeating layer N.
    # These are DEBUG records: level is not a reason to drop them, and
    # anchoring the pattern at the message start is what keeps an echoed,
    # indented copy from parsing as a fact.
    b["layers"][int(m.group(1))] = m.group(2)


def _h_buffer(m, b, w):
    # one line per ggml buffer the loader created: the log's own
    # per-buffer-type total for this pass, summed over its buffers.
    b["buffers"][m.group(1)] = b["buffers"].get(m.group(1), 0.0) + float(m.group(2))
    b["buffer_counts"][m.group(1)] = b["buffer_counts"].get(m.group(1), 0) + 1


def _h_mtmd_nt(m, b, w): b["mtmd_nt"] = int(m.group(1))


def _h_kv(m, b, w):
    # the cache's records go into one ordered sequence tagged with the context
    # they belong to: a draft context prints its own cache records after the
    # draft-context line, so the sequence pairs each cache's buffer and mmap
    # records with its own `size =` record, and one context's figures never
    # stand for another's.
    b["kv_seq"].append(("size", b["ctx"], {
        "size": float(m.group(1)), "cells": int(m.group(2)),
        "layers": int(m.group(3)), "seqs": m.group(4),
        "k_quant": m.group(5), "k_mib": float(m.group(6)),
        "v_quant": m.group(7), "v_mib": float(m.group(8))}))


def _h_kvbuffer(m, b, w): b["kv_seq"].append(("buf", b["ctx"], m.group(1), float(m.group(2))))


def _h_kvidx(m, b, w):
    # the flag the NEXT cache of this context carries: the indexer's records
    # print after it, so the flag names the instance the size record flushes.
    b["kv_seq"].append(("idx", b["ctx"]))


def _h_kvdev(m, b, w):
    # tagged by context: one cache's labels are that cache's, never the pass' -
    # a file-backed cache and a device cache print side by side, so a pass-wide
    # label count cannot place either row.
    b["kv_seq"].append(("dev", b["ctx"], m.group(1)))


def _h_kvmmapp(m, b, w):
    b["kv_seq"].append(("mmap", b["ctx"], float(m.group(1)), int(m.group(2)), m.group(3)))


def _h_recurrent(m, b, w):
    # one record per context: a run with an MTP draft context prints its
    # target's state and then the draft's `size = 0.00`, so the pass keeps
    # the records tagged by context instead of one last-wins float - a
    # zeroing that the draft does would delete a state the target holds.
    b["recurrent"].append((b["ctx"], float(m.group(1))))


def _h_rsbuf(m, b, w): b["rs_buffer"].append((m.group(1), float(m.group(2))))
def _h_rotation(m, b, w): b["rotation"].append((m.group(1), float(m.group(2))))


def _h_compute(m, b, w):
    # tagged with the context this reserve belongs to: `sched_reserve`
    # prints one pair per context, so a draft-context run holds two live
    # compute buffers and the row must not read only one of them.
    b["compute"].append((b["ctx"], m.group(1), float(m.group(2))))


def _h_nextn(m, b, w): b["nextn"].append((m.group(1), float(m.group(2))))


def _h_moe(m, b, w):
    # kept per device: the line repeats once per context that builds a cache,
    # and a tensor-split run states one figure per device (see `_per_device`)
    b["moe"].append((m.group(1), float(m.group(2))))


def _h_moe_group(m, b, w): b["moe_groups"].append({"layers": int(m.group(1)), "quant": m.group(2),
                                                   "slots": int(m.group(3)), "pct": float(m.group(4)),
                                                   "tokens": float(m.group(5))})


def _h_moe_host(m, b, w):
    # per device, and per context like the cache's own line (see `_per_device`)
    b["moe_host"].append((m.group(1), float(m.group(2))))


def _h_offload(m, b, w): b["offload"] = (int(m.group(1)), int(m.group(2)))
def _h_mtmd_total(m, b, w): w["mtmd_total"] = float(m.group(1))


def _h_mtmd_add(m, b, w):
    w["mtmd_add"] = (float(m.group(1)), m.group(2))
    b["mtmd_add"] = (float(m.group(1)), m.group(2))


def _h_mtmd_compute(m, b, w): b["mtmd_compute"] = (m.group(1), float(m.group(2)))
def _h_hparams_size(m, b, w): b["mtmd_hparams"] = {"model_mib": float(m.group(1))}


def _h_hparams_meta(m, b, w):
    if b["mtmd_hparams"] is not None:
        b["mtmd_hparams"]["meta_mib"] = float(m.group(1))


def _h_mtmd_tensors(m, b, w):
    b["mtmd_tensors"] = (int(m.group(1)), m.group(2))
    if file_kind(m.group(2)) == "projector":
        w["mmproj_paths"].append(m.group(2))


def _h_mmproj_name(m, b, w): w["mtmd_name"] = m.group(1).strip()


def _h_draft_ctx(m, b, w):
    w["draft_ctx"] = True
    # the pass's records after this line belong to the draft context:
    # llama.cpp creates it mid-load (the `creating MTP draft context` record,
    # common/speculative.cpp), and everything it reserves from there on is its
    # own - recurrent state, KV, compute buffer.
    b["ctx"] = 1


def _h_draft_impl(m, b, w): w["draft_named"] = m.group(1)
def _h_lora_load(m, b, w): b["lora_path"] = m.group(1)
def _h_lora_tensor(m, b, w): b["lora_tensors"].append((m.group(1), m.group(2)))
def _h_lora_buf(m, b, w): b["lora_buf"].append((m.group(1), float(m.group(2))))
def _h_lora_count(m, b, w): b["lora_count"] = int(m.group(1))


class _ScanState:
    """The scan's mutable state: the log-level facts, the pass list, and the
    index records are landing in. Index 0 is the pre-load pass; each boundary
    `RE_PASS` record appends one."""

    def __init__(self, whole: dict):
        self.whole = whole
        self.passes: list = []
        self.cur = 0


def _pass_bucket(passes, idx):
    while len(passes) <= idx:
        passes.append(_new_bucket())
    return passes[idx]


def _h_pass_open(m, st):
    st.cur += 1
    _pass_bucket(st.passes, st.cur)["load_mode"] = m.group(1)
    st.whole["load_modes"].append(m.group(1))


def _h_loaded(m, st):
    st.whole["model_loaded"] = True
    _pass_bucket(st.passes, st.cur)["loaded"] = True


# One registry for every log record: (needle, scope, handler). Declaration
# order IS dispatch order - the first needle that matches consumes the record.
# Scope says which figures the record writes: "boundary" opens a load pass or
# marks the load complete; "whole" and "file" write the log-level dict (a
# file's records key under the file the `loaded meta data` line named);
# "pass" write the current pass' bucket. A handler that returns False - the
# -hf reference without a repo shape - declines the record, and the walk goes
# on to the next needle. A record's needle, scope and handler are declared
# here once, beside each other, instead of in a constant, an if-chain and a
# dispatch tuple three sections apart. The handler slot is a bare Callable:
# the scope tag decides the call convention (boundary: (m, st), whole/file:
# (m, whole), pass: (m, bucket, whole)), so there is no single signature to
# infer across the three.
_RECORDS: tuple[tuple["re.Pattern", str, Callable], ...] = (
    (RE_PASS, "boundary", _h_pass_open),
    (RE_LOADED, "boundary", _h_loaded),
    (RE_HFREF, "whole", _h_hfref),
    (RE_LOCAL, "whole", _h_local),
    (RE_MMFILE, "whole", _h_mmfile),
    (RE_MULTI_META, "whole", _h_multi_meta),
    (RE_EXTRA_SHARD, "whole", _h_extra_shard),
    (RE_META, "file", _h_meta),
    (RE_FILESIZE, "file", _h_filesize),
    (RE_FILETYPE, "file", _h_filetype),
    (RE_MODEL_NAME, "file", _h_model_name),
    (RE_SYSINFO, "whole", _h_sysinfo),
    (RE_OVERRIDE, "pass", _h_override),
    (RE_FALLBACK, "pass", _h_fallback),
    (RE_LAZY, "pass", _h_lazy),
    (RE_LAYERNET, "pass", _h_layernet),
    (RE_BUFFER, "pass", _h_buffer),
    (RE_MTMD_NT, "pass", _h_mtmd_nt),
    (RE_KV, "pass", _h_kv),
    (RE_KVINDEXER, "pass", _h_kvidx),
    (RE_KVBUFFER, "pass", _h_kvbuffer),
    (RE_KVMMAP, "pass", _h_kvmmapp),
    (RE_KVDEV, "pass", _h_kvdev),
    (RE_RECURRED, "pass", _h_recurrent),
    (RE_RSBUF, "pass", _h_rsbuf),
    (RE_ROTATION, "pass", _h_rotation),
    (RE_COMPUTE, "pass", _h_compute),
    (RE_NEXTN, "pass", _h_nextn),
    (RE_MOE, "pass", _h_moe),
    (RE_MOE_GROUP, "pass", _h_moe_group),
    (RE_MOE_HOST, "pass", _h_moe_host),
    (RE_OFFLOAD, "pass", _h_offload),
    (RE_MTMD_TOTAL, "pass", _h_mtmd_total),
    (RE_MTMD_ADD, "pass", _h_mtmd_add),
    (RE_MTMD_COMPUTE, "pass", _h_mtmd_compute),
    (RE_HPARAMS_SIZE, "pass", _h_hparams_size),
    (RE_HPARAMS_META, "pass", _h_hparams_meta),
    (RE_MTMD_TENSORS, "pass", _h_mtmd_tensors),
    (RE_MMPROJ_NAME, "pass", _h_mmproj_name),
    (RE_DRAFT_CTX, "pass", _h_draft_ctx),
    (RE_DRAFT_IMPL, "pass", _h_draft_impl),
    (RE_LORA_LOAD, "pass", _h_lora_load),
    (RE_LORA_TENSOR, "pass", _h_lora_tensor),
    (RE_LORA_BUF, "pass", _h_lora_buf),
    (RE_LORA_COUNT, "pass", _h_lora_count),
)


# A needle is anchored at `^` and opens with literal text, so a msg that does
# not start with that literal cannot match it: filtering the walk on the
# literal is exactly equivalent to trying every needle, and it is what keeps a
# log's chatter cheap. The literal is derived from the pattern, never written
# beside it, so no key can drift from its needle.
_METACHARS = "\\^$.|*+?()[]{}"


def _literal_prefix(needle: "re.Pattern") -> str:
    """The needle's leading literal text, up to its first metacharacter."""
    src = needle.pattern
    if src.startswith("^"):
        src = src[1:]
    out = []
    for ch in src:
        if ch in _METACHARS:
            break
        out.append(ch)
    return "".join(out)


_NEEDLES: tuple[tuple["re.Pattern", str, str, Callable], ...] = tuple(
    (needle, _literal_prefix(needle), scope, handler)
    for needle, scope, handler in _RECORDS)


def _dispatch(msg: str, st: _ScanState):
    """Walk the record registry; the first needle whose handler takes the
    record consumes it. A handler that returns False - the -hf reference
    without a repo shape - declines the record and the walk goes on. Every
    non-boundary record lands in the current pass' bucket whether or not a
    needle read it - the pass exists from its first record on."""
    for needle, prefix, scope, handler in _NEEDLES:
        if prefix and not msg.startswith(prefix):
            continue
        m = needle.match(msg)
        if m is None:
            continue
        if scope == "boundary":
            handler(m, st)
            return
        bucket = _pass_bucket(st.passes, st.cur)
        if scope == "pass":
            handler(m, bucket, st.whole)
            return
        if handler(m, st.whole):
            return
    _pass_bucket(st.passes, st.cur)


def _keep_fit(d, whole):
    data = d.get("data")
    # a block whose rows the needles could not read still happened:
    # keeping the record is what lets the Compute Buffer row print a
    # dash naming unread rows instead of printing nothing at all.
    if isinstance(data, dict) and (data.get("rows")
                                    or data.get("unparsed_rows")):
        whole["fit"] = data


def _scan_records(path: str):
    """Parse the log's records; split them into load passes.

    Returns (whole, passes, boundary, kept, n_rec): `whole` holds the
    log-level facts and the per-file model figures, `passes` is the list of
    per-pass buckets (index 0 is the pre-load pass), `boundary` is the byte
    offset the scan stopped at (None = the whole file), and `kept`/`n_rec`
    count the records it kept and the one it stopped on - the scan's own seam,
    not a printed figure: the header's `parsed X%` line is the byte fraction of
    `boundary`, because a count from this loop is ~100% by construction.
    """
    whole: dict = {
        "hf_ref": None, "local_paths": [], "mmproj_paths": [],
        "meta_paths": [], "extra_ggufs": None, "extra_shards": [], "cc": None,
        # Model-level config belongs to the file its records describe: each
        # `loaded meta data ... from <path>` line opens a file's records, and
        # the `print_info` lines that follow state THAT file's size, type and
        # tensor count. A log that loads two model GGUFs keeps them apart this
        # way; a global last-match-wins figure would read as one model's.
        "by_file": {}, "cur_file": None,
        "fit": None,
        "mtmd_total": None, "mtmd_add": None, "mtmd_name": None,
        "draft_named": None, "draft_ctx": False,
        "model_loaded": False, "load_modes": [],
    }
    st = _ScanState(whole)

    boundary = scan_boundary(path)
    kept = 0
    n_rec = 0
    for d, end in iter_records(path):
        n_rec += 1
        if boundary is not None and end > boundary:
            # past the last completed pass's load phase: request chatter, and
            # nothing here reads it - the fit breakdown this row reads is
            # the one the load phase prints, and a shutdown breakdown is
            # not read at all.
            break
        kept += 1
        msg = d.get("msg")
        if isinstance(msg, str):
            msg = msg.rstrip("\n")
        else:
            msg = None

        if d.get("type") == "fit_memory_breakdown":
            _keep_fit(d, whole)
            continue
        if msg is None:
            continue

        _dispatch(msg, st)

    return whole, st.passes, boundary, kept, n_rec


def _is_real_load(p: dict) -> bool:
    """Whether a pass actually allocated model buffers.

    The fit probes force `load_mode = none` and `no_alloc`, so their
    model-buffer lines print 0.00 MiB regardless of the user's
    `--load-mode`; a real load allocates, so a non-zero buffer states
    it in any mode, including `none`. With no model-buffer lines
    stated at all, fall back to the mode: `dio`/`mmap` loads allocate.
    """
    if not p["compute"]:
        return False
    if p["buffers"]:
        return any(v > 0 for v in p["buffers"].values())
    return p["load_mode"] not in (None, "none")


def _merge_loads(passes: list, target_idx: int, draft_idx: int, chosen: int) -> None:
    """Fold the target's records into the chosen (draft's) pass, tagged by
    context: the draft's own records are re-tagged ctx 1, the target's keep
    ctx 0, so a context's zero never revokes another's figure."""
    passes[draft_idx]["compute"] = [(1, d, s) for _, d, s in passes[draft_idx]["compute"]]
    passes[draft_idx]["recurrent"] = [(1, s) for _, s in passes[draft_idx]["recurrent"]]
    # the draft's cache records carry the same tagging, so its `size =` record
    # and its buffer and mmap records stay the draft context's own.
    passes[draft_idx]["kv_seq"] = [(e[0], 1) + e[2:] for e in passes[draft_idx]["kv_seq"]]
    passes[draft_idx]["nextn"] = [(1,) + e for e in passes[draft_idx]["nextn"]]
    chosen_bucket = passes[chosen]
    for key in ("compute", "recurrent", "rotation", "rs_buffer"):
        chosen_bucket[key].extend(passes[target_idx][key])
    chosen_bucket["kv_seq"].extend(passes[target_idx]["kv_seq"])
    # h_nextn is sized per context, so both contexts' buffers are resident and
    # the row sums them; the tag says which context each one is.
    chosen_bucket["nextn"].extend([(0,) + e for e in passes[target_idx]["nextn"]])


def scan_log(path: str) -> dict:
    """Scan the log once, split it into load passes, return one dict.

    Passes: records before the first RE_PASS line are pass 0 (metadata, the
    projector's pre-fit estimate); each RE_PASS line opens a pass. A pass is
    COMPLETE when it holds the `model loaded` line - the fit trial never gets
    there. The chosen pass is the last complete one, else the last one.

    Where the scan stops: every fact above belongs to a load pass, and a live
    log's every following second is request chatter - on a log,
    all but the first few thousand records. `scan_boundary` locates the
    load phase's `model loaded` line in raw bytes (the first one for a
    plain-text log, whose later copies are prompt echoes and which is one run
    because llama.cpp truncates its `--log-file`; the last one for a JSONL
    log, whose echoes are escaped) and parsing stops at that
    line, full stop: nothing after it is read, whether a newer pass-open
    or a shutdown breakdown follows; a log whose load never finished
    states no `model loaded` line at all, and then the whole file is read.
    The fit breakdown the Compute Buffer row reads is the last one the
    load phase prints; a breakdown llama.cpp
    prints after the load (the shutdown one) is no longer read, and a slight
    deviation in one log is not worth the hundredfold read that reading on
    would cost.

    Which pass a family is read from:
      - the placement pass - the pass that loaded the MODEL's GGUF: tensor
        placements (overrides, fallbacks, lazy reads), the per-layer device
        assignments, the MoE cache line, the buffer totals and the offload
        verdict. When the chosen pass is a second model's load, that pass's
        records name ITS tensors, so reading them for the model's misplaces
        every byte it states.
      - the chosen pass: KV / recurrent / rotation / compute rows and the
        projector's realized hparams - folded across both loads and tagged by
        context when a second load merged.
      - the whole log: which files the log names, its -hf reference, system_info
        (the compute capability), the fit breakdown, the projector's pre-fit
        estimate. Model-level figures - tensor count, file size, file type,
        model name - are keyed per file in `by_file`, so a log that loads two
        model GGUFs never reports one file's tensors as the other's.
    """
    whole, passes, boundary, kept, n_rec = _scan_records(path)
    total = max(len(passes) - 1, 0)
    chosen = _pick_chosen(passes)
    complete = chosen > 0 and passes[chosen]["loaded"]
    # chosen pass: last complete one, else the last that exists
    # A dspark draft opens its own load pass: the target's records sit in the
    # second-to-last real load, the draft's in the last. The chosen pass is
    # the draft's, so the target's compute buffer, KV, recurrent and
    # rotation records are never read. A real load allocates model
    # buffers (see `_is_real_load`): the fit probes print 0.00 MiB
    # buffers and force `load_mode = none` regardless of the user's
    # `--load-mode`, while a real `none` load allocates too. When
    # two real loads exist and the chosen pass is the second one,
    # merge the target's records into it, tagged by context: the
    # target's records keep ctx 0 (they were parsed before any
    # draft context line), the draft's are re-tagged ctx 1.
    real_loads = [idx for idx in range(1, len(passes))
                  if _is_real_load(passes[idx])]
    # Two real loads is the pair a load carries - the model's and a draft's, or
    # the model's and a second model's - and a pass holds no more contexts than
    # that, so the merge folds exactly one pass into the other. Fewer or more
    # real loads state no such pair, and the placement stays the chosen pass's.
    placement = chosen
    if len(real_loads) == 2 and chosen == real_loads[1]:
        _merge_loads(passes, real_loads[0], real_loads[1], chosen)
        # The chosen pass is the second model's load: its layer records, its
        # overrides and its buffer totals name ITS tensors. The model's bytes
        # are placed by the pass that loaded them.
        placement = real_loads[0]

    return {
        "load_passes": passes, "chosen_pass": chosen, "pass_total": total,
        "placement_pass": placement,
        "pass_complete": complete,
        "log_facts": whole,
        # What the input WAS when this scan ran, so a frame can be told apart
        # from a re-run of the same file: a live log grows and is truncated
        # between runs, and a diff of two frames is only meaningful once its
        # input is known to be the same bytes.
        "log": {"path": path, "bytes": os.path.getsize(path),
                "mtime": os.path.getmtime(path),
                "boundary": boundary, "records": kept, "total": n_rec},
    }


# ---------------------------------------------------------------------------
# Locating the GGUF files the log refers to
# ---------------------------------------------------------------------------


def log_spelling(path: str, L: dict) -> str | None:
    """The path the log states for a file named on the command line.

    Matched by (st_dev, st_ino), the identity used everywhere in both tools: a
    shard passed as an absolute path here and the path the log spells are one
    file, so the figures the log prints about it belong to this file and are
    not this script's invention. None when the log never names it, which keeps
    every log-sourced cell a dash instead of a guess.
    """
    key = _stat_key(path)
    if key is None:
        return None
    whole = L["log_facts"]
    for raw in whole["local_paths"] + whole["meta_paths"] + whole["mmproj_paths"]:
        if not os.path.isfile(raw):
            continue
        try:
            ls = os.stat(raw)
        except OSError:
            continue
        if (ls.st_dev, ls.st_ino) == key:
            return raw
    return None


def local_sibling(log_path: str, known_local: list) -> str | None:
    """The local file a log path names, found beside a known local file.

    A log written in a container spells its GGUFs under a mount root the
    shell cannot open; the file it names sits beside the model's shards, so
    the basename is tried in each known local file's directory, and None when
    no such file is there, which leaves the log's own path the uncounted line.
    """
    base = os.path.basename(log_path)
    for p in known_local:
        cand = os.path.join(os.path.dirname(p), base)
        if os.path.isfile(cand):
            return cand
    return None


class Resolved(NamedTuple):
    """The located GGUFs, one bucket per kind: what `resolve_ggufs` returns.

    The buckets are (path this shell can open, the path the log spells) pairs,
    in log order: the model first, then the projector, then a second model's
    files, then the LoRA adapter's files.
    `files_src` names where the paths came from: `args` for an explicit list
    that located nothing the log names, `args + log paths` for an explicit
    list plus the log's own projector, `log paths` for the log's records,
    and `the log names no GGUF` when a record names none. `missing` names
    the paths that could not be opened: a CLI error for an explicit list,
    an uncounted line for the log's own paths.
    """
    model: list
    projector: list
    draft: list
    lora: list
    files_src: str
    missing: list


def _append_side_ggufs(named, whole, lora_path, resolve=None):
    """The projector and LoRA entries every source appends after the model's
    own files. `resolve` re-spells a log mmproj path beside the command
    line's files, for an args run whose shell cannot open the log's mount."""
    for p in whole["mmproj_paths"]:
        named.append((resolve(p) if resolve else p, p, "projector"))
    if lora_path:
        named.append((lora_path, lora_path, "lora"))


def _extra_shards(whole: dict) -> list:
    """The GGUFs the loader appended (`--ple`, or any appended file), as
    model-group entries: the loader merged their tensors into the model's own
    list, so they are the model's files and not a second model."""
    return [(p, p, "model") for p in whole.get("extra_shards", [])]


def _named_entries(L: dict, explicit: list | None) -> tuple:
    """The named GGUFs, in log order, as (path, spelling, kind) pairs, plus the src."""
    whole = L["log_facts"]
    lora_path = (L["load_passes"][L["chosen_pass"]].get("lora_path")
                 if L["load_passes"] else None)
    if explicit:
        named: list = ([(p, log_spelling(p, L), None) for p in explicit]
                       + _extra_shards(whole))
        # The run's projector is part of its load: a `loaded multimodal model`
        # record states it outright, so it joins the frame even when the
        # command line named only the model's shards.
        _append_side_ggufs(named, whole, lora_path,
                       resolve=lambda p: local_sibling(p, explicit) or p)
        return named, "args"
    named = ([(p, p, None) for p in whole["local_paths"] + whole["meta_paths"]]
             + _extra_shards(whole))
    _append_side_ggufs(named, whole, lora_path)
    return named, "log paths"


def _add_file(bucket, path, spelling, seen):
    """Append one file to `bucket` unless its (st_dev, st_ino) was seen:
    the snapshot directory reaches one blob through a symlink, and one blob
    counted twice inflates the budget."""
    key = _stat_key(path)
    if key is None or key in seen:
        return
    seen.add(key)
    bucket.append((path, spelling))


def _add_projector(files, kind, seen, spelling, projector):
    # a log mmproj path that this entry added (not one the command
    # line already placed) is what makes an args run mixed-sourced.
    proj_from_log = kind == "projector" and _stat_key(files[0][0]) not in seen
    for p, _n in files:
        _add_file(projector, p, spelling, seen)
    return proj_from_log


def _add_lora(files, spelling, seen, lora):
    # The LoRA adapter is neither a model nor a projector: its tensors
    # never join a model's categories, so it never takes a model group.
    for p, _n in files:
        _add_file(lora, p, spelling, seen)


def _add_model_group(files, spelling, groups):
    """Append a model's shards to the first group, creating it if needed."""
    pairs = [(p, spelling) for p, _n in files]
    if groups:
        groups[0][1].extend(pairs)
    else:
        head = _stat_key(files[0][0])
        if head is not None:
            groups.append((head, pairs))


def _add_named_group(files, spelling, groups):
    """Add a non-model group unless its head is already present."""
    head = _stat_key(files[0][0])
    if head is None or head in {g[0] for g in groups}:
        return
    groups.append((head, [(p, spelling) for p, _n in files]))


def _bucket_entry(raw, spelling, kind, groups, seen, missing, projector, lora):
    """Add one named entry to its bucket; returns the projector-from-log flag."""
    if not os.path.isfile(raw):
        missing.append(raw)
        return None
    files = locate_gguf_split(raw)
    if not files:
        missing.append(raw)
        return None
    if kind == "model":
        # The loader appended this file into the model it already had: its
        # tensors sit in the merged tensor list the `loaded meta data` line
        # counts, so it joins the model's group and its block. Opening it as
        # another group would read the model's own PLE tensor as a second
        # model with its own total.
        _add_model_group(files, spelling, groups)
        return None
    # Only `mmproj` in a basename is a fact about which GGUF a file is, and
    # a multimodal record states the same thing: either way its tensors
    # never join a model's categories, so it never takes a model group.
    if kind == "projector" or file_kind(files[0][1]) == "projector":
        return _add_projector(files, kind, seen, spelling, projector)
    if kind == "lora":
        _add_lora(files, spelling, seen, lora)
        return None
    _add_named_group(files, spelling, groups)
    return None


def _resolve_buckets(named):
    """Bucket the named GGUFs into model/projector/draft/lora (+ missing, proj_from_log)."""
    model, projector, draft, lora, missing = [], [], [], [], []
    seen: set = set()
    groups: list = []  # (head inode, [(path, raw)]) - one entry per model GGUF
    proj_from_log = False

    for raw, spelling, kind in named:
        if _bucket_entry(raw, spelling, kind, groups, seen, missing, projector, lora):
            proj_from_log = True

    for i, (_head, files) in enumerate(groups):
        for path, spelling in files:
            _add_file(model if i == 0 else draft, path, spelling, seen)
    return model, projector, draft, lora, missing, proj_from_log


def resolve_ggufs(L: dict, explicit: list | None = None) -> Resolved:
    """The GGUFs to read, as separate models: (path, log's own spelling) pairs.

    A GGUF is a model, not a part of one. The model the server loaded, its
    vision projector, and a second model GGUF each get their own row and their
    own total, and their bytes are never added together.

    A basename ending in `-mtp.gguf` proves nothing on its own: such a file
    can carry a whole model (`general.type = model`, block_count + nextn
    layers), and llama.cpp then builds the draft context from that same file.
    A log is exactly that case: its `local path` and every `loaded meta data`
    record name only the `-mtp` file, and `print_info` states that file's
    8.16 GiB. So the records decide, in log order - the first model GGUF a
    load names is the model this frame is about, a later distinct one is a
    second model. That rule belongs to this module, not to where the paths
    were read from: shards named on the command line go through the same
    grouping, because bucketing such a list by `file_kind` instead would fold
    two whole models into one block and one total, budgeting more than the
    log's own paths say.

    The run's projector is part of its load: a `loaded multimodal model`
    record states it outright, so even an explicit list of the model's shards
    pulls in the log's projector file, and the frame keeps it as its own block
    with its own total. That mixed provenance is `files_src`'s `args + log
    paths`, and a projector file the shell cannot open stays an uncounted
    line, not a CLI error.

    Each named file is expanded to its split siblings, so a 6-file model is
    budgeted as one model, and everything is deduped by (st_dev, st_ino):
    the snapshot directory reaches one blob through a symlink, and one blob
    counted twice inflates the budget.

    Returns a Resolved: the buckets above, `files_src`, and `missing`. The
    caller treats a missing path as a CLI error for an explicit list, and as
    an uncounted line for the log's own paths.
    """
    whole = L["log_facts"]
    named, src = _named_entries(L, explicit)
    model, projector, draft, lora, missing, proj_from_log = _resolve_buckets(named)
    if proj_from_log and src == "args":
        src = "args + log paths"
    if src not in ("args", "args + log paths") and not (
            model or projector or draft
            or whole["local_paths"]
            or whole["meta_paths"]
            or whole["mmproj_paths"]):
        src = "the log names no GGUF"
    # one entry per path: the log states the same file in several records,
    # and the not-found line prints each once.
    missing = list(dict.fromkeys(missing))
    return Resolved(model, projector, draft, lora, src, missing)


class Headers(NamedTuple):
    """The tensors of the located GGUFs, one dict per kind: what
    `read_headers` returns.

    A projector's or a second model's tensors are not the model's tensors, so
    every kind gets its own dict and no figure crosses between them; the
    metadata fields come from the model's own files, which is what the frame's
    header names. `err` states which file's header could not be opened, and is
    None when every file opened - an unreadable header stops the run rather
    than printing a table missing that file's rows.
    """
    model: dict
    fields: dict
    projector: dict
    draft: dict
    lora: dict
    err: str | None


def read_headers(buckets: Resolved) -> Headers:
    """The tensors of the located GGUFs, read one kind at a time.

    Takes the first four buckets of a Resolved - the model's files, the
    projector's, the second model's, and the LoRA adapter's - and returns the
    Headers that gather_facts and build_header read.
    """
    kinds: list = []
    fields: dict = {}
    for i, entries in enumerate((buckets.model, buckets.projector, buckets.draft,
                                 buckets.lora)):
        tensors: dict = {}
        for p, _raw in entries:
            try:
                h = parse_gguf_header(p)
            except (OSError, ValueError) as exc:
                return Headers({}, {}, {}, {}, {},
                                "cannot read the GGUF header of %s: %s" % (p, exc))
            if i == 0 and not fields:
                fields = h["fields"]
            for t in h["tensors"]:
                tensors[t["name"]] = t
        kinds.append(tensors)
    return Headers(kinds[0], fields, kinds[1], kinds[2], kinds[3], None)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def die(msg: str) -> int:
    """Print one error line and exit non-zero."""
    print("error: %s" % msg, file=sys.stderr)
    return 1


def parse_args(argv: list) -> "argparse.Namespace":
    """CLI: --color, --header, --footer, --source (each on|off), --sort,
    then the positionals (log, shards). The first option of every flag is
    its default: color on, header/footer/source off, sort vram."""
    parser = argparse.ArgumentParser(
        description="Read a llama.cpp verbose log and the model's GGUF "
                    "shards; print a per-category memory budget table.")
    parser.add_argument("--color", choices=("on", "off"), default="on",
                        help="ANSI color in the table's GiB cells (default: on)")
    parser.add_argument("--header", choices=("on", "off"), default="off",
                        help="the header block (model, log, and the GGUF blocks) "
                             "(default: off)")
    parser.add_argument("--footer", choices=("on", "off"), default="off",
                        help="the footnote section (the How-to-read list) "
                             "(default: off)")
    parser.add_argument("--source", choices=("on", "off"), default="off",
                        help="the Source column (each row's provenance) "
                             "(default: off)")
    parser.add_argument("--sort",
                        choices=("total", "vram", "ram", "disk", "name"),
                        default="vram",
                        help="sort the table's rows - roots and their children - "
                             "by this column, largest first; a dash cell sinks "
                             "below every figure; `name` orders them alphabetically, "
                             "stable across configs (default: vram)")
    parser.add_argument("log", nargs="?",
                        help="path to the llama.cpp verbose log (required)")
    parser.add_argument("shards", nargs="*",
                        help="explicit GGUF shard paths (optional; "
                             "located from the log when absent)")
    return parser.parse_args(argv)


class Facts(TypedDict):
    """The figures of one frame: what `gather_facts` writes and the table reads.

    One contract, shared by its producer and its two readers (`build_rows` and
    `build_table`): the key list is the table's own surface, so a name a reader
    asks for that no producer writes is a type error rather than a dash printed
    by accident, and a test can build a frame by writing these keys instead of
    feeding a log and a GGUF. A footnote item is raised by the row whose cell
    it explains, so `cc` is read where the cuBLAS row is built and never travels
    to the render step.

    Every value is a record's figure or a derivation's arithmetic, and a figure
    no source states is None - never 0, never a guess - which is why the
    placement and byte cells are marked optional here: an optional cell beside
    a marked one is what the log measured. No scan record travels through this
    dict: the raw pass and log dicts stay behind the seam, and every shape a
    row builder reads is one of these keys. The figures are in bytes where the
    row sums them and in MiB where the log stated them.
    """
    categories: dict[str, dict[str, int]]  # per tensor-type category: bytes, placement split, counts
    tensors: dict[str, int]                # the same, summed over every category
    kv_rows: list                  # one entry per KV instance: cells, quants, bytes and the columns those records place
    rotation: list                # the pass's (device, MiB) rotation buffer pairs
    rot_mib: float
    recur_mib: float | None
    recur_place: str | None
    rs_rows: list                 # the pass's (device, MiB) RS buffer pairs with a stated size
    compute_rows: list           # one entry per context's sched_reserve pair: name, dev, host MiB
    fit_compute_dev: float | None  # the fit record's compute column: read only when the pass states no reserve
    fit_compute_host: float | None
    fit_unread_rows: int       # rows of that record the needles did not read
    nextn_mib: float | None      # the h_nextn buffer's size, from its own record
    nextn_place: str | None
    moe: list                      # the pass's (device, MiB) MoE cache pairs: per device, repeated per context
    moe_host: list                 # the pass's (device, MiB) MoE host-tier pairs, same shape
    proj_nt: int | None            # the log's n_tensors record for the projector's tensors
    proj_total_mib: float | None
    proj_model_mib: float | None
    proj_compute_mib: float | None
    proj_place: str | None
    proj_tensors: dict
    draft_bytes: int | None        # the second model's file bytes, None when there is none
    draft_tensors: dict
    draft_buf: list               # the second model's own per-device model buffers
    draft_ctx: bool               # the log builds a draft context from that file
    lora_bytes: int | None       # the LoRA adapter's file bytes, None when there is none
    lora_tensors: dict
    lora_buf: list               # per-device buffer sizes from the log
    lora_count: int | None       # the log's tensor count for the adapter
    ssm_bytes: int                 # derived: one layer's pool, worst case (prints `<=`)
    cublas_bytes: int              # derived: the log's CUDA ARCHS, max stream count
    cc: float | None               # CUDA compute capability: no cc, no cuBLAS row


def _tensor_placement(placed: dict) -> dict:
    """Per-tensor placement from the placement pass's records.

    host: the log overrode the buffer type to CUDA_Host; cpu: a fallback
    group went to CPU (host-side memory, so it lands in the Host column);
    disk: lazy read (the bytes stay on the file, not in the process).
    """
    placement: dict = {}
    for name, _mib, target in placed.get("override", []):
        placement[name] = "host" if target == "CUDA_Host" else "device"
    for name, _q, _count, _from, to in placed.get("fallback", []):
        if to.upper() == "CPU" or to == "CUDA_Host":
            placement[name] = "host"
    for name in placed.get("lazy", {}):
        placement[name] = "disk"
    return placement


def _layer_of(name, layer_dev, n_layer_all):
    """The device the pass's layer records give a block-qualified tensor
    name, or None when the pass printed no such record for that block."""
    m = RE_BLK.match(name)
    if m is None or not layer_dev:
        return None
    il = int(m.group(1))
    if n_layer_all is None:
        return None
    return layer_dev.get(il if il < n_layer_all else n_layer_all)


def _tensor_where(name, placement, layer_dev, n_layer_all, load_mode):
    """The placement a record gives a tensor, or None when no record names it.

    Returns (where, derived): a derived placement follows the load mode
    unambiguously, so the row's Source cell says it is derived.
    """
    where = placement.get(name)
    if where is None:
        dev = _layer_of(name, layer_dev, n_layer_all)
        if dev:
            where = place_of(dev)
    if where is None and RE_OUTLAYER.match(name):
        # a llama.cpp code application, and the row's Source cell is `GGUF + log`: the log's
        # output-layer record gives the device, llama.cpp's tensor table says
        # this name belongs to that layer.
        dev = layer_dev.get(n_layer_all)
        if dev:
            where = place_of(dev)
    # A tensor no record names is still placed when the load_mode unambiguously
    # says where it sits: `none` puts every layer on the CPU, `dio` the
    # repeating layers in the device buffer. `mmap` is already handled by the
    # fallback record, so no derivation is needed there.
    # The input layer is the exception in both: llama.cpp pins it to the CPU
    # device whatever the offload count (`dev_input = { cpu_dev, ... }`,
    # src/llama-model.cpp), so an input name the log never names sits
    # host-side. Deriving it to the device buffer would read host memory as
    # VRAM - the pass's own `CUDA_Host model buffer size` record carries it.
    if where is None:
        if load_mode == "none":
            return "host", True
        if load_mode == "dio":
            return "host" if RE_INPUT.match(name) else "device", True
    return where, False


def _classify_name(name, mtp_cutoff):
    cat = classify(name)
    if mtp_cutoff is not None:
        m = RE_BLK.match(name)
        if m and int(m.group(1)) >= mtp_cutoff:
            cat = "MTP"
    return cat


def _accumulate_tensor(d, t, name, placement, layer_dev, n_layer_all, load_mode):
    d["count"] += 1
    d["total_bytes"] += t["n_bytes"]
    # A tensor the log placed neither by name nor by its block's layer record
    # is left out of every placement column: defaulting it to VRAM would
    # report bytes on a device the log never named. The row's Total still
    # counts it, so the columns can fall short of Total, and the row's own
    # Source cell names how many of its tensors WERE placed.
    where, derived = _tensor_where(name, placement, layer_dev, n_layer_all, load_mode)
    if derived:
        d["by_derived"] += 1
    if where == "disk":
        d["disk_bytes"] += t["n_bytes"]
    elif where == "host":
        d["host_bytes"] += t["n_bytes"]
    elif where == "device":
        d["device_bytes"] += t["n_bytes"]


def _tensor_categories(gguf_tensors, placed, gguf_fields):
    """Group the GGUF's tensors by category, with their placement bytes."""
    placement = _tensor_placement(placed)
    layer_dev = dict(placed.get("layers") or {})
    n_layer_all = max(layer_dev) if layer_dev else None
    arch = gguf_fields.get("general.architecture", "")
    bc = gguf_fields.get(arch + ".block_count")
    nn = gguf_fields.get(arch + ".nextn_predict_layers")
    mtp_cutoff = bc - nn if (bc is not None and nn is not None and nn > 0) else None
    load_mode = placed.get("load_mode")
    categories: dict = {}
    for name, t in gguf_tensors.items():
        cat = _classify_name(name, mtp_cutoff)
        d = categories.setdefault(cat, {"count": 0, "total_bytes": 0, "device_bytes": 0,
                                        "host_bytes": 0, "disk_bytes": 0,
                                        "by_derived": 0})
        _accumulate_tensor(d, t, name, placement, layer_dev, n_layer_all, load_mode)
    return categories


def _per_device(pairs) -> list:
    """The (device, MiB) pairs a run printed, keeping each device's LAST figure.

    Both MoE cache records repeat once per context that builds a cache, and a
    tensor-split run states one figure per device, so a speculative run prints
    one device's figure twice: the reading `_recur_total` makes of the
    recurrent-state record, and adding the list would print the allocation
    doubled.
    """
    by_dev: dict = {}
    for label, mib in pairs or []:
        by_dev[label] = mib
    return list(by_dev.items())


def _recur_total(chosen: dict):
    """The run's recurrent-state figure, summed over the contexts that state one."""
    by_ctx: dict = {}
    for ctx, mib in chosen.get("recurrent") or []:
        # one context's state is the last figure THAT context printed; the run's
        # figure is those contexts added. A draft context's `size = 0.00` says
        # IT holds no recurrent state - it does not revoke the target's, which
        # is what a single last-wins float read.
        by_ctx[ctx] = mib
    return sum(by_ctx.values()) or None


def _compute_rows(chosen: dict) -> list:
    """One Compute Buffer row per context's live sched_reserve pair."""
    # llama.cpp reserves one compute buffer per context, and a speculative run
    # has two: the target's and the draft's (the `creating MTP draft context`
    # record, common/speculative.cpp, splits the pass's records). One row per
    # live buffer, from the `sched_reserve` records themselves - a fit block
    # states only the attempt it was fitting, and on this run that was the
    # draft context's. A context that re-reserves replaces its figure: the
    # teardown lines print the last one as the buffer that was live.
    reserves: dict = {}
    for ctx, label, mib in chosen.get("compute") or []:
        reserves.setdefault(ctx, {})[label] = mib
    return [_compute_row(ctx, figs, len(reserves) == 1) for ctx, figs in sorted(reserves.items())]


def _compute_row(ctx, figs, single):
    name = "Compute Buffer" if single else (
        "Compute Buffer (model)" if ctx == 0 else "Compute Buffer (draft)")
    return {
        "name": name,
        "dev": _place_sum(figs.items(), "device") or None,
        "host": _place_sum(figs.items(), "host") or None,
    }


def _fit_figure(rows, kind):
    row = next((r for r in rows if r.get("kind") == kind), None)
    if row is None:
        return None
    v = row.get("compute")
    return v if isinstance(v, (int, float)) else None


def _fit_figures(whole: dict) -> tuple:
    """The fit record's device/host compute columns, and its unread row count."""
    rows = [r for r in (whole["fit"] or {}).get("rows", []) if isinstance(r, dict)]
    return (_fit_figure(rows, "device"),
            _fit_figure(rows, "host"),
            int((whole["fit"] or {}).get("unparsed_rows") or 0))


def _kv_row_from_records(rec, pend, labels, disk, indexer):
    """Build one KV row from the records preceding its ``size =`` record."""
    stated = sum(m for _l, m in pend) + disk
    if stated:
        dev = sum(m for l, m in pend if place_of(l) == "device")
        host = sum(m for l, m in pend if place_of(l) == "host")
        place = None          # the records already split the bytes
    else:
        place = place_of_labels(labels)
        dev = _place(rec["size"], place, "device") or 0.0
        host = _place(rec["size"], place, "host") or 0.0
    return {**rec, "dev": dev, "host": host, "disk": disk,
            "bytes": stated or rec["size"], "place": place,
            "indexer": indexer}


def _kv_context_rows(events):
    """Fold one context's ordered KV events, flushing at each size record."""
    rows = []
    pend, labels, disk, indexer = [], [], 0.0, False
    for e in events:
        kind = e[0]
        if kind == "buf":
            pend.append((e[2], e[3]))
            labels.append(e[2])
        elif kind == "mmap":
            disk += e[2]
        elif kind == "dev":
            labels.append(e[2])
        elif kind == "idx":
            indexer = True
        else:
            rows.append(_kv_row_from_records(e[2], pend, labels, disk, indexer))
            pend, labels, disk, indexer = [], [], 0.0, False
    return rows


def _kv_instances(chosen: dict) -> list:
    """The pass' KV cache instances, as row-ready figures.

    The cache records print before the cache's own `size =` line, so walk them
    in order per context and flush one row at each `size =` record - grouped by
    context, so one context's records never pair with another's. Each row
    carries the `size =` record's fields beside the split those records state:
    a buffer record's bytes go to the column its own label places
    (`place_of`), the file-backed record's to DISK, and a record stating
    `0.00 MiB` places without sizing. When the records state no bytes at all,
    the row keeps the `size =` figure and takes the placement of that cache's
    own labels - one column when they agree, no column when they do not. A
    record that arrives with no `size =` record after it - a load cut short, a
    trial that never printed its cache - is not read into any row: the row
    counts only the caches the log states, as the fit block counts its unread
    rows.
    """
    by_ctx: dict = {}
    for e in chosen.get("kv_seq") or []:
        by_ctx.setdefault(e[1], []).append(e)
    rows = []
    for ctx in sorted(by_ctx):
        rows.extend(_kv_context_rows(by_ctx[ctx]))
    return rows


def _context_rows(chosen: dict, whole: dict) -> dict:
    kv_rows = _kv_instances(chosen)
    recur_mib = _recur_total(chosen)
    recur_place = place_of_labels([l for l, _s in chosen.get("rs_buffer", [])])
    rot_mib = sum(r[1] for r in chosen.get("rotation", []))
    compute_rows = _compute_rows(chosen)
    fit_dev, fit_host, fit_unread = _fit_figures(whole)
    return {"kv_rows": kv_rows,
            "recur_mib": recur_mib, "recur_place": recur_place,
            "rot_mib": rot_mib,
            "compute_rows": compute_rows,
            "fit_compute_dev": fit_dev, "fit_compute_host": fit_host,
            "fit_unread_rows": fit_unread}


def _projector(chosen: dict, whole: dict, resolved: Resolved, headers: Headers) -> dict:
    mt = chosen.get("mtmd_hparams") or {}
    proj_model_mib = mt.get("model_mib")
    mc = chosen.get("mtmd_compute")
    proj_compute_mib = mc[1] if mc else (whole["mtmd_add"][0] if whole.get("mtmd_add") else None)
    proj_total_mib = whole.get("mtmd_total")
    # where the log's own [mtmd] fit record says the projector's bytes go
    proj_place = place_of(whole["mtmd_add"][1]) if whole.get("mtmd_add") else None
    if mc:
        proj_place = place_of(mc[0]) if proj_place is None else proj_place
    lora_files = resolved.lora
    lora_bytes = sum(os.path.getsize(p) for p, _r in lora_files) if lora_files else None
    return {"proj_total_mib": proj_total_mib, "proj_model_mib": proj_model_mib,
            "proj_compute_mib": proj_compute_mib, "proj_place": proj_place,
            "proj_tensors": headers.projector, "draft_tensors": headers.draft,
            "lora_bytes": lora_bytes, "lora_tensors": headers.lora,
            "lora_buf": chosen.get("lora_buf", []),
            "lora_count": chosen.get("lora_count")}


def _ssm_bytes(arch_prefix, gguf_fields):
    ssm_state = gguf_fields.get(arch_prefix + ".ssm.state_size")
    ssm_group = gguf_fields.get(arch_prefix + ".ssm.group_count")
    ssm_inner = gguf_fields.get(arch_prefix + ".ssm.inner_size")
    ssm_heads = gguf_fields.get(arch_prefix + ".attention.head_count")
    ssm_layers = gguf_fields.get(arch_prefix + ".block_count")
    if not (isinstance(ssm_state, (int, float)) and
            isinstance(ssm_group, (int, float)) and
            isinstance(ssm_inner, (int, float)) and
            isinstance(ssm_heads, (int, float)) and
            isinstance(ssm_layers, (int, float))):
        return 0
    if not ssm_heads:
        return 0
    ssm_state, ssm_group, ssm_inner, ssm_heads, ssm_layers = (
        int(v) for v in (ssm_state, ssm_group, ssm_inner, ssm_heads, ssm_layers))
    chunk = 256  # SSM_SSD_CHUNK_SIZE (hardcoded)
    head_dim = ssm_inner // ssm_heads
    CB = chunk * chunk * ssm_group * 4
    X_dt = chunk * head_dim * ssm_heads * 2
    C_s = ssm_state * chunk * ssm_heads * 4
    M = chunk * chunk * ssm_heads * 2
    B_w = ssm_state * chunk * ssm_heads * 2
    raw = CB + X_dt + C_s + M + B_w
    aligned = ((int(raw * 1.05) + 255) // 256) * 256
    return aligned * ssm_layers


def _scratch(whole: dict, gguf_fields: dict) -> dict:
    cc = whole.get("cc")
    cublas_mib = None
    if cc is not None:
        cublas_mib = 8 * (32 if cc >= 9.0 else 4)
    ssm_bytes = 0
    arch_prefix = gguf_fields.get("general.architecture", "")
    ssm_bytes = _ssm_bytes(arch_prefix, gguf_fields) if arch_prefix else 0
    cublas_bytes = int((cublas_mib or 0) * MIB)
    return {"ssm_bytes": ssm_bytes, "cublas_bytes": cublas_bytes, "cc": cc}


def _tensor_sums(categories):
    return {"total": sum(d["total_bytes"] for d in categories.values()),
            "dev": sum(d["device_bytes"] for d in categories.values()),
            "host": sum(d["host_bytes"] for d in categories.values()),
            "disk": sum(d["disk_bytes"] for d in categories.values()),
            "count": sum(d["count"] for d in categories.values())}


def _nextn_facts(chosen):
    """The `Nextn Buffer (h_nextn)` row's figures, summed over every context.

    The record is per context, so a merged pair carries both contexts' buffers:
    each tuple's last two items are the device label and the size, and the row
    sums them - a draft's zero states no buffer of its own, it does not revoke
    the target's.
    """
    nextn_buf = chosen.get("nextn") or []
    nextn_mib = sum(e[-1] for e in nextn_buf) or None
    nextn_place = place_of_labels([e[-2] for e in nextn_buf])
    return nextn_mib, nextn_place


def _pass_at(passes, index):
    """Return one load pass, or an empty pass when the index is unavailable."""
    return passes[index] if index < len(passes) else {}


def _draft_buffers(chosen, draft_files, placement_pass, chosen_pass):
    """Return draft buffer records only for a distinct second-model load."""
    if not draft_files or placement_pass == chosen_pass:
        return []
    return list(chosen.get("buffers", {}).items())


def gather_facts(L, resolved: Resolved, headers: Headers) -> Facts:
    """Gather the table's facts from the passes and the GGUF headers.

    Takes the Resolved and Headers that main() located and read - the second
    model's files, and the per-kind tensors and fields - and returns the facts
    dict that build_table reads: the TENSORS categories and their sums, the
    KV / recurrent / MoE / projector / draft rows, and the fit and scratch
    figures. The scan's raw pass and log dicts stay behind this seam: every
    shape a row builder reads is a key of the returned Facts.

    Two passes feed it: the placement pass states the model's tensors, their
    placements, the MoE cache and the buffer totals, and the chosen pass states
    the contexts' rows - folded across both loads when a second one merged.
    When that chosen pass is the distinct second model's load, its model-buffer
    totals also place the DRAFT / 2ND MODEL row.
    """
    whole = L["log_facts"]
    gguf_tensors, gguf_fields = headers.model, headers.fields
    passes = L["load_passes"]
    chosen = _pass_at(passes, L["chosen_pass"])
    placed = _pass_at(passes, L["placement_pass"])

    # ---- tensor placement, from the pass that loaded the model ---------------
    categories = _tensor_categories(gguf_tensors, placed, gguf_fields)
    tensors = _tensor_sums(categories)

    ctx = _context_rows(chosen, whole)
    proj = _projector(chosen, whole, resolved, headers)
    scratch = _scratch(whole, gguf_fields)

    draft_files = resolved.draft
    draft_bytes = sum(os.path.getsize(p) for p, _r in draft_files) if draft_files else None
    # When two real loads exist, the chosen pass is the second model's own
    # load; the placement pass is the first model's. A single-pass run cannot
    # attribute its buffer totals to the second GGUF, so it keeps no draft_buf.
    draft_buf = _draft_buffers(chosen, draft_files,
                               L["placement_pass"], L["chosen_pass"])
    nextn_mib, nextn_place = _nextn_facts(chosen)

    return {
        "categories": categories,
        "tensors": tensors,
        "kv_rows": ctx["kv_rows"],
        "rotation": chosen.get("rotation") or [],
        "rot_mib": ctx["rot_mib"],
        "recur_mib": ctx["recur_mib"], "recur_place": ctx["recur_place"],
        "rs_rows": [(label, size) for label, size in chosen.get("rs_buffer", []) if size],
        "compute_rows": ctx["compute_rows"],
        "fit_compute_dev": ctx["fit_compute_dev"], "fit_compute_host": ctx["fit_compute_host"],
        "fit_unread_rows": ctx["fit_unread_rows"],
        "nextn_mib": nextn_mib, "nextn_place": nextn_place,
        "moe": placed.get("moe") or [], "moe_host": placed.get("moe_host") or [],
        "proj_nt": chosen.get("mtmd_nt"),
        "proj_total_mib": proj["proj_total_mib"], "proj_model_mib": proj["proj_model_mib"],
        "proj_compute_mib": proj["proj_compute_mib"], "proj_place": proj["proj_place"],
        "proj_tensors": proj["proj_tensors"],
        "draft_bytes": draft_bytes, "draft_tensors": proj["draft_tensors"],
        "draft_buf": draft_buf,
        "draft_ctx": bool(whole.get("draft_ctx")),
        "lora_bytes": proj["lora_bytes"], "lora_tensors": proj["lora_tensors"],
        "lora_buf": proj["lora_buf"], "lora_count": proj["lora_count"],
        "ssm_bytes": scratch["ssm_bytes"], "cublas_bytes": scratch["cublas_bytes"],
        "cc": scratch["cc"],
    }


def _log_says(whole: dict, entry) -> dict:
    """What the log states about one GGUF, keyed by the path it spells.

    Empty for an entry the log names nothing about: a shard whose inode
    matches no record the log wrote. No figure is invented for those.
    """
    return whole["by_file"].get(entry[1], {}) if entry[1] else {}


def _group_says(whole: dict, files) -> dict:
    """The log's figures for one GGUF, whichever of its shards it names.

    A split model is one file to the log: its records name the head shard,
    so the group's figures come from the first member the log names rather
    than only from the first entry in the list.
    """
    for entry in files:
        stated = _log_says(whole, entry)
        if stated:
            return stated
    return {}


def _model_line(whole: dict, headers: Headers, model_files) -> str:
    """The Model line: the header's own name, falling back to the log's."""
    says = _group_says(whole, model_files)
    model_name = headers.fields.get("general.name")
    name_src = "GGUF general.name"
    if not model_name and says.get("model_name"):
        model_name, name_src = says["model_name"], "log"
    return "Model:    %s (%s)" % (
        model_name or "the log and the GGUF header state no name",
        name_src if model_name else "no source")


def _log_lines(L: dict, placed: dict) -> tuple:
    """The Log, parsed, Load and Buffers lines, and the pass's buffer total.

    The pass here is the placement pass: its `load_mode`, offload verdict and
    buffer totals are the model load's own, and its buffer total is the figure
    the model block's parenthetical reconciles against the file's size.
    """
    log_stats = L["log"]
    out = ["Log:      %s (%.2f MiB, mtime %s)"
           % (log_stats["path"], log_stats["bytes"] / MIB,
              time.strftime("%Y-%m-%d %H:%M",
                            time.localtime(log_stats["mtime"])))]
    # How much of the FILE the scan read. Counting records instead would mean
    # decoding the chatter the stop exists to avoid, and a count taken over the
    # scan's own loop is always ~100%: the walk stops at its first unread record,
    # so it sees exactly one more record than it keeps. The byte offset of the
    # load phase's `model loaded` line is already known, and it is the fraction
    # a reader needs - the appended-run log that cuts at 1% says so here.
    read = (log_stats["bytes"] if log_stats["boundary"] is None
            else log_stats["boundary"])
    pct = 100.0 * read / log_stats["bytes"] if log_stats["bytes"] else 0.0
    out.append("          parsed %.0f%% of the log's bytes" % pct)
    off = placed.get("offload")
    mode = placed.get("load_mode")
    out.append("Load:     %s%s" % (
        "load_mode = %s" % mode if mode else "load_mode unknown",
        ", offloaded %d/%d layers to GPU" % off if off else ""))
    bufs = placed.get("buffers", {})
    if bufs:
        out.append("Buffers:  %s (log)" % (
            ", ".join("%s %s GiB in %d" % (bt, _fmt(_mib(s)),
                                            placed["buffer_counts"].get(bt, 0))
                      for bt, s in sorted(bufs.items(), key=lambda x: -x[1]))))
    log_bytes = int(sum(bufs.values()) * MIB) if bufs else None
    return out, log_bytes


def _provenance_line(files_src: str):
    """The GGUF: line, only when the files did not come from the log's paths."""
    if files_src == "log paths":
        return None
    return "GGUF:     %s" % (
        "named on the command line, not located from the log"
        if files_src == "args" else
        "named on the command line, projector located from the log"
        if files_src == "args + log paths" else
        "the log names no GGUF")


def _stated_figures(role, files, whole, chosen):
    gsays = _group_says(whole, files)
    stated = []
    if gsays.get("n_tensors") is not None:
        stated.append("%d tensors" % gsays["n_tensors"])
    if gsays.get("file_size_gib") is not None:
        stated.append("%.2f GiB" % gsays["file_size_gib"])
    # The lora block's log figures come from the chosen pass's own records,
    # not from `by_file`: the log states no `print_info` for the adapter,
    # so `group_says` is empty and the parenthetical must name what the
    # pass did state - its tensor count and its buffer size.
    if role == "lora" and not stated:
        lc = chosen.get("lora_count")
        lb = chosen.get("lora_buf", [])
        if lc is not None:
            stated.append("%d tensors" % lc)
        if lb:
            stated.append("%.2f MiB" % sum(s for _d, s in lb))
    return stated


def _block_note(role, gsays, stated, log_bytes, gibs):
    note = "  (log: %s)" % ", ".join(stated) if stated else ""
    if role == "model" and stated and log_bytes is not None:
        # The block's own parenthetical already states the model's log figures
        # - its tensor count is this same record's figure, and its size is
        # this record's whenever the log's own `print_info: file size` and
        # the pass's buffer totals round to the same GiB. Printing the
        # parenthetical then stated two figures twice six lines apart. What
        # IS worth the line is a model whose two log records disagree: the
        # size the pass's buffer totals show is not the size the file's own
        # line states, so that one prints, named as a disagreement.
        same_size = gsays.get("file_size_gib") is None or (
            "%.2f" % gsays["file_size_gib"]) == gibs(log_bytes)
        if same_size:
            note = ""
        elif gsays.get("file_size_gib") is not None:
            note = "  (log's own records disagree: %s)" % ", ".join(stated)
    return note


def _gguf_block(role, files, whole, log_bytes, chosen, gibs, name_w, size_w) -> list:
    """One GGUF block: header line, file lines, and the total line."""
    gsays = _group_says(whole, files)
    head = [role, "%d file%s" % (len(files),
                                 "s" if len(files) > 1 else "")]
    if gsays.get("file_type"):
        head.append(gsays["file_type"])
    out = ["  %s (%s):" % (head[0], ", ".join(head[1:]))]
    for p, _r in files:
        out.append("    %s %*s GiB"
                   % (os.path.basename(p).ljust(name_w), size_w,
                      gibs(os.path.getsize(p))))
    stated = _stated_figures(role, files, whole, chosen)
    note = _block_note(role, gsays, stated, log_bytes, gibs)
    out.append("    %s %*s GiB%s"
               % ("total:".ljust(name_w), size_w,
                  gibs(sum(os.path.getsize(p) for p, _r in files)), note))
    return out


def _surplus_line(whole, model_files, draft_files):
    # `llama_model_loader: additional N GGUFs metadata loaded` counts a split
    # model's OWN shards: llama.cpp states one `loaded meta data ... from` path
    # for a split model (its head shard) and loads the rest of the shards'
    # metadata silently, so those N loads are the files the block above already
    # lists. Restating the count read as an unlisted extra model, so only a
    # surplus earns a line: metadata the log loaded for a GGUF this frame does
    # not list at all.
    listed = len(model_files) + len(draft_files)
    surplus = (whole["extra_ggufs"] - (listed - 1)
               if whole.get("extra_ggufs") is not None else 0)
    if surplus <= 0:
        return None
    return "  (log: %d more GGUF's metadata loaded by that run, not among" \
        " the files listed above)" % surplus


def _missing_line(resolved):
    if not resolved.missing:
        return None
    return "  not found locally: %s" % ", ".join(
        os.path.basename(p) for p in resolved.missing)


def _header_groups(resolved, whole, gibs):
    model_files, projector_files, draft_files = (
        resolved.model, resolved.projector, resolved.draft)
    groups = (("model", model_files), ("projector", projector_files),
              ("draft model" if whole.get("draft_ctx") else "second model",
               draft_files),
              ("lora", resolved.lora))
    all_files = [p for _role, files in groups for p, _r in files]
    name_w = max([len("total:")] +
                 [len(os.path.basename(p)) for p in all_files])
    size_w = max([len("-")] +
                 [len(gibs(os.path.getsize(p))) for p in all_files])
    return groups, name_w, size_w, model_files, draft_files


def _header_blocks(groups, whole, log_bytes, chosen, gibs, name_w, size_w):
    out = []
    for role, files in groups:
        if not files:
            continue
        out += _gguf_block(role, files, whole, log_bytes, chosen, gibs,
                           name_w, size_w)
    return out


def build_header(L, resolved: Resolved, headers: Headers):
    """Render the header block: what this run loaded.

    Takes the Resolved and Headers that main() located and read - the buckets,
    the provenance, what could not be opened, and the model's metadata
    fields - and returns the printed text: Model, Log, parsed, Load,
    Buffers, and the per-GGUF blocks. This function prints nothing, so a
    test can feed the inputs and check the lines without a log, a GGUF, or
    a full render.
    """
    whole = L["log_facts"]
    passes = L["load_passes"]
    chosen = _pass_at(passes, L["chosen_pass"])
    placed = _pass_at(passes, L["placement_pass"])
    gibs = lambda b: _fmt(_div(b, GIB))
    model_files, draft_files = resolved.model, resolved.draft
    out = [_model_line(whole, headers, model_files)]
    log_lines, log_bytes = _log_lines(L, placed)
    out += log_lines
    prov = _provenance_line(resolved.files_src)
    if prov:
        out.append(prov)
    # One block per GGUF, each with its own total: these are separate models
    # and separate files, so their bytes never add into one figure.
    groups, name_w, size_w, model_files, draft_files = _header_groups(
        resolved, whole, gibs)
    out += _header_blocks(groups, whole, log_bytes, chosen, gibs, name_w, size_w)
    surplus_line = _surplus_line(whole, model_files, draft_files)
    if surplus_line:
        out.append(surplus_line)
    missing = _missing_line(resolved)
    if missing:
        out.append(missing)
    out.append("")
    return "\n".join(out)


# The table's six columns, in print order: the header's label and the cell's
# width. The name column is as wide as the frame's longest row name, so its
# width is None here and the render step supplies it; the other five are fixed.
# GIB_COLS names the four columns a step may sum, colour and mark - the count
# column never is, so that is its own fact rather than "all but the first".
# Every step that touches a column by index reads these two names, which is
# why the six-column shape is stated once and not once per step.
COLUMNS = (
    ("Category", None),
    ("Tensors", 8),
    ("Total GiB", 10),
    ("VRAM GiB", 10),
    ("RAM GiB", 10),
    ("DISK GiB", 10),
)
GIB_COLS = (2, 3, 4, 5)
# The --sort flag's name for each sortable figure column: the flag
# names a column and this mapping is the one place its name becomes the index
# a step reads through row.cell(idx). Every GIB column is sortable; the Tensors
# count column never is, so it is not in this map either. `name` is not a
# figure column - it bypasses this map and ranks by the row's name string.
SORT_COLS = {"total": 2, "vram": 3, "ram": 4, "disk": 5}


@dataclass(frozen=True)
class Row:
    """One row of the budget table: its cells, its source, its marks, its notes.

    A cell is the text as it prints - a figure already formatted, or a dash -
    and `cell(idx)` is how a step that works by column index reaches it, so
    `COLUMNS` numbers what the fields name. `max_cols` says which columns this
    row's figures are a static maximum, and `notes` carries the footnote items
    the row raises for itself, which is why a fold can promote a child with
    `_replace`: a new field cannot be left out of the promoted row, and a note
    spells the row's name exactly as the table printed it. A test reads these
    fields directly, without parsing the text.

    A frozen dataclass rather than a `NamedTuple` like this module's other
    value types: the row's own tensor count is `count`, and a tuple subclass
    would shadow `tuple.count` with it, so the field the Tensors column prints
    could not be read without a type checker's complaint.
    """

    name: str
    count: str
    total: str
    vram: str
    ram: str
    disk: str
    source: str
    max_cols: tuple
    notes: tuple = ()

    def cell(self, idx: int) -> str:
        """This row's cell for column `idx`, as `COLUMNS` numbers them."""
        return (self.name, self.count, self.total, self.vram, self.ram,
                self.disk)[idx]

    def _replace(self, **cells):
        """This row with some fields swapped, for a fold that promotes a child:
        the cells carry over and only the name (and, for the KV fold, the
        source) change, so a fold cannot drop a field the promoted row needs."""
        return dataclass_replace(self, **cells)


def _width(idx: int, col_w: int) -> int:
    """A column's width in this frame: the name column is as wide as the frame's
    longest row name, the other five are fixed."""
    _label, width = COLUMNS[idx]
    return col_w if width is None else width


def _table_format(col_w: int) -> str:
    """The one format string the table's own lines share: the name column
    left-justified, every other column right-justified at its own width. The
    header and the two rules are built with it, so they line up with the cells
    by construction rather than by a second copy of the widths."""
    parts = []
    for idx in range(len(COLUMNS)):
        align = "<" if idx == 0 else ">"
        parts.append("{:%s%d}" % (align, _width(idx, col_w)))
    return " ".join(parts)


def _source_cell(line: str, source_text: str, show_source: bool = False) -> str:
    """The Source column, appended to a line already set to its columns: two
    spaces, then what that line's figures came from - the header's own label,
    or the rule's dashes. A row whose Source cell is empty keeps the two spaces
    and prints nothing after them, so the columns end where the numbers do.
    Under --source off the column is suppressed entirely: the line ends where
    the numbers do, with no appended two spaces."""
    if not show_source:
        return line
    return line + "  " + source_text


def _rule(col_w: int, show_source: bool = False) -> str:
    """The rule under the header and the one over the TOTAL row: the same
    columns the data rows print, dashed, and the Source column dashed too
    (unless --source off suppresses it)."""
    return _source_cell(_table_format(col_w).format(
        *["-" * _width(idx, col_w) for idx in range(len(COLUMNS))]),
        "-" * 10, show_source)


def _mark_cols(rows) -> tuple:
    """The columns the `<=` mark reaches in this set of rows: a column carries
    the mark when some row's cell in it is marked AND populated. A dash claims
    no maximum, so it neither carries a mark nor carries one up into a parent's
    or the TOTAL row's cell - which is how a reader subtracts only the marked
    part of a column when reconciling it with a live nvidia-smi reading."""
    return tuple(sorted({idx for r in rows for idx in r.max_cols
                         if idx in GIB_COLS and r.cell(idx) != "-"}))


def _col_sum(rows, idx: int) -> float | None:
    """One column's sum over these rows: a dash adds nothing, and a column no
    row populates states no figure - None, which prints as a dash - rather than
    a 0 that would claim the run holds none of it."""
    vals = [float(r.cell(idx)) for r in rows if r.cell(idx) != "-"]
    return sum(vals) if vals else None


def _print_row(row: Row, col_w: int, col_colors: dict | None,
               show_source: bool = False) -> str:
    """Print one row: apply the `<=` mark, format the columns, and wrap the
    GiB cells in their color. The mark is applied here and not baked into the
    cell text, so a test can read the number and the mark apart, and so a
    dash is never printed as `<=-`. The color wraps the number a record or a
    derivation stated, the mark sits outside it and the pad outside that,
    which keeps a column ending where the separator does while the ANSI codes
    stay invisible to the eye. Every row (root and child) is coloured by its
    fraction of the column's TOTAL; a parent's fraction is the sum of its
    children's."""
    parts = []
    for idx in range(len(COLUMNS)):
        value = row.cell(idx)
        marked = idx != 0 and idx in row.max_cols and value != "-"
        parts.append(_print_cell(idx, value, marked, _width(idx, col_w), col_colors))
    return _source_cell(" ".join(parts), row.source, show_source)


def _print_cell(idx, value, marked, width, col_colors):
    if idx in GIB_COLS and col_colors and value in col_colors[idx]:
        pad = " " * (width - len(value) - (2 if marked else 0))
        return pad + ("<=" if marked else "") + col_colors[idx][value]
    cell = ("<=" + value) if marked else value
    return cell.ljust(width) if idx == 0 else cell.rjust(width)


def _build_color_maps(all_rows: list, root_rows: list, color: bool) -> dict:
    """Build the per-column color maps. The TOTAL row's value per column
    is the sum of the root rows' values in that column. Every row (root and
    child) is coloured by the fraction of the column's total it occupies:
    100% is red, 0% is green. A parent's fraction is the sum of its
    children's, so the percentages add up. A map is keyed by the cell text
    WITHOUT its `<=` mark, which is how the print step looks a colour up
    while printing the mark outside it."""
    col_totals = {idx: _col_sum(root_rows, idx) or 0.0 for idx in GIB_COLS}
    col_colors: dict = {idx: {} for idx in GIB_COLS}
    if color:
        for r in all_rows:
            for idx in GIB_COLS:
                val = r.cell(idx)
                if val != "-" and col_totals[idx] > 0:
                    col_colors[idx][val] = _color(val, float(val), col_totals[idx])
    return col_colors


def _build_footnote(all_rows: list) -> list:
    """Build the footnote: one markdown list of what this frame shows,
    and nothing else. The items are in the order the reader meets them:
    the `<=` mark in a cell, then one item per derived row the frame
    printed. A mark's item prints only when the frame shows that mark.

    A row raises its own item where it is built, so an item for a row this
    frame never printed cannot appear, and an item naming a row spells that
    row's name exactly as the table printed it - the two cannot disagree
    because there is one name to spell, the promoted root's as much as the
    child's. An item several rows raise is listed once, at the first row
    that shows it."""
    items = []
    if _mark_cols(all_rows):
        items.append(("<= in a cell",
                      "the most that line item can cost, not a measured value"))
    seen = set()
    for r in all_rows:
        for label, body in r.notes:
            # a note labelled None names itself by the row that carries it
            label = ("%s (llama.cpp code)" % r.name.strip()
                     if label is None else label)
            if label not in seen:
                seen.add(label)
                items.append((label, body))

    def wrap(text, first, rest):
        words = text.split()
        line, out = "", []
        for w in words:
            if line and len(line) + 1 + len(w) > 92:
                out.append(line)
                line = w
            else:
                line = (line + " " + w) if line else w
        out.append(line)
        return [first + out[0]] + [rest + ln for ln in out[1:]]

    lines = []
    for item, body in items:
        parts = body.split("; ")
        lines.extend(wrap("%s: %s" % (item, parts[0]), " - ", "    "))
        for sub in parts[1:]:
            lines.extend(wrap(sub, "    - ", "        "))
    return lines


def _fmt_row(name, count, total, dev, host, disk, src, max_cols=(), notes=()):
    """Numbers are already in the column's unit (GiB); None -> a dash.

    `max_cols` names this row's static-maximum cells - columns (2, 3, 4, 5)
    are Total, VRAM, RAM, DISK - and `_print_row` prints `<=` on them: a
    llama.cpp-code allocation is the most that line item can cost, not
    necessarily what the run holds at once, and a figure read from a record
    needs no such mark. Dash cells are never marked: there is no maximum
    claimed for them. `notes` are the footnote items this row raises for
    itself, each a (label, body) pair; a label of None means this row's own
    printed name, so the item cannot spell a row the table did not print.
    """
    return Row(name, "-" if count is None else str(count), _fmt(total), _fmt(dev),
               _fmt(host), _fmt(disk), src, tuple(max_cols), notes)


def _fold_single(subs, parent, promote):
    """Promote a single sub-row that IS the whole row.

    Returns (promoted, []) when one sub-row repeats every cell of its
    parent, else (parent, subs) unchanged. `promote` re-spells the child
    with `_replace`: the child's cells are the parent's, so a promoted row
    keeps its marks and its notes, and only its name and Source cell change
    - which is why the two blocks' rules differ by one line each.
    """
    if len(subs) == 1 and all(subs[0].cell(i) == parent.cell(i)
                             for i in range(1, len(COLUMNS))):
        return promote(subs[0]), []
    return parent, subs


def _placement_src(d):
    """This tensor row's Source cell, and the note its derived placement raises."""
    src, notes = "GGUF + log", ()
    if d.get("by_derived"):
        src += " (%d derived)" % d["by_derived"]
        notes = (("load_mode derivation",
                  "a tensor no record names sits where the load mode says: `none` "
                  "on the CPU, `dio` in the device buffer - except an input-layer "
                  "name, which llama.cpp pins to the CPU whatever the offload count"),)
    return src, notes


def _tensors_block(facts):
    categories = facts["categories"]
    t = facts["tensors"]
    if not t["total"]:
        return None
    subs = []
    for cat, d in sorted(categories.items(), key=lambda x: -x[1]["total_bytes"]):
        src, notes = _placement_src(d)
        subs.append(_fmt_row("  " + cat, d["count"], _gib(d["total_bytes"]),
                             _gib_if(d["device_bytes"]), _gib_if(d["host_bytes"]),
                             _gib_if(d["disk_bytes"]), src, (), notes))
    # A root row that has sub-rows under it states no source: every cell of
    # it is those rows' cells added up, and each of them names where its own
    # placement came from, so a source on the root row would only restate the
    # rows under it.
    parent = _fmt_row("TENSORS", t["count"], _gib(t["total"]),
                      _gib_if(t["dev"]), _gib_if(t["host"]), _gib_if(t["disk"]), "")
    return _gib(t["total"]), [parent] + subs


def _moe_block(facts):
    """The MoE cache and its host tier: two allocations, printed as one row.

    The cache is the copy of the experts a run keeps on the device for small
    batches (`--moe-cache-mib`), and the tier is llama.cpp's "LRU in pinned RAM
    between the cache and the model files" (`--moe-cache-host-mib`). Both are
    allocations of their own, so they sit in a row BESIDE the `Experts` row,
    whose cells stay the tensors' own placement: folding them into `Experts` made
    a cache resize read as the experts' cost changing, and read the tier as a
    placement when it is a buffer. Each record repeats per context, so the row
    reads the last figure each device printed and places it by that record's own
    device. Record-stated, so no `<=` and no footnote item.
    """
    caches, tier = _per_device(facts["moe"]), _per_device(facts["moe_host"])
    vram = _place_sum(caches, "device")
    ram = _place_sum(caches, "host") + _place_sum(tier, "host")
    disk = _place_sum(caches, "disk") + _place_sum(tier, "disk")
    if not (vram or ram or disk):
        return None
    return _mib(vram + ram + disk), [
        _fmt_row("MoE CACHE", None, _mib(vram + ram + disk),
                 _mib(vram) if vram else None, _mib(ram) if ram else None,
                 _mib(disk) if disk else None, "log")]


def _projector_block(facts):
    proj_total_mib = facts["proj_total_mib"]
    proj_model_mib = facts["proj_model_mib"]
    proj_compute_mib = facts["proj_compute_mib"]
    if not (proj_total_mib or proj_model_mib):
        return None
    proj_place = facts["proj_place"]
    subs = _projector_subs(facts, proj_place, proj_model_mib, proj_compute_mib)
    # With children the parent is their sum: the log's `[mtmd] estimated
    # worst-case memory usage of mmproj` record states that same figure (a
    # run's figure = its tensors + compute), so a parent naming itself as an
    # estimate restated two rows below it. Only a run that states no child
    # figure leaves that estimate standing on its own row, and that row names it.
    parent_mib = ((proj_model_mib or 0) + (proj_compute_mib or 0)
                  if subs else proj_total_mib)
    parent = _fmt_row("PROJECTOR", None, _mib(parent_mib),
                      _place(_mib(parent_mib), proj_place, "device"),
                      _place(_mib(parent_mib), proj_place, "host"),
                      None, "" if subs else "log")
    return _mib(parent_mib), [parent] + subs


def _projector_subs(facts, proj_place, proj_model_mib, proj_compute_mib):
    subs = []
    if proj_model_mib:
        subs.append(_fmt_row("  Projector Tensors",
                             facts["proj_nt"] or len(facts["proj_tensors"]) or None,
                             _mib(proj_model_mib), None,
                             _place(_mib(proj_model_mib), proj_place, "host"), None,
                             "GGUF + log"))
    if proj_compute_mib:
        subs.append(_fmt_row("  Projector Compute", None, _mib(proj_compute_mib), None,
                             _place(_mib(proj_compute_mib), proj_place, "host"), None,
                             "log"))
    return subs


def _draft_block(facts):
    draft_bytes, draft_tensors = facts["draft_bytes"], facts["draft_tensors"]
    if not draft_bytes:
        return None
    # "draft" only when the log itself builds a draft context from that file;
    # otherwise it is a second model GGUF, and calling it a draft would be
    # this script's guess, not the log's fact.
    second = "DRAFT" if facts["draft_ctx"] else "2ND MODEL"
    draft_buf = facts["draft_buf"]
    dev = _place_sum(draft_buf, "device")
    host = _place_sum(draft_buf, "host")
    disk = _place_sum(draft_buf, "disk")
    # Each `<buf> model buffer size` record states both the bytes and their
    # placement. Keep the GGUF file total, but do not invent cells for buffers
    # the second model's own pass did not state.
    src = "GGUF + log" if dev or host or disk else "GGUF"
    row = _fmt_row(second, len(draft_tensors) or None, _gib(draft_bytes),
                   _mib(dev) if dev else None, _mib(host) if host else None,
                   _mib(disk) if disk else None, src)
    return _gib(draft_bytes), [row]


def _lora_placement(lora_buf):
    return (_place_sum(lora_buf, "device"),
            _place_sum(lora_buf, "host"),
            _place_sum(lora_buf, "disk"))


def _lora_block(facts):
    lora_bytes, lora_tensors = facts["lora_bytes"], facts["lora_tensors"]
    if not lora_bytes:
        return None
    lora_buf = facts["lora_buf"]
    # The LoRA adapter's placement is record-driven: the log's
    # `lora for 'name' -> 'device'` records name each tensor's device, and
    # the `LoRA buffer size` record states the per-device bytes. The row's
    # Source is `GGUF + log`: no derivation, no `<=` mark.
    dev, host, disk = _lora_placement(lora_buf)
    row = _fmt_row("LoRA ADAPTER", len(lora_tensors) or None, _gib(lora_bytes),
                   _mib(dev) if dev else None,
                   _mib(host) if host else None,
                   _mib(disk) if disk else None,
                   "GGUF + log")
    return _gib(lora_bytes), [row]


def _kv_quants(r):
    """The cache's K/V quants as its `size =` record spells them: a V of
    0.00 MiB is llama.cpp saying this cache holds K only - name that, don't
    print a q4_0 V that has no bytes."""
    if r["v_mib"]:
        return "%s/%s" % (r["k_quant"], r["v_quant"])
    return r["k_quant"]


def _kv_instance_name(r):
    """An instance row's name: the indexer record's own name when the log says
    which cache it created, else the cache's layers, cells and quants from its
    `size =` record. Each instance's own cell count is what the root row used to
    state once as the run's context window: the row above has no source of its
    own, and the largest of these cells IS the figure that line printed."""
    if r["indexer"]:
        return "  Indexer (%d Layers, %s: %s)" % (r["layers"], _fmt_ctx(r["cells"]),
                                                 _kv_quants(r))
    return "  %d Layers (%s: %s)" % (r["layers"], _fmt_ctx(r["cells"]), _kv_quants(r))


def _kv_src(r):
    """An instance row's Source cell: its own record. A cache whose labels name
    two columns says so - the row can sum those bytes but cannot say which
    column each one sits in, so every placement cell is a dash."""
    return "log" if r["place"] != "mixed" else "log (mixed placement)"


def _kv_sub_rows(rows):
    return [_fmt_row(_kv_instance_name(r), None, _mib(r["bytes"]),
                     _mib(r["dev"]) or None, _mib(r["host"]) or None,
                     _mib(r["disk"]) or None, _kv_src(r))
            for r in rows]


def _rot_sub_row(facts):
    rotation = facts["rotation"]
    if not rotation:
        return None
    # init_rotation buffers come from llama-kv-cache.cpp: they belong
    # to the cache, not to the recurrent state.
    rot_dev = _place_sum(rotation, "device")
    rot_host = _place_sum(rotation, "host")
    return _fmt_row("  Rotation Buffers", None, _mib(facts["rot_mib"]),
                    _mib(rot_dev) or None, _mib(rot_host) or None, None,
                    "log")


def _kv_block(facts):
    """The KV CACHE row: one instance row per cache, the parent the caches' sum.

    Each instance's bytes come from the records that state them - a buffer
    record's MiB in the column its label places, the file-backed record's in
    DISK - or from its own `size =` figure when those records state none, which
    a `0.00 MiB` record does. The parent sums the cache rows in bytes, so
    it can print a cent above or below them, and it states no Source: those are
    the children's cells. The `Rotation Buffers` row is its own line item - its
    matrices are allocated beside the cache, not by it - so a reader adding the
    printed children lands above the parent. Every figure here is record-stated,
    so no cell carries the `<=` mark and the footnote raises no item.
    """
    rows = facts["kv_rows"]
    if not rows:
        return None
    total = sum(r["bytes"] for r in rows)
    subs = _kv_sub_rows(rows)
    rot = _rot_sub_row(facts)
    if rot:
        subs.append(rot)
    parent = _fmt_row("KV CACHE", None, _mib(total),
                      _mib(sum(r["dev"] for r in rows)) or None,
                      _mib(sum(r["host"] for r in rows)) or None,
                      _mib(sum(r["disk"] for r in rows)) or None, "")
    return _mib(total), [parent] + subs


def _recur_block(facts):
    recur_mib, recur_place = facts["recur_mib"], facts["recur_place"]
    if not recur_mib:
        return None
    rs_rows = facts["rs_rows"]
    parent = _fmt_row("RECURRENT STATE", None, _mib(recur_mib),
                      _place(_mib(recur_mib), recur_place, "device"),
                      _place(_mib(recur_mib), recur_place, "host"), None,
                      # No source while the buffer rows are listed under it:
                      # they are the records, and this row sums them. Folded
                      # to one buffer, the row that stays keeps that child's
                      # source, naming the record the figure came from.
                      "")
    subs = [_fmt_row("  RS Buffer (%s)" % label, None, _mib(size),
                     _place(_mib(size), place_of(label), "device"),
                     _place(_mib(size), place_of(label), "host"), None,
                     "log")
            for label, size in rs_rows]
    # One buffer that IS the whole row: every cell of the child repeats its
    # parent's, so the row is dropped and the one fact only it carries - the
    # device the buffer sits on - moves into the parent's Source cell. Two
    # buffers, or one that does not fill its parent, stay listed as the parts
    # they are.
    parent, subs = _fold_single(subs, parent,
                                lambda c: c._replace(name=parent.name, source="log"))
    return _mib(recur_mib), [parent] + subs


def _compute_specs(facts):
    """The run's compute-buffer specs, from sched_reserve records, or the fit
    block when the pass read no reserve - the load never finished, so the run
    reserved only inside its fit trial."""
    compute_rows = facts["compute_rows"]
    specs = [(spec["name"], spec["dev"], spec["host"], "log sched_reserve")
             for spec in compute_rows]
    fit_dev, fit_host = facts["fit_compute_dev"], facts["fit_compute_host"]
    fit_unread_rows = facts["fit_unread_rows"]
    if not specs and (fit_dev is not None or fit_host is not None
                      or fit_unread_rows):
        # The fit block's `compute` column is the log's only figure for that
        # buffer. The Source cell says which of the two records the row read.
        fit_src = "log fit"
        if fit_unread_rows:
            # A row of that record a build printed in a shape the needles do
            # not read contributes no figure, so its cells stay dashes - and
            # the Source cell names how many rows went unread, which is what
            # keeps a column's dash a claim about the record rather than a
            # claim about the run. Dropping the row instead would hide a
            # parse gap as a category this run apparently never allocated.
            fit_src += " (%d %s unread)" % (fit_unread_rows,
                                            "row" if fit_unread_rows == 1
                                            else "rows")
        specs.append(("Compute Buffer", fit_dev, fit_host, fit_src))
    return specs


def _runtime_bytes(specs, nextn_mib, nextn_place, ssm_bytes, cublas_bytes):
    nextn_bytes = int(round(nextn_mib * MIB)) if nextn_mib else 0
    comp_bytes = sum(int(round(((d or 0) + (h or 0)) * MIB))
                     for _n, d, h, _s in specs) + nextn_bytes
    rt_dev = _rt_dev(specs, nextn_bytes, nextn_place, ssm_bytes, cublas_bytes)
    rt_host = _rt_host(specs, nextn_bytes, nextn_place)
    return comp_bytes, rt_dev, rt_host


def _rt_dev(specs, nextn_bytes, nextn_place, ssm_bytes, cublas_bytes):
    return sum(int(round((d or 0) * MIB)) for _n, d, _h, _s in specs) \
        + (nextn_bytes if nextn_place == "device" else 0) + ssm_bytes + cublas_bytes


def _rt_host(specs, nextn_bytes, nextn_place):
    return sum(int(round((h or 0) * MIB)) for _n, _d, h, _s in specs) \
        + (nextn_bytes if nextn_place == "host" else 0)


def _nextn_row(nextn_mib, nextn_place):
    # The hidden-state rows the draft context reads its speculative
    # tokens through: `ctx_h_nextn_dev` (inside `h_nextn_dev_alloc`,
    # src/llama-context.cpp) is its own ggml context, allocated on the
    # device that record names (the model output, `h_nextn_dev_dev =
    # model.dev_output()`) when the MTP draft-speculative impl turns device
    # rows on (`llama_set_embeddings_nextn_dev`, in
    # `common_speculative_impl_draft_mtp`, common/speculative.cpp) and released
    # with it in that impl's destructor, and it appears in no fit block column,
    # so this row's figure is the
    # record's own words and its placement that record's own label.
    # Not a maximum: the size is `n_embd_out x (n_batch + n_seq_max)`,
    # which the record already resolved, and the rows are resident for
    # the run's whole life, so no cell carries the `<=`.
    return _fmt_row("  Nextn Buffer (h_nextn)", None,
                    _mib(nextn_mib),
                    _place(_mib(nextn_mib), nextn_place, "device"),
                    _place(_mib(nextn_mib), nextn_place, "host"), None,
                    "log")


def _ssm_row(ssm_bytes):
    # Static maximum both times it appears: llama.cpp sizes one pool per
    # SSM layer and reuses it, so this row's figure is the largest that
    # pool can cost, not a measurement of what this run holds. The row
    # raises its own footnote item: the figure is arithmetic on the GGUF
    # header's ssm fields, and that item says what it sizes.
    return _fmt_row("  SSM Scratch", None, _gib(ssm_bytes), _gib(ssm_bytes),
                    None, None, "GGUF + llama.cpp code", (2, 3),
                    ((None,
                     "<=%s GiB; ssm.state_size x ssm.group_count "
                     "from the GGUF header; one SSM layer's pool, "
                     "in the shapes llama.cpp allocates"
                     % _fmt(_gib(ssm_bytes))),))


def _cublas_row(cublas_bytes, cc):
    # Same: 8 streams x 32 MiB is the most cuBLAS can hold when it
    # parallelises a matmul over its maximum stream count, not what
    # this run's kernels asked for. Its item names THIS log's own
    # `CUDA : ARCHS` figure, which is the input the size is read from.
    cublas_note = ()
    if cc:
        per_stream = 32 if cc >= 9.0 else 4
        cublas_note = ((None,
                        "%d MiB workspace x 8 streams; "
                        "%d MiB for CUDA ARCHS = %d; "
                        "8 is cuBLAS's maximum stream count"
                        % (per_stream, per_stream, int(cc * 100))),)
    return _fmt_row("  cuBLAS Workspaces", None, _gib(cublas_bytes),
                    _gib(cublas_bytes), None, None, "log + llama.cpp code",
                    (2, 3), cublas_note)


def _runtime_spec_row(name, dev, host, src):
    return _fmt_row("  %s" % name, None,
                    _mib((dev or 0) + (host or 0)) if dev or host else None,
                    _mib(dev) if dev else None,
                    _mib(host) if host else None, None, src)


def _runtime_subs(specs, nextn_mib, nextn_place, ssm_bytes, cublas_bytes, cc):
    subs = []
    for name, dev, host, src in specs:
        subs.append(_runtime_spec_row(name, dev, host, src))
    if nextn_mib:
        subs.append(_nextn_row(nextn_mib, nextn_place))
    if ssm_bytes:
        subs.append(_ssm_row(ssm_bytes))
    if cublas_bytes:
        subs.append(_cublas_row(cublas_bytes, cc))
    return subs


def _runtime_parent(total, vram, host, rt_max):
    # No source: every cell is the children's summed, and each child names
    # the record or the derivation it reads - a parent cell reading
    # `log + llama.cpp code` would name sources for a figure that is only
    # their arithmetic.
    return _fmt_row("RUNTIME", None, total, vram, host, None, "", rt_max)


def _runtime_block(facts):
    nextn_mib, nextn_place = facts["nextn_mib"], facts["nextn_place"]
    ssm_bytes, cublas_bytes = facts["ssm_bytes"], facts["cublas_bytes"]
    cc = facts["cc"]
    specs = _compute_specs(facts)
    if not (specs or nextn_mib or ssm_bytes or cublas_bytes):
        return None
    # Joined in bytes and formatted once, like the TOTAL row: the records
    # arrive in MiB and the llama.cpp-code figures in bytes, so adding their
    # GiB strings would round twice.
    comp_bytes, rt_dev, rt_host = _runtime_bytes(specs, nextn_mib, nextn_place,
                                                 ssm_bytes, cublas_bytes)
    subs = _runtime_subs(specs, nextn_mib, nextn_place, ssm_bytes, cublas_bytes, cc)
    # A column of the parent is a maximum when any child's cell in it is:
    # the fit figures are records and keep their cells bare, so in a
    # frame the parent's RAM cell stays bare while TOTAL and VRAM carry
    # the mark. `<=` on a sum is therefore a claim about its parts, not a
    # hedge on the whole row.
    parent = _runtime_parent(_gib(comp_bytes + ssm_bytes + cublas_bytes),
                             _gib(rt_dev) if rt_dev else None,
                             _gib(rt_host) if rt_host else None,
                             _mark_cols(subs))
    # The RECURRENT STATE rule: one child that IS the whole row prints as
    # the root row instead, because a parent that repeats every cell of it
    # adds a line and names no memory the child does not name. For this
    # block that takes a run with no compute-side record on the table at
    # all - no reserve, no fit fallback, no h_nextn rows - and exactly one
    # scratch row: no available log renders that, so both promoted titles
    # are pinned by test, not by a frame. Promoting it also re-spells its
    # title as a root row's: the caps are what tells the reader nothing is
    # printed under that row.
    parent, subs = _fold_single(subs, parent,
                                lambda c: c._replace(name=as_root(c.name)))
    return _gib(comp_bytes + ssm_bytes + cublas_bytes), [parent] + subs


def _sort_blocks(blocks: list, sort: str) -> None:
    """Order the blocks' rows by `sort`, in place: the root rows and
    the children under them, each parent staying first.

    A figure column ranks the rows largest first. The root rows carry the
    block's exact total bytes as their tie-break - which is why the `total`
    column prints the order the root rows have always printed, bit for bit -
    while a child carries no exact figure of its own, so rows that round
    alike keep the order they were built. Rounding a cell to two decimals is
    monotonic, so a cell never inverts two distinct totals. A dash cell keys
    below every figure and sinks to the bottom - of the root rows, and of the
    children under each parent: it claims no quantity to rank.

    `name` orders the rows alphabetically instead: the order depends on names
    alone, never on figures, so two configs' frames print the same row order
    and a diff lights up only the changed cells - figures change in place
    instead of moving blocks.
    """
    if sort == "name":
        for _g, rows in blocks:
            head, rest = rows[0], sorted(rows[1:], key=lambda r: r.name)
            rows[:] = [head] + rest
        blocks.sort(key=lambda b: b[1][0].name)
        return
    idx = SORT_COLS[sort]

    def rank(cell):
        return float(cell) if cell != "-" else float("-inf")

    for _g, rows in blocks:
        head, rest = rows[0], rows[1:]
        rest.sort(key=lambda r: rank(r.cell(idx)), reverse=True)
        rows[:] = [head] + rest
    blocks.sort(key=lambda b: (rank(b[1][0].cell(idx)), b[0]), reverse=True)


def build_rows(facts: Facts, sort: str = "vram"):
    """Build the table's rows as Row objects, without rendering to text.

    Returns (all_rows, root_rows): every row of the table (including the
    TOTAL row) and the root rows (one per block). `sort` orders the
    table's rows - the roots and the children under them - by its column,
    largest first; the default (vram) ranks by the VRAM column, `total`
    keeps the root order the table has always printed, and `name` orders
    them alphabetically. A test reads a Row's
    fields directly - name,
    count, total, vram, ram, disk, source, max_cols - without parsing the
    rendered text; build_table is the render step, and it is unchanged.
    """
    blocks = []
    for block in (_tensors_block, _moe_block, _projector_block, _draft_block,
                  _lora_block, _kv_block, _recur_block, _runtime_block):
        b = block(facts)
        if b is not None:
            blocks.append(b)
    _sort_blocks(blocks, sort)
    root_rows = [rows[0] for _g, rows in blocks]
    # The TOTAL row is the root rows summed once each, and it is always the
    # last row of all_rows, which is how the render step reaches it.
    total_row = Row("TOTAL", str(facts["tensors"]["count"]),
                    _fmt(sum(b[0] for b in blocks)),
                    _fmt(_col_sum(root_rows, 3)), _fmt(_col_sum(root_rows, 4)),
                    _fmt(_col_sum(root_rows, 5)),
                    "",
                    _mark_cols(root_rows))
    all_rows = [r for _g, rows in blocks for r in rows] + [total_row]
    return all_rows, root_rows


def build_table(facts: Facts, color: bool = True, footer: bool = False,
                show_source: bool = False, sort: str = "vram") -> str:
    """Render the budget table from the gathered facts, and return its text.

    The facts are the parsed + computed figures the table reads: the TENSORS
    categories and their sums, the KV / recurrent / MoE / projector / draft
    rows, and the fit and scratch figures.
    `sort` orders the table's rows - roots and their children - by its
    column, largest first; the default (vram) ranks by the VRAM column,
    `total` keeps the root order the table has always printed, and `name`
    orders them alphabetically. The printed table
    - header line, rows, TOTAL, and (with footer) the footnote - is
    returned as a string; this function prints nothing, so a test can feed a
    facts dict and check the rows without a log, a GGUF, or a full render.
    """
    all_rows, root_rows = build_rows(facts, sort)
    col_w = max(len(r.name) for r in all_rows)

    col_colors = _build_color_maps(all_rows, root_rows, color)

    out = []
    out.append(_source_cell(_table_format(col_w).format(
        *[label for label, _w in COLUMNS]), "Source", show_source))
    out.append(_rule(col_w, show_source))
    # Every row but the TOTAL one prints coloured, in the order it was built;
    # build_rows puts the TOTAL row last, which is how it is reached here.
    for r in all_rows[:-1]:
        out.append(_print_row(r, col_w, col_colors, show_source))

    # Total counts every root row once. Its placement columns add up only the
    # rows that name a buffer, so they can fall short of the Total column: the
    # `Buffers:` line in the header gives the log's own per-buffer totals for
    # that pass, and docs/RUNTIME-ALLOCATIONS.md works the subtraction out per
    # log, so the frame prints both figures and states no gap. It prints
    # uncoloured: a fraction of its own column would colour a row that IS that
    # column's total.
    out.append(_rule(col_w, show_source))
    out.append(_print_row(all_rows[-1], col_w, None, show_source))

    # The footnote is a list of what THIS frame shows: one item per mark a reader
    # can misread and per figure no record states, in the order the reader meets
    # them - the table's own marks left to right, then the llama.cpp-code rows in the
    # order they print, then what the table leaves out. An item for a mark this
    # frame never prints is a line the reader has to check is not about the table
    # in front of them, and the per-category prose that used to sit here restated
    # rules this module's docstring already states once.
    if footer:
        out.append("")
        out.append("How to read the table:")
        out.extend(_build_footnote(all_rows))
    return "\n".join(out)


def _cli_missing(resolved, shards):
    # Only a path named on the command line is the CLI's error to name;
    # a path the log states and this shell cannot open is a line the
    # frame prints and leaves uncounted.
    if resolved.files_src in ("args", "args + log paths"):
        return [m for m in resolved.missing if m in (shards or [])]
    return []


def _no_model_items(resolved):
    # one entry per path: the log states the same file in several records,
    # and this list is printed as-is when nothing could be located.
    missing = list(dict.fromkeys(resolved.missing))
    return missing or ["nothing named in the log"
                      if resolved.files_src == "log paths" else
                      "nothing named on the command line"]


class RenderError(Exception):
    """The render could not produce a frame: a missing log, an unlocatable
    model, or an unreadable GGUF header. The caller turns it into its own
    error line - main() prints and exits non-zero, and snapshot's in-process
    render surfaces it the same way (an in-process render has no exit code)."""


def render_frame_text(log_path: str, color: bool = True, header: bool = False,
                      footer: bool = False, source: bool = False,
                      sort: str = "vram", shards: list | None = None) -> str:
    """Scan, resolve, read, gather, and render one frame's text.

    The single source of truth for what a frame prints: main() calls this for
    the CLI's default path, and snapshot calls it in-process for its diffable
    frame, so the two can never drift. The accounting rules (root rows, fold,
    `<=` mark, TOTAL, footnote) live behind build_table; this seam only wires
    scan -> resolve -> headers -> gather -> text. Raises RenderError when the
    log is missing, the model unlocatable, or a header unreadable.
    """
    if not os.path.isfile(log_path):
        raise RenderError("log file not found: %s" % log_path)
    L = scan_log(log_path)
    resolved = resolve_ggufs(L, shards)
    cli_missing = _cli_missing(resolved, shards)
    if cli_missing:
        raise RenderError("shard file not found: %s" % ", ".join(cli_missing))
    if not resolved.model:
        raise RenderError("no model GGUF found:\n  - "
                          + "\n  - ".join(_no_model_items(resolved)))
    headers = read_headers(resolved)
    if headers.err:
        raise RenderError(headers.err)
    facts = gather_facts(L, resolved, headers)
    parts = []
    if header:
        parts.append(build_header(L, resolved, headers))
    parts.append(build_table(facts, color=color, footer=footer,
                             show_source=source, sort=sort))
    return "\n".join(parts)


def main() -> int:
    # `snapshot` is a subcommand, not a log path: dispatch before parse_args
    # and hand snapshot the tokens after it. The renderer's startup path below
    # is untouched.
    if len(sys.argv) > 1 and sys.argv[1] == "snapshot":
        # A routine snapshot run must not leave a __pycache__ beside the
        # source - the repo's bytecode-writing-off rule - so the lazy import
        # of the local module turns bytecode writing off first.
        sys.dont_write_bytecode = True
        try:
            import snapshot
        except ImportError:
            # The bare renderer is a single file (the curl pipe runs it from
            # stdin, with no checkout beside it); the subcommand needs
            # snapshot.py next to this script. Name what is missing, never a
            # raw traceback.
            return die("snapshot subcommand needs snapshot.py beside this "
                       "script - run llama_lens.py from the checkout")
        return snapshot.main(sys.argv[2:])

    args = parse_args(sys.argv[1:])
    if not args.log:
        return die("no log given (a log path is required)")
    try:
        print(render_frame_text(args.log, color=args.color == "on",
                                header=args.header == "on",
                                footer=args.footer == "on",
                                source=args.source == "on", sort=args.sort,
                                shards=args.shards))
    except RenderError as e:
        return die(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
