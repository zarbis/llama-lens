#!/usr/bin/env python3
"""snapshot - save llama_lens frames across llama-swap config reloads.

llama.cpp truncates logs/<MODEL_ID>.log on every reload, so only one
configuration's log exists at a time; a two-log diff is impossible. snapshot
renders the live log's budget frame in-process, diffs it against the latest
saved snapshot for that model, and saves the new frame (frame.txt, meta.json,
and a copy of the log) so the next compare runs against this one. Snapshots
live under snapshots/<MODEL_ID>/<timestamp>/ - gitignored, like the logs.

The renderer is llama_lens.render_frame_text, called in-process: there is no
subprocess and no --tool. The frame params are the diffable ones - header,
footer, source, and color off, sort=name - so only genuine figure changes
light up in the diff. The log default follows this repo's convention:
--log PATH, else $MONITOR_DIR/logs/<MODEL_ID>.log, else this checkout's own
logs/ (the same resolution check.py uses).

Usage:
  python3 llama_lens.py snapshot compare [MODEL_ID] [--log PATH] [--api URL]
  python3 llama_lens.py snapshot list [MODEL_ID] [--all] [--api URL]
  python3 llama_lens.py snapshot diff <MODEL_ID> <tsA> [<tsB>]

compare auto-detects the loaded model from llama-swap's API when MODEL_ID is
omitted; --api (or $MEMSNAP_API, kept for compatibility) overrides the base
URL (default :9292).
"""

import argparse
import difflib
import json
import os
import shutil
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import TypedDict
from urllib.parse import urlsplit

import llama_lens

HERE = Path(__file__).resolve().parent
# The logs directory, resolved the same way check.py resolves it: $MONITOR_DIR
# first, so the snapshot's log default agrees with the suite's log scan.
LOGS_DIR = Path(os.environ.get("MONITOR_DIR") or HERE) / "logs"
SNAPSHOTS_DIR = HERE / "snapshots"
# llama-swap's OpenAI-compatible model list; the loaded model is the one whose
# status.value is "loaded". Port defaults to this setup's -listen :9292 and can
# be overridden with --api or MEMSNAP_API (kept for compatibility).
DEFAULT_API = "http://127.0.0.1:9292"
API_MODELS_PATH = "/v1/models"


# The render params that make two frames diffable, passed to
# llama_lens.render_frame_text: header, footer, source, and color off (the
# header names the log's own size/mtime, the footnote and each row's provenance
# are noise across configs, and color wraps diff lines in ANSI) and sort=name,
# which orders rows alphabetically so the order depends on names alone, never
# on figures - only genuine figure changes light up. Stated in full, so a saved
# frame re-renders identically whatever the renderer's own defaults become.
class _RenderParams(TypedDict):
    color: bool
    header: bool
    footer: bool
    source: bool
    sort: str


RENDER_PARAMS: _RenderParams = {"color": False, "header": False, "footer": False,
                                "source": False, "sort": "name"}
# The CLI invocation that reproduces a saved frame, recorded in meta.json.
RENDER_CLI = ["llama_lens.py", "--header", "off", "--footer", "off",
              "--color", "off", "--source", "off", "--sort", "name"]


class RenderError(Exception):
    """The render could not produce a frame: a missing log, an unlocatable
    model, or an unreadable header. The message carries llama_lens's own."""


class DetectError(Exception):
    """Auto-detection of the loaded model failed (API unreachable, none or
    several models loaded)."""


def _http_url_ok(url: str) -> bool:
    """True when the URL names a host and uses http or https."""
    parts = urlsplit(url)
    return parts.scheme in ("http", "https") and bool(parts.hostname)


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """urllib's default handler follows a redirect to any scheme it can open -
    ``ftp:`` included - so a scheme-checked initial URL alone does not make the
    whole request http(s)-only.  Re-check every hop instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _http_url_ok(newurl):
            raise ValueError("redirected URL must use http or https and name a host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def http_get_json(url: str, timeout: int = 5):
    """GET an HTTP(S) URL and parse its JSON body.

    The API override is user input, so do not let urllib open ``file:`` or a
    custom scheme while resolving a model id: the initial URL is checked here,
    and redirects are re-checked hop by hop.  Keeping the checks here protects
    every caller, including direct uses of this helper.
    """
    if not _http_url_ok(url):
        raise ValueError("API URL must use http or https and name a host")
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    opener = urllib.request.build_opener(_SafeRedirect())
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def loaded_model_ids(data: list) -> list:
    """The ids whose status.value is "loaded", from /v1/models' data list."""
    return [m.get("id") for m in data
            if (m.get("status") or {}).get("value") == "loaded"]


def detect_loaded_model(api_base: str) -> str:
    """The MODEL_ID llama-swap reports as loaded. Raises DetectError when the
    API is unreachable or when zero or several models are loaded - in the
    several case the caller must name the model explicitly."""
    url = api_base.rstrip("/") + API_MODELS_PATH
    try:
        data = http_get_json(url).get("data", [])
    except Exception as e:
        raise DetectError("cannot reach llama-swap at %s: %s" % (url, e))
    ids = loaded_model_ids(data)
    if len(ids) == 1:
        return ids[0]
    if not ids:
        raise DetectError("no model is loaded at %s" % api_base)
    raise DetectError("several models loaded (%s); pass MODEL_ID explicitly"
                      % ", ".join(ids))


def _resolve_model(args) -> str:
    """The model id to act on: the given MODEL_ID, or - when omitted - the
    loaded model detected from llama-swap's API. Raises DetectError when
    detection fails."""
    if args.model is not None:
        return args.model
    api = args.api or os.environ.get("MEMSNAP_API") or DEFAULT_API
    return detect_loaded_model(api)


def die(msg: str) -> int:
    """Print one error line and exit non-zero."""
    print("error: %s" % msg, file=sys.stderr)
    return 1


RED = "\033[31m"
GREEN = "\033[32m"
RESET = "\033[0m"


def diff_uses_color() -> bool:
    """Color the diff when stdout is a terminal and NO_COLOR is unset."""
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def colorize_diff(lines: list) -> list:
    """Wrap changed lines in ANSI color: removed red, added green. Context,
    hunk headers, and the file labels stay plain."""
    if not diff_uses_color():
        return lines
    out = []
    for ln in lines:
        if ln.startswith("-") and not ln.startswith("---"):
            out.append(RED + ln + RESET)
        elif ln.startswith("+") and not ln.startswith("+++"):
            out.append(GREEN + ln + RESET)
        else:
            out.append(ln)
    return out


def model_dir(model: str) -> Path:
    """The snapshot directory for one model."""
    return SNAPSHOTS_DIR / model


def timestamps(model: str) -> list:
    """Saved snapshot timestamps for a model, oldest first (names sort
    chronologically: YYYYMMDD-HHMMSS)."""
    d = model_dir(model)
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_dir())


def latest(model: str):
    """The newest snapshot timestamp for a model, or None when none saved."""
    ts = timestamps(model)
    return ts[-1] if ts else None


def new_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def reserve_timestamp(model: str) -> str:
    """A timestamp dir name for a new snapshot, suffixed when one already
    exists (two compares inside the same second)."""
    ts = new_timestamp()
    name = ts
    n = 2
    while (model_dir(model) / name).exists():
        name = "%s-%d" % (ts, n)
        n += 1
    return name


def render_frame(log: Path) -> str:
    """Render the log's frame in-process via llama_lens.render_frame_text with
    the diffable params. Raises RenderError carrying llama_lens's own message
    when the render fails - a missing log, a mid-reload truncation, or an
    unlocatable model."""
    try:
        return llama_lens.render_frame_text(str(log), **RENDER_PARAMS)
    except llama_lens.RenderError as e:
        raise RenderError(str(e))


def save_snapshot(model: str, ts: str, frame_text: str, log_path: Path) -> Path:
    """Write one snapshot dir: frame.txt, meta.json, and a copy of the log.
    The log copy is what makes an old snapshot re-renderable if the renderer's
    accounting improves later. meta.json's render field records the CLI
    invocation that reproduces this frame."""
    d = model_dir(model) / ts
    d.mkdir(parents=True, exist_ok=True)
    (d / "frame.txt").write_text(frame_text)
    st = log_path.stat()
    meta = {
        "model": model,
        "timestamp": ts,
        "log": {
            "path": str(log_path),
            "size": st.st_size,
            "mtime": datetime.fromtimestamp(st.st_mtime).strftime(
                "%Y-%m-%d %H:%M:%S"),
        },
        "render": RENDER_CLI + [str(log_path)],
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.copy2(log_path, d / log_path.name)
    return d


def frame_diff(prev_text: str, live_text: str,
               label_prev: str, label_live: str) -> list:
    """Unified diff lines of prev vs live, labeled; empty when the frames are
    equal. Context is unlimited (like `diff -U 99999`), so the whole table
    prints as one hunk - unchanged rows as context, changed rows as -/+ -
    rather than a few lines around each change. lineterm="" so the caller
    joins them."""
    prev_lines, live_lines = prev_text.splitlines(), live_text.splitlines()
    return list(difflib.unified_diff(
        prev_lines, live_lines, fromfile=label_prev, tofile=label_live,
        n=max(len(prev_lines), len(live_lines)), lineterm=""))


def cmd_compare(args) -> int:
    """Render the live log, diff against the latest snapshot, save the new
    frame. One command per config reload. When MODEL_ID is omitted, the loaded
    model is auto-detected from llama-swap's API."""
    model = args.model
    if model is None:
        try:
            model = _resolve_model(args)
        except DetectError as e:
            return die(str(e))
    log = Path(args.log) if args.log else LOGS_DIR / ("%s.log" % model)
    if not log.is_file():
        return die("log file not found: %s" % log)
    try:
        frame = render_frame(log)
    except RenderError as e:
        return die(str(e))

    ts = reserve_timestamp(model)
    prev = latest(model)
    if prev is not None:
        prev_frame_path = model_dir(model) / prev / "frame.txt"
        if not prev_frame_path.is_file():
            return die("snapshot frame missing: %s" % prev_frame_path)
        diff = frame_diff(prev_frame_path.read_text(), frame,
                          "snapshots/%s/%s/frame.txt" % (model, prev),
                          "snapshots/%s/%s/frame.txt" % (model, ts))
        if diff:
            print("\n".join(colorize_diff(diff)))
            print("changed since %s" % prev)
        else:
            print("no change since %s" % prev)
    else:
        print("first snapshot for %s - nothing to compare against" % model)
        print(frame)
    save_snapshot(model, ts, frame, log)
    print("saved snapshots/%s/%s" % (model, ts))
    return 0


def _snapshot_lines(model: str) -> list:
    """The 'ts  log <size> bytes, mtime <mtime>' lines for a model's saved
    snapshots, oldest first; a missing meta.json leaves the fingerprint as ?."""
    lines = []
    for t in timestamps(model):
        size, mtime = "?", "?"
        meta_path = model_dir(model) / t / "meta.json"
        if meta_path.is_file():
            try:
                lg = json.loads(meta_path.read_text()).get("log", {})
                size = lg.get("size", "?")
                mtime = lg.get("mtime", "?")
            except (json.JSONDecodeError, OSError):
                pass
        lines.append("%s  log %s bytes, mtime %s" % (t, size, mtime))
    return lines


def _list_all_snapshots():
    """Print every model's saved snapshots, or the empty-state message."""
    models = (sorted(p.name for p in SNAPSHOTS_DIR.iterdir() if p.is_dir())
              if SNAPSHOTS_DIR.is_dir() else [])
    if not models:
        print("no snapshots")
        return
    for model in models:
        print(model)
        for line in _snapshot_lines(model):
            print("  " + line)


def cmd_list(args) -> int:
    """List saved snapshots. --all lists every model's snapshots; otherwise
    the given MODEL_ID, or - when omitted - the loaded model detected from
    llama-swap's API."""
    if args.all:
        _list_all_snapshots()
        return 0
    try:
        model = _resolve_model(args)
    except DetectError as e:
        return die(str(e))
    lines = _snapshot_lines(model)
    if not lines:
        print("no snapshots for %s" % model)
        return 0
    for ln in lines:
        print(ln)
    return 0


def cmd_diff(args) -> int:
    """Diff two saved snapshots of a model; ts_b defaults to the latest."""
    model = args.model
    ts_b = args.ts_b or latest(model)
    if ts_b is None:
        return die("no snapshots for %s" % model)
    for ts in (args.ts_a, ts_b):
        if not (model_dir(model) / ts / "frame.txt").is_file():
            return die("snapshot not found: snapshots/%s/%s" % (model, ts))
    diff = frame_diff(
        (model_dir(model) / args.ts_a / "frame.txt").read_text(),
        (model_dir(model) / ts_b / "frame.txt").read_text(),
        "snapshots/%s/%s/frame.txt" % (model, args.ts_a),
        "snapshots/%s/%s/frame.txt" % (model, ts_b))
    if diff:
        print("\n".join(colorize_diff(diff)))
    else:
        print("no change between %s and %s" % (args.ts_a, ts_b))
    return 0


def parse_args(argv: list) -> "argparse.Namespace":
    parser = argparse.ArgumentParser(
        description="Snapshot llama_lens frames across llama-swap config "
                    "reloads and diff them.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "compare",
        help="render the live log, diff against the latest snapshot, and "
             "save the new frame")
    p.add_argument("model", nargs="?",
                     help="llama-swap MODEL_ID (logs/<MODEL_ID>.log); omitted "
                          "to auto-detect the loaded model from the API")
    p.add_argument("--log", help="log path (default: logs/<MODEL_ID>.log)")
    p.add_argument("--api",
                     help="llama-swap base URL (default: %s, or $MEMSNAP_API)"
                          % DEFAULT_API)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("list", help="list saved snapshots")
    p.add_argument("model", nargs="?",
                     help="llama-swap MODEL_ID; omitted to list the loaded model")
    p.add_argument("--all", action="store_true",
                     help="list snapshots for every model")
    p.add_argument("--api",
                     help="llama-swap base URL (default: %s, or $MEMSNAP_API)"
                          % DEFAULT_API)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("diff", help="diff two saved snapshots of a model")
    p.add_argument("model", help="llama-swap MODEL_ID")
    p.add_argument("ts_a", help="snapshot timestamp (YYYYMMDD-HHMMSS)")
    p.add_argument("ts_b", nargs="?",
                     help="second timestamp (default: the latest)")
    p.set_defaults(func=cmd_diff)

    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
