#!/usr/bin/env python3
"""
test_snapshot.py - offline tests for snapshot.py.

Snapshot layout, the compare/diff/list flows, the llama-swap auto-detection,
and render-failure surfacing. No network, no real llama-server, no GGUF: the
renderer is stubbed and the snapshot/log dirs are temp dirs patched onto the
module's constants.

Plain asserts, a __main__ that prints one labelled line per test, then OK.

Run:  python3 test_snapshot.py
"""

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
# Importing the module under test must not write beside it: a `__pycache__`
# next to the code being checked is what this project's read-only contract
# forbids, so the bytecode cache stays in this process.
sys.dont_write_bytecode = True
import snapshot  # noqa: E402 (must follow the dont_write_bytecode assignment)


class Skip(Exception):
    """A test whose source is missing; the runner prints its SKIP line."""


@contextlib.contextmanager
def env():
    """A temp root with snapshots/ and logs/ dirs, patched onto the module's
    constants and restored on exit. Yields (root, snapshots, logs) as Paths."""
    root = tempfile.TemporaryDirectory(prefix="snapshot-tests-")
    snaps = Path(root.name) / "snapshots"
    logs = Path(root.name) / "logs"
    logs.mkdir()
    old = (snapshot.SNAPSHOTS_DIR, snapshot.LOGS_DIR)
    snapshot.SNAPSHOTS_DIR, snapshot.LOGS_DIR = snaps, logs
    try:
        yield Path(root.name), snaps, logs
    finally:
        snapshot.SNAPSHOTS_DIR, snapshot.LOGS_DIR = old
        root.cleanup()


@contextlib.contextmanager
def patch(name, value):
    """Set one module attribute and restore it on exit."""
    original = getattr(snapshot, name)
    setattr(snapshot, name, value)
    try:
        yield
    finally:
        setattr(snapshot, name, original)


def write_log(logs, model, text="x\n"):
    p = logs / ("%s.log" % model)
    p.write_text(text)
    return p


def run_compare(model=None, log=None, api=None):
    """cmd_compare with stdout captured; return (rc, out)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = snapshot.cmd_compare(
            argparse.Namespace(model=model, log=log, api=api))
    return rc, out.getvalue()


def run_list(model=None, all=False, api=None):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = snapshot.cmd_list(
            argparse.Namespace(model=model, all=all, api=api))
    return rc, out.getvalue()


def run_diff(model, ts_a, ts_b=None):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = snapshot.cmd_diff(
            argparse.Namespace(model=model, ts_a=ts_a, ts_b=ts_b))
    return rc, out.getvalue()


# -- layout ------------------------------------------------------------------

def test_timestamps_sort_chronologically_and_latest_picks_newest():
    with env() as (_root, _snaps, _logs):
        d = snapshot.model_dir("M")
        d.mkdir(parents=True)
        for ts in ("20260102-000000", "20260101-120000", "20260101-000000"):
            (d / ts).mkdir()
        assert snapshot.timestamps("M") == [
            "20260101-000000", "20260101-120000", "20260102-000000"]
        assert snapshot.latest("M") == "20260102-000000"


def test_latest_is_none_when_no_snapshots():
    with env() as (_root, _snaps, _logs):
        assert snapshot.latest("M") is None
        assert snapshot.timestamps("M") == []


def test_reserve_timestamp_suffixes_a_collision():
    with env() as (_root, _snaps, _logs):
        with patch("new_timestamp", lambda: "20260101-000000"):
            snapshot.model_dir("M").mkdir(parents=True)
            (snapshot.model_dir("M") / "20260101-000000").mkdir()
            assert snapshot.reserve_timestamp("M") == "20260101-000000-2"


def test_save_snapshot_writes_frame_meta_and_log_copy():
    with env() as (_root, _snaps, logs):
        log = write_log(logs, "M", "logbody\n")
        d = snapshot.save_snapshot("M", "20260101-000000", "TABLE\n", log)
        assert (d / "frame.txt").read_text() == "TABLE\n"
        meta = json.loads((d / "meta.json").read_text())
        assert meta["model"] == "M"
        assert meta["timestamp"] == "20260101-000000"
        assert meta["log"]["path"] == str(log)
        assert meta["log"]["size"] == log.stat().st_size
        # the render field is the CLI invocation that reproduces this frame
        assert meta["render"][:-1] == snapshot.RENDER_CLI
        assert meta["render"][-1] == str(log)
        assert "tool" not in meta  # no --tool anymore
        # the log copy carries the same bytes under the log's own basename
        assert (d / log.name).read_text() == "logbody\n"


# -- compare -----------------------------------------------------------------

def test_compare_first_snapshot_saves_and_notes():
    with env() as (_root, _snaps, logs):
        write_log(logs, "M")
        with patch("render_frame", lambda log: "TABLE\n"):
            rc, out = run_compare("M")
        assert rc == 0
        assert "first snapshot for M" in out
        assert "TABLE" in out
        assert "saved snapshots/M/" in out
        ts = snapshot.latest("M")
        assert ts is not None
        assert (snapshot.model_dir("M") / ts / "frame.txt").read_text() == "TABLE\n"


def test_compare_diffs_against_latest_and_resaves():
    with env() as (_root, _snaps, logs):
        log = write_log(logs, "M", "logbody\n")
        snapshot.save_snapshot("M", "20260101-000000", "A\n", log)
        with patch("render_frame", lambda log: "B\n"):
            rc, out = run_compare("M")
        assert rc == 0
        assert "-A" in out
        assert "+B" in out
        assert "changed since 20260101-000000" in out
        ts = snapshot.latest("M")
        assert ts is not None
        assert ts != "20260101-000000"
        assert (snapshot.model_dir("M") / ts / "frame.txt").read_text() == "B\n"


def test_compare_empty_diff_notes_no_change():
    with env() as (_root, _snaps, logs):
        log = write_log(logs, "M")
        snapshot.save_snapshot("M", "20260101-000000", "A\n", log)
        with patch("render_frame", lambda log: "A\n"):
            rc, out = run_compare("M")
        assert rc == 0
        assert "no change since 20260101-000000" in out


def test_compare_missing_log_dies():
    with env() as (_root, _snaps, _logs):
        rc, _out = run_compare("M")
        assert rc == 1


# -- renderer failure --------------------------------------------------------

def test_render_frame_surfaces_a_missing_log():
    """render_frame calls llama_lens.render_frame_text in-process; a missing
    log raises RenderError carrying llama_lens's own message - there is no
    subprocess exit code to surface."""
    with env() as (_root, _snaps, _logs):
        try:
            snapshot.render_frame(Path("/no/such/log"))
        except snapshot.RenderError as e:
            assert "log file not found" in str(e)
        else:
            raise AssertionError("expected RenderError")


def test_compare_surfaces_render_failure():
    """A render that raises RenderError surfaces as a die with its message."""
    with env() as (_root, _snaps, logs):
        write_log(logs, "M")

        def boom(log):
            raise snapshot.RenderError("boom")

        out, err = io.StringIO(), io.StringIO()
        with patch("render_frame", boom):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = snapshot.cmd_compare(
                    argparse.Namespace(model="M", log=None, api=None))
        assert rc == 1
        assert "boom" in err.getvalue()


# -- list / diff -------------------------------------------------------------

def test_list_prints_timestamps_and_log_fingerprints():
    with env() as (_root, _snaps, logs):
        log = write_log(logs, "M", "body\n")
        snapshot.save_snapshot("M", "20260101-000000", "A\n", log)
        snapshot.save_snapshot("M", "20260102-000000", "B\n", log)
        rc, out = run_list("M")
        assert rc == 0
        assert "20260101-000000" in out
        assert "20260102-000000" in out
        assert "log 5 bytes" in out


def test_list_with_no_snapshots_notes_and_exits_zero():
    with env() as (_root, _snaps, _logs):
        rc, out = run_list("M")
        assert rc == 0
        assert "no snapshots for M" in out


def test_list_all_lists_every_model():
    with env() as (_root, _snaps, logs):
        log = write_log(logs, "M", "body\n")
        snapshot.save_snapshot("M", "20260101-000000", "A\n", log)
        snapshot.save_snapshot("N", "20260101-000000", "A\n", log)
        rc, out = run_list(all=True)
        assert rc == 0
        assert "M" in out
        assert "N" in out
        assert "20260101-000000" in out


def test_list_all_with_no_snapshots_notes():
    with env() as (_root, _snaps, _logs):
        rc, out = run_list(all=True)
        assert rc == 0
        assert "no snapshots" in out


def test_list_default_autodetects_loaded_model():
    with env() as (_root, _snaps, logs):
        log = write_log(logs, "M", "body\n")
        snapshot.save_snapshot("M", "20260101-000000", "A\n", log)
        with patch("detect_loaded_model", lambda api: "M"):
            rc, out = run_list()
        assert rc == 0
        assert "20260101-000000" in out


def test_list_autodetect_failure_dies():
    with env() as (_root, _snaps, _logs):
        def boom(api):
            raise snapshot.DetectError("no model is loaded")
        with patch("detect_loaded_model", boom):
            rc, _out = run_list()
        assert rc == 1


def test_diff_two_saved_snapshots():
    with env() as (_root, _snaps, logs):
        log = write_log(logs, "M")
        snapshot.save_snapshot("M", "20260101-000000", "A\n", log)
        snapshot.save_snapshot("M", "20260102-000000", "B\n", log)
        rc, out = run_diff("M", "20260101-000000")
        assert rc == 0
        assert "-A" in out
        assert "+B" in out


def test_diff_default_ts_b_is_latest():
    with env() as (_root, _snaps, logs):
        log = write_log(logs, "M")
        snapshot.save_snapshot("M", "20260101-000000", "A\n", log)
        snapshot.save_snapshot("M", "20260102-000000", "B\n", log)
        rc, out = run_diff("M", "20260101-000000")
        assert rc == 0
        # ts_b defaulted to the latest (20260102), so A -> B.
        assert "-A" in out
        assert "+B" in out


def test_diff_missing_snapshot_dies():
    with env() as (_root, _snaps, _logs):
        rc, _out = run_diff("M", "20260101-000000")
        assert rc == 1


def test_diff_equal_snapshots_notes_no_change():
    with env() as (_root, _snaps, logs):
        log = write_log(logs, "M")
        snapshot.save_snapshot("M", "20260101-000000", "A\n", log)
        snapshot.save_snapshot("M", "20260102-000000", "A\n", log)
        rc, out = run_diff("M", "20260101-000000")
        assert rc == 0
        assert "no change between" in out


# -- auto-detection via the llama-swap API ----------------------------------

def test_loaded_model_ids_picks_only_loaded():
    data = [
        {"id": "A", "status": {"value": "loaded"}},
        {"id": "B", "status": {"value": "unloaded"}},
        {"id": "C"},  # no status at all
    ]
    assert snapshot.loaded_model_ids(data) == ["A"]


def test_detect_single_loaded_model():
    with patch("http_get_json",
               lambda url, timeout=5: {"data": [{"id": "M",
                                                "status": {"value": "loaded"}}]}):
        assert snapshot.detect_loaded_model("http://x:1") == "M"


def test_detect_no_loaded_model_raises():
    with patch("http_get_json",
               lambda url, timeout=5: {"data": [{"id": "M",
                                                "status": {"value": "unloaded"}}]}):
        try:
            snapshot.detect_loaded_model("http://x:1")
        except snapshot.DetectError as e:
            assert "no model is loaded" in str(e)
        else:
            raise AssertionError("expected DetectError")


def test_detect_several_loaded_models_raises():
    with patch("http_get_json",
               lambda url, timeout=5: {"data": [
                   {"id": "A", "status": {"value": "loaded"}},
                   {"id": "B", "status": {"value": "loaded"}}]}):
        try:
            snapshot.detect_loaded_model("http://x:1")
        except snapshot.DetectError as e:
            assert "several models loaded" in str(e)
            assert "A" in str(e)
            assert "B" in str(e)
        else:
            raise AssertionError("expected DetectError")


def test_detect_unreachable_api_raises():
    def boom(url, timeout=5):
        raise OSError("connection refused")
    with patch("http_get_json", boom):
        try:
            snapshot.detect_loaded_model("http://x:1")
        except snapshot.DetectError as e:
            assert "cannot reach llama-swap" in str(e)
        else:
            raise AssertionError("expected DetectError")


def test_compare_auto_detects_when_model_omitted():
    with env() as (_root, _snaps, logs):
        write_log(logs, "M")
        with patch("render_frame", lambda log: "TABLE\n"):
            with patch("detect_loaded_model", lambda api: "M"):
                rc, out = run_compare()
        assert rc == 0
        assert "first snapshot for M" in out
        assert snapshot.latest("M") is not None


def test_compare_detect_failure_dies():
    with env() as (_root, _snaps, _logs):
        def boom(api):
            raise snapshot.DetectError("no model is loaded")
        with patch("detect_loaded_model", boom):
            rc, _out = run_compare()
        assert rc == 1


# -- diff / color helpers ----------------------------------------------------

def test_frame_diff_is_full_context():
    """The diff carries unlimited context (like `diff -U 99999`): unchanged
    rows at the far ends of the table appear as context, which a 3-line
    default context would drop."""
    prev = "\n".join("row%02d" % i for i in range(1, 21)) + "\n"
    live = prev.replace("row10", "row10x")
    diff = snapshot.frame_diff(prev, live, "a", "b")
    assert any(ln == " row01" for ln in diff), diff
    assert any(ln == " row20" for ln in diff), diff
    assert any(ln == "-row10" for ln in diff), diff
    assert any(ln == "+row10x" for ln in diff), diff


def test_colorize_diff_wraps_changes():
    """Removed lines go red, added green; context, the hunk header, and the
    file labels stay plain."""
    with patch("diff_uses_color", lambda: True):
        lines = ["--- a", "+++ b", "@@ -1 +1 @@", " A", "-B", "+C"]
        out = snapshot.colorize_diff(lines)
        assert out[0] == "--- a"
        assert out[1] == "+++ b"
        assert out[2] == "@@ -1 +1 @@"
        assert out[3] == " A"
        assert out[4] == snapshot.RED + "-B" + snapshot.RESET
        assert out[5] == snapshot.GREEN + "+C" + snapshot.RESET


def test_colorize_diff_off_when_not_a_tty():
    """Plain lines when color is off (the default for piped output)."""
    with patch("diff_uses_color", lambda: False):
        lines = ["-B", "+C"]
        assert snapshot.colorize_diff(lines) == lines


# -- dispatcher --------------------------------------------------------------

def test_main_dispatches_snapshot_subcommand():
    """llama_lens.main() dispatches `snapshot` to snapshot.main with the token
    dropped, so the subcommand is the first thing snapshot's argparse sees."""
    import llama_lens
    seen = {}

    def fake_main(argv):
        seen["argv"] = argv
        return 0

    old = list(sys.argv)
    sys.argv = ["llama_lens.py", "snapshot", "list", "--all"]
    try:
        with patch("main", fake_main):
            code = llama_lens.main()
    finally:
        sys.argv = old
    assert code == 0
    assert seen["argv"] == ["list", "--all"]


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
            print("%-*s: %-4s %5.2fs  (%s: %s)"
                  % (width, name, "FAIL", elapsed, type(exc).__name__, exc))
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
