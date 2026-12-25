#!/usr/bin/env python3
"""check.py - this project's one check command.

A change here is done when a fixed set of steps passes, and that set used to be
prose in AGENTS.md, so each run re-derived it and each typo in it cost a cycle.
This script IS the set:

  suite     test_llama_lens.py, run as its own `__main__` (it prints one line
            per test - OK, SKIP with the reason, FAIL - and its own `OK  (N
            tests)` line is echoed here);
  compile   every module of this project compiled from source. Nothing is
            written, so no `__pycache__` lands in the directory being checked;
  lint      ruff over the same modules, its rules from this directory's
            ruff.toml. A finding is a failed step. The run passes
            `--no-cache`, so no `.ruff_cache` lands in the directory being
            checked; a missing ruff fails the step by name;
  render    every log in the logs directory through llama_lens.py.
            A render must exit 0. Its frame's `Log:` line - the file, its size,
            its mtime, and how far the scan read - says which input produced it,
            and is printed beside the step for that reason.

Run:
    python3 check.py [--logs-dir DIR] [--golden DIR]

    --logs-dir DIR    the logs to render. This project keeps none: the running
                      llama-server writes them wherever it runs. The default is
                      `$MONITOR_DIR/logs` when that variable is set, else this
                      checkout's own `logs/`.
    --golden DIR      diff every render against stored output in DIR, recorded
                      on a first run - the only writes this script makes, and
                      only under the DIR you name (scratch lives under
                      `/tmp/llama-lens/`, never in this directory). The frame's
                      `Log:`/`parsed` lines are cut from both sides before that
                      diff: they name the input, and a live log grows and is
                      truncated between runs, so moved input is not a code
                      change - a frame that matches its golden while its input
                      moved passes, and says so.
    -h, --help        this usage

One line per step, then `OK  (N steps)` or `FAIL (k of N steps): <names>`, a
failed step's output tail, and a non-zero exit.
"""
import difflib
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# The logs directory, resolved the same way the suite resolves it: $MONITOR_DIR
# first, so `--logs-dir` and the suite's log scan agree wherever the checkout
# lives.
MONITOR_DEFAULT = os.environ.get("MONITOR_DIR") or HERE

SUITES = ("test_llama_lens.py", "test_snapshot.py")
MODULES = ("llama_lens.py", "test_runner.py",
           "test_llama_lens.py", "check.py", "snapshot.py", "test_snapshot.py")
BUDGET = "llama_lens.py"
INPUT_MARKS = ("Log:", "          parsed ")  # the frame's own input fingerprint
PY = sys.executable


def run(cmd):
    """(exit code, combined output, seconds) of a child command. Bytecode
    writing is off for children: this check leaves no `__pycache__` in the
    directory it checks, as its `compile` steps already do for this process."""
    started = time.monotonic()
    proc = subprocess.run(cmd, cwd=HERE, env=dict(os.environ,
                                                  PYTHONDONTWRITEBYTECODE="1"),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return proc.returncode, proc.stdout.decode("utf-8", "replace"), \
        time.monotonic() - started


def summary(text):
    """A command's own last line: its OK line when it passed, its error when not."""
    lines = [l for l in text.splitlines() if l.strip()]
    return lines[-1].strip() if lines else "no output"


def is_input_line(line):
    """A line that names what was read, not what was computed."""
    return line.startswith(INPUT_MARKS)


def fingerprint(text):
    """The rendered frame's input fingerprint, one string: the `Log:` line and
    its `parsed` continuation. Empty when a render died before its header."""
    return " | ".join(l.strip() for l in text.splitlines() if is_input_line(l))


def frame_minus_input(text):
    """The part of a frame a golden compares: every line but the two naming the
    input, which is what lets a live log move without failing a step."""
    return "\n".join(l for l in text.splitlines() if not is_input_line(l))


def render_note(out):
    """A render's step note: its input fingerprint, or its own last line when the
    render died before printing one."""
    return fingerprint(out) or summary(out)


def run_step(steps, kind, label, cmd, note_fn=summary):
    """Run one child command and append its (kind, label, ok, note, secs, out)
    to `steps`, naming its note from `note_fn` (the command's own last line by
    default). Returns (exit code, combined output)."""
    code, out, secs = run(cmd)
    steps.append((kind, label, code == 0, note_fn(out), secs, out))
    return code, out


def compile_module(rel):
    """Compile one module's source. Returns (ok, note)."""
    path = os.path.join(HERE, rel)
    try:
        with open(path, "rb") as src_file:
            compile(src_file.read(), path, "exec")
        return True, ""
    except (SyntaxError, ValueError) as exc:
        return False, "%s (line %s)" % (getattr(exc, "msg", exc),
                                        getattr(exc, "lineno", "?"))


def golden_step(label, out, golden_dir):
    """Compare one render's frame with its stored copy under golden_dir.

    Returns (ok, note). The stored copy holds the frame without its input lines
    and, beside it, those lines in a `.input` sibling: equal frames with different
    inputs pass and name the move, because a log that grew or was truncated
    between runs is a different question from a change in this code.
    """
    safe = label.replace("/", "_").replace(" ", "-")
    frame_path = os.path.join(golden_dir, safe + ".frame")
    input_path = os.path.join(golden_dir, safe + ".input")
    lines = frame_minus_input(out).splitlines()
    marks = fingerprint(out)
    if not os.path.exists(frame_path):
        with open(frame_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        with open(input_path, "w") as f:
            f.write(marks + "\n")
        return True, "golden recorded"
    stored = open(frame_path, "rb").read().decode("utf-8", "replace").splitlines()
    old_marks = (open(input_path, "rb").read().decode("utf-8", "replace")
                 if os.path.exists(input_path) else "")
    moved = "" if marks.strip() == old_marks.strip() else " (log input moved)"
    if lines == stored:
        return True, "matches golden" + moved
    diff = [l for l in difflib.unified_diff(stored, lines, lineterm="",
                                           n=1)][2:]
    return False, "frame differs from golden: " + " ~ ".join(diff[:10])


def _parse_args(argv):
    golden_dir = None
    logs_dir = os.path.join(MONITOR_DEFAULT, "logs")
    for flag, name in (("--golden", "golden_dir"),
                       ("--logs-dir", "logs_dir")):
        if flag in argv:
            idx = argv.index(flag)
            if idx + 1 >= len(argv):
                print("error: %s needs its DIR (see --help)" % flag,
                      file=sys.stderr)
                return None, None, None
            if name == "golden_dir":
                golden_dir = argv[idx + 1]
            else:
                logs_dir = argv[idx + 1]
            del argv[idx:idx + 2]
    return golden_dir, logs_dir, argv


def _golden_dir_ok(golden_dir):
    if golden_dir is None:
        return True
    try:
        os.makedirs(golden_dir, exist_ok=True)
    except OSError as exc:
        print("error: --golden DIR unusable: %s" % exc, file=sys.stderr)
        return False
    return True


def _collect_steps(golden_dir, logs_dir):
    steps = []  # (kind, label, ok, note, secs, output)

    for suite in SUITES:
        run_step(steps, "suite", suite, [PY, suite])

    for mod in MODULES:
        started = time.monotonic()
        ok, note = compile_module(mod)
        steps.append(("compile", mod, ok, note, time.monotonic() - started, ""))

    _lint_step(steps)
    _render_steps(steps, golden_dir, logs_dir)
    return steps


def _lint_step(steps):
    # lint: ruff over the project's modules. --no-cache, so no .ruff_cache
    # lands in the directory being checked; a missing ruff fails by name.
    ruff = shutil.which("ruff")
    if ruff is None:
        steps.append(("lint", "ruff", False,
                      "no ruff on the PATH (uv tool install ruff)", 0.0, ""))
    else:
        run_step(steps, "lint", "ruff", [ruff, "check", "--no-cache"] + list(MODULES))


def _render_steps(steps, golden_dir, logs_dir):
    named = sorted(n for n in os.listdir(logs_dir) if n.endswith(".log")) \
        if os.path.isdir(logs_dir) else []
    if not named:
        # No log to render is a step that fails rather than one that passes
        # silently: this project's renders are its whole output surface.
        steps.append(("render", logs_dir, False,
                      "no .log in this directory (pass --logs-dir)", 0.0, ""))
    for name in named:
        # The header block carries the frame's input fingerprint - the `Log:`
        # and `parsed` lines this step's note and the golden's moved-detection
        # both read - so the render asks for it explicitly rather than relying
        # on the default frame, which prints no header.
        cmd = [PY, BUDGET, "--header", "on", os.path.join(logs_dir, name)]
        code, out = run_step(steps, "render", name, cmd, render_note)
        if golden_dir is not None and code == 0:
            ok, note = golden_step(name, out, golden_dir)
            steps.append(("golden", name, ok, note, 0.0, out))


def _report(steps):
    width = max(len(label) for _, label, _, _, _, _ in steps)
    failed = []
    for kind, label, ok, note, secs, out in steps:
        print("%-7s  %-*s  %-4s %5.2fs  %s"
              % (kind, width, label, "OK" if ok else "FAIL", secs, note))
        if not ok:
            failed.append(label)
            print("\n".join("         %s" % l for l in out.splitlines()[-12:]))
    if failed:
        print("FAIL (%d of %d steps): %s"
              % (len(failed), len(steps), ", ".join(failed)))
        return 1
    print("OK  (%d steps)" % len(steps))
    return 0


def main(argv):
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        return 0

    golden_dir, logs_dir, rest = _parse_args(list(argv))
    if rest is None:
        return 2
    if rest:
        print("error: unexpected argument %r (see --help)" % rest[0],
              file=sys.stderr)
        return 2
    if not _golden_dir_ok(golden_dir):
        return 2

    return _report(_collect_steps(golden_dir, logs_dir))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
