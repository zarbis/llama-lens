"""Shared runner for the repository's plain-assert test suites.

Each suite keeps its own tests and calls ``run_suite(globals())`` from its
``__main__`` block.  The runner intentionally preserves the labelled output
used by ``check.py`` and by developers reading a failing suite directly.
"""
import time
import traceback


class Skip(Exception):
    """A test whose source is missing; the runner prints its SKIP line."""


def _run_one(name, namespace):
    """Run one test and return its status, elapsed time, and detail."""
    started = time.perf_counter()
    try:
        namespace[name]()
    except Skip as why:
        return "SKIP", time.perf_counter() - started, why
    except Exception as exc:
        traceback.print_exc()
        return "FAIL", time.perf_counter() - started, exc
    return "OK", time.perf_counter() - started, None


def run_suite(namespace):
    """Run every ``test_*`` callable in *namespace* and report the result."""
    names = [n for n in list(namespace)
             if n.startswith("test_") and callable(namespace[n])]
    width = max(len(n) for n in names)
    failed = []
    skipped = 0
    total_time = 0.0
    for name in names:
        status, elapsed, detail = _run_one(name, namespace)
        total_time += elapsed
        if status == "SKIP":
            skipped += 1
            print("%-*s: %-4s %5.2fs  (%s)" % (width, name, status, elapsed, detail))
        elif status == "FAIL":
            failed.append(name)
            print("%-*s: %-4s %5.2fs  (%s: %s)"
                  % (width, name, status, elapsed, type(detail).__name__, detail))
        else:
            print("%-*s: %-4s %5.2fs" % (width, name, status, elapsed))
    if failed:
        print("FAIL (%d of %d tests): %s  %5.2fs" % (len(failed), len(names),
                                                      ", ".join(failed), total_time))
        raise SystemExit(1)
    print("OK  (%d tests%s)  %5.2fs" % (len(names),
                                       "" if not skipped else ", %d skipped" % skipped,
                                       total_time))
