"""
Pre-push safety check.

Fails loudly if anything git is about to commit could expose the confidential
traffic measurements. Run this before every push.

    python check_before_push.py
"""
import os
import re
import subprocess
import sys

# file paths that must never be tracked
FORBIDDEN = [
    (re.compile(r"(^|/)data\.csv$"), "raw traffic measurements"),
    (re.compile(r"\.npz$"), "prediction dump — contains y_true_level (raw traffic)"),
    (re.compile(r"\.(pt|pth|ckpt|pkl|joblib)$"), "model checkpoint"),
]

# Column names that carry per-timestamp traffic LEVELS (not error metrics).
# Matched as whole column names, case-insensitively — never as substrings, so a
# categorical label column such as `Traffic` ("Input"/"Output") does not trip.
RAW_LEVEL_COLS = {
    "y_true", "y_true_level", "ytrue", "true_level", "y_level",
    "plain_level", "risk_level", "level", "base",
    "maximum value", "max value", "maximum_value",
    "avg value", "average value", "minimum value",
}
# whole-name patterns for the same idea (e.g. anything ending in `_level`)
RAW_LEVEL_RE = re.compile(r"^(.+_)?(level|levels)$|^y_true(_.*)?$", re.I)


def _columns(header_line):
    """Split a CSV header into normalized column names."""
    return [c.strip().strip('"').strip("'").lower()
            for c in header_line.rstrip("\r\n").split(",")]


def _raw_level_columns(cols):
    return [c for c in cols
            if c in RAW_LEVEL_COLS or RAW_LEVEL_RE.match(c)]


def tracked_files():
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("not a git repository (or git unavailable)")
    return [f for f in out.stdout.splitlines() if f]


def staged_files():
    out = subprocess.run(["git", "diff", "--cached", "--name-only"],
                         capture_output=True, text=True)
    return [f for f in out.stdout.splitlines() if f]


def main():
    files = sorted(set(tracked_files()) | set(staged_files()))
    if not files:
        print("nothing tracked or staged yet — run `git add -A` first")
        return 0

    problems = []
    for f in files:
        for pat, why in FORBIDDEN:
            if pat.search(f):
                problems.append((f, why))

    # any CSV whose header carries a raw per-timestamp traffic level column
    for f in files:
        if not f.lower().endswith(".csv") or not os.path.exists(f):
            continue
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                header = fh.readline()
        except OSError:
            continue
        hit = _raw_level_columns(_columns(header))
        if hit:
            problems.append((f, f"CSV header carries raw level column(s) {hit}"))

    print(f"checked {len(files)} tracked/staged files")
    if problems:
        print("\n  BLOCKED — do not push:\n")
        for f, why in problems:
            print(f"   {f}\n      -> {why}")
        print("\n  remove with:  git rm --cached <file>")
        return 1

    n_csv = sum(f.lower().endswith(".csv") for f in files)
    n_fig = sum(f.lower().endswith((".pdf", ".png")) for f in files)
    print(f"  OK — no confidential file is tracked "
          f"({n_csv} CSV, {n_fig} figure files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
