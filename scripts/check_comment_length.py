#!/usr/bin/env python3
"""Flag comment blocks over 3 lines (docs/STYLE.md §1: every comment, in
every file type, is at most 3 lines). Checks git-tracked files only."""

import re
import subprocess
import sys

PREFIX_BY_EXT = {
    ".rs": re.compile(r"^\s*(///|//!|//)"),
    ".yaml": re.compile(r"^\s*#"),
    ".yml": re.compile(r"^\s*#"),
    ".toml": re.compile(r"^\s*#"),
    ".sh": re.compile(r"^\s*#"),
    ".sql": re.compile(r"^\s*--"),
}


def runs(path: str, pattern: re.Pattern) -> list[tuple[int, int]]:
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    found = []
    start = None
    for i, line in enumerate(lines, start=1):
        if i == 1 and line.startswith("#!"):
            continue
        if pattern.match(line):
            start = i if start is None else start
        else:
            if start is not None and i - 1 - start + 1 > 3:
                found.append((start, i - 1))
            start = None
    if start is not None and len(lines) - start + 1 > 3:
        found.append((start, len(lines)))
    return found


def main() -> int:
    files = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    violations = 0
    for path in files:
        for ext, pattern in PREFIX_BY_EXT.items():
            if path.endswith(ext):
                for start, end in runs(path, pattern):
                    print(f"{path}:{start}-{end} ({end - start + 1} lines)")
                    violations += 1
                break
    if violations:
        print(f"\n{violations} comment block(s) over 3 lines.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
