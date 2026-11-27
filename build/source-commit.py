#!/usr/bin/env python3
"""Print the checked-out repository's full commit, or nothing without a repository."""

import re
import subprocess
from pathlib import Path


def source_commit(root: Path) -> str:
    def git(*args: str) -> str:
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True, text=True, check=True,
            )
            return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    top = git("rev-parse", "--show-toplevel")
    if not top or Path(top).resolve() != root.resolve():
        return ""
    commit = git("rev-parse", "--verify", "HEAD^{commit}")
    return commit if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit) else ""


if __name__ == "__main__":
    print(source_commit(Path(__file__).resolve().parent.parent))
