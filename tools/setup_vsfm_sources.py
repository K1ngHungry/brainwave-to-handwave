"""Prepare the clean pinned teammate source required by the vsFM comparisons."""

from pathlib import Path
import subprocess

from reproduce_team_final import COMMIT, ROOT, RUN


def git(directory, *arguments, capture=False):
    return subprocess.run(["git", "-c", f"safe.directory={Path(directory).resolve().as_posix()}",
        "-C", str(directory), *arguments], check=True, text=True,
        stdout=subprocess.PIPE if capture else None).stdout


def main():
    source = RUN / "jacob-4a807df"
    if not source.exists():
        RUN.mkdir(parents=True, exist_ok=True)
        git(ROOT, "worktree", "add", "--detach", str(source), COMMIT)
    revision = git(source, "rev-parse", "HEAD", capture=True).strip()
    dirty = git(source, "status", "--porcelain", capture=True).strip()
    if revision != COMMIT or dirty:
        raise ValueError("Expected the clean pinned source; existing files were left untouched")
    print(f"Pinned teammate source ready: {source} @ {revision}")


if __name__ == "__main__":
    main()
