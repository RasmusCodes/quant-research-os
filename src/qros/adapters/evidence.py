"""Evidence about when a source repository wrote things down, for imported runs.

qros cannot witness what happened in another repository before it was connected. What it can do is
record the source's own dated record and label it as such: the commit that first added a hypothesis
to a pre-registration document (from the document's ``git log -p``), the commit that first added a results file, or the
file's modification time when it is not under version control. Commit dates are set by whoever made
the commit, so this is evidence, not proof; the pre-registration check calls it *claimed*.
"""

from __future__ import annotations

import functools
import glob as _glob
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TOKEN = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _git(repo: str, *args: str, timeout: float = 60.0) -> str | None:
    try:
        proc = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


@functools.lru_cache(maxsize=None)
def git_toplevel(path: str) -> str | None:
    """The work tree holding ``path``: the nearest folder upwards with a ``.git`` entry (a folder, or a
    file in worktrees and submodules), as ``git rev-parse --show-toplevel`` finds it, without starting
    git. When that folder is not a usable repository, the git commands run on it fail and report nothing."""
    p = Path(os.path.abspath(path))
    for folder in (p, *p.parents):
        if os.path.exists(os.path.join(folder, ".git")):
            return str(folder)
    return None


def _relative(repo: str, path: Path) -> str:
    return Path(path).resolve().relative_to(Path(repo).resolve()).as_posix()


def _ere(token: str) -> str:
    """A POSIX extended regex matching ``token`` as a whole word (ids like H1, HT2, P5a, S1-s2)."""
    if not _TOKEN.match(token):
        raise ValueError(f"not a plain identifier: {token!r}")
    body = token.replace(".", "[.]").replace("-", "[-]")
    return f"(^|[^A-Za-z0-9_]){body}([^A-Za-z0-9_]|$)"


@functools.lru_cache(maxsize=256)
def added_lines(repo: str, rel: str) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    """Every commit that changed ``rel``, oldest first, with the lines it added: one ``git log -p`` per
    document, however many ids are looked up in it (merges show no diff, as with ``git log -G``)."""
    out = _git(repo, "log", "--reverse", "--format=%x00%H %cI", "-p", "--unified=0", "--no-color", "--no-ext-diff",
               "--", rel, timeout=180.0)
    commits = []
    for block in (out or "").split("\x00")[1:]:
        head, _, patch = block.partition("\n")
        commit, _, when = head.partition(" ")
        added, in_hunk = [], False
        for line in patch.splitlines():
            if line.startswith("@@"):
                in_hunk = True
            elif line.startswith("diff --git"):
                in_hunk = False
            elif in_hunk and line.startswith("+"):
                added.append(line[1:])
        commits.append((commit, when.strip(), tuple(added)))
    return tuple(commits)


@functools.lru_cache(maxsize=4096)
def first_commit(path: str, token: str | None = None) -> dict[str, Any] | None:
    """The earliest commit that added ``path``, or (with ``token``) a line of it mentioning ``token``
    as a whole word."""
    p = Path(path)
    repo = git_toplevel(str(p if p.is_dir() else p.parent))
    if repo is None:
        return None
    rel = _relative(repo, p)
    if token is None:
        out = _git(repo, "log", "--diff-filter=A", "--follow", "--format=%H %cI", "--", rel)
        lines = [ln.split(" ", 1) for ln in (out or "").splitlines() if ln.strip()]
        if not lines:
            return None
        commit, when = lines[-1]
        return {"kind": "git", "commit": commit, "committed_at": when.strip(), "path": rel}
    _ere(token)  # only plain identifiers
    word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])")
    for commit, when, added in added_lines(repo, rel):
        if any(word.search(line) for line in added):
            return {"kind": "git", "commit": commit, "committed_at": when, "path": rel, "token": token}
    return None


def file_time(path: str | Path, mode: str = "git") -> str | None:
    """When a results file came to exist, as UTC ISO-8601.

    ``git``: the commit that first added it (falls back to the modification time when the file is not
    tracked); ``mtime``: its modification time (the last time it was written).
    """
    p = Path(path)
    if not p.exists():
        return None
    if mode == "git":
        found = first_commit(str(p))
        if found:
            return to_utc(found["committed_at"])
    return datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds")


def to_utc(text: str) -> str:
    """ISO-8601 to UTC; a time without an offset is taken as this machine's local time."""
    dt = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.astimezone()  # local time
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def expand(root: Path, patterns: Any) -> list[Path]:
    """Files under ``root`` matching one glob or a list of globs (sorted, de-duplicated)."""
    if patterns is None:
        return []
    items = [patterns] if isinstance(patterns, str) else list(patterns)
    out: dict[str, Path] = {}
    for pat in items:
        for hit in _glob.glob(str(root / pat), recursive=True):
            hp = Path(hit)
            if hp.is_file():
                out[str(hp.resolve())] = hp
    return [out[k] for k in sorted(out)]


# ----------------------------------------------------------------------------- pre-registration text

DEFAULT_PREREG = ("PREREGISTRATION*.md", "docs/PREREGISTRATION*.md", "reports/PREREGISTRATION*.md",
                  "docs/*preregistration*.md", "reports/*preregistration*.md", "experiments/*preregistration*.md")


def _clean(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = text.replace("**", "").replace("__", "").replace("`", "").replace("|", " ")
    return re.sub(r"\s+", " ", text).strip(" -:*")


_NEXT_ID = re.compile(r"(?<![A-Za-z0-9_])[A-Z]{1,3}\d+[a-z]?\s*(?:\*\*)?\s*:")


def _read_lines(doc: Path) -> list[str]:
    try:
        return doc.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def find_hypothesis(docs: list[Path], hid: str) -> tuple[Path, str] | None:
    """Where the documents define ``hid``, with its text (Markdown stripped).

    In order of preference: a heading, bullet, bold label or table row that starts with the id (plus
    the paragraph after it); an inline definition (``... stage. H5a: vt:garch beats ...``, up to the
    next id defined the same way); any line that mentions it.
    """
    word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(hid)}(?![A-Za-z0-9_])")
    texts = [(doc, _read_lines(doc)) for doc in docs]
    for doc, lines in texts:
        for i, line in enumerate(lines):
            head = re.sub(r"^[\s#>*\-|]+", "", line).replace("**", "").replace("__", "").strip()
            if not head.startswith(hid) or not word.match(head):
                continue
            parts = [head]
            for nxt in lines[i + 1:i + 8]:
                s = nxt.strip()
                if not s or s.startswith("#") or re.match(r"^[-*|]?\s*\**[A-Z]{1,3}\d", s):
                    break
                parts.append(s)
            text = " ".join(parts)
            nxt_def = _NEXT_ID.search(text, len(hid) + 1)
            statement = _clean(text[:nxt_def.start()] if nxt_def else text)
            if len(statement) > len(hid) + 8:
                return doc, statement[:700]
    inline =re.compile(rf"(?<![A-Za-z0-9_]){re.escape(hid)}\s*(?:\*\*)?\s*:\s*")
    for doc, lines in texts:
        for i, line in enumerate(lines):
            m = inline.search(line)
            if not m:
                continue
            paragraph = [line[m.start():]]
            for nxt in lines[i + 1:i + 6]:
                if not nxt.strip() or nxt.lstrip().startswith("#"):
                    break
                paragraph.append(nxt.strip())
            text = " ".join(paragraph)
            nxt_def = _NEXT_ID.search(text, len(hid) + 1)
            statement = _clean(text[:nxt_def.start()] if nxt_def else text)
            if len(statement) > len(hid) + 8:
                return doc, statement[:700]
    for doc, lines in texts:
        for line in lines:
            if word.search(line) and len(_clean(line)) > len(hid) + 8:
                return doc, _clean(line)[:700]
    return None


def hypothesis_claim(root: Path, hid: str, docs: Any = None) -> dict[str, Any]:
    """Statement and dated evidence for a source hypothesis id, from its pre-registration documents.

    Returns ``statement`` (or None), ``registered_at_claimed`` (UTC, or None) and ``evidence``: the
    first commit that put a line mentioning the id into the document that defines it.
    """
    paths = expand(root, docs if docs is not None else DEFAULT_PREREG)
    found, token = find_hypothesis(paths, hid), hid
    parent = re.fullmatch(r"(.*\d)[a-z]", hid)
    if not found and parent:  # a sub-hypothesis (H3a) registered as part of its parent (H3)
        token = parent.group(1)
        found = find_hypothesis(paths, token)
        if found:
            found = (found[0], f"{hid} (registered as part of {token}): {found[1]}"[:700])
    if not found:
        return {"statement": None, "registered_at_claimed": None, "evidence": None}
    doc, statement = found
    try:
        ev = first_commit(str(doc), token)
    except ValueError:  # not a plain identifier: no whole-word search in the history
        ev = None
    return {"statement": statement, "registered_at_claimed": to_utc(ev["committed_at"]) if ev else None,
            "evidence": ev or {"kind": "file", "path": doc.relative_to(root).as_posix(),
                               "note": "not under version control; no dated record"}}
