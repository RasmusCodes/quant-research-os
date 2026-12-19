"""The adapter interface: read a repository's own outputs and yield run manifests."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

import pandas as pd

from qros.adapters.manifest import ingest_manifest

if TYPE_CHECKING:  # pragma: no cover
    from qros.registry.core import Registry

# (manifest, folder its relative paths resolve from, in-memory return frames referenced by name)
Record = tuple[dict[str, Any], Path, dict[str, pd.DataFrame]]


class ProjectAdapter:
    name = "project"

    def __init__(self) -> None:
        # (record, reason) for source records discover() passed over, e.g. a result with no numbers;
        # `qros sync` reports them as warnings
        self.skipped: list[tuple[str, str]] = []
        # anything else about the source discover() wants reported (also warnings in `qros sync`)
        self.notices: list[str] = []

    def discover(self, root: str | Path, **options: Any) -> Iterator[Record]:  # pragma: no cover - interface
        raise NotImplementedError

    def inputs(self, root: str | Path, **options: Any) -> list[Path] | None:
        """The files whose content decides what :meth:`discover` yields, found without opening any of
        them (globs and directory listings only), or None when the adapter cannot tell.

        `qros sync` compares their sizes and modification times with its last complete pass and does
        not re-read a connection whose inputs are unchanged. Files that only feed what the content hash
        leaves out (pre-registration text, run times) need not be listed; a file that does not exist
        may be (its appearance then counts as a change).
        """
        return None

    def ingest(self, reg: "Registry", root: str | Path, *, limit: int | None = None,
               select: Callable[[dict[str, Any]], bool] | None = None, validate: bool = True,
               **options: Any) -> list[str]:
        ids = []
        for manifest, base, frames in self.discover(root, **options):
            if select is not None and not select(manifest):
                continue
            if limit is not None and len(ids) >= limit:
                break
            ids.append(ingest_manifest(reg, manifest, base_dir=base, frames=frames, validate=validate).id)
        return ids
