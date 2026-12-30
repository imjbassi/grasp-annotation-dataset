"""Upload extracted frames to Labelbox and batch them into the project.

Reads image frames from ``data/frames/`` (produced by
``scripts/extract_frames.py``), registers each as a data row in a Labelbox
dataset, then attaches them to the project as a labelling batch.

The dataset is reused by name when it already exists (rows are upserted by
``global_key``), so re-running after a partial upload or a limit change does
not create duplicate datasets. A new labelling batch is created each run.

Local image files are uploaded directly by the SDK — no public URL or cloud
bucket is required, which keeps the whole pipeline free and hardware-free.

Usage
-----
    python -m grasp_annot.upload_data                 # upload everything
    python -m grasp_annot.upload_data --limit 50      # cap for a quick test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple
from urllib.parse import quote

from .config import FRAMES_DIR, Settings
from .create_project import _find_existing_project

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _collect_frames(frames_dir: Path, limit: int | None) -> List[Path]:
    frames = sorted(
        p for p in frames_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not frames:
        raise FileNotFoundError(
            f"No frames found under {frames_dir}. Run scripts/extract_frames.py "
            "first (see README)."
        )
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive when given")
        return frames[:limit]
    return frames


def _global_key(frame: Path, frames_dir: Path = FRAMES_DIR) -> str:
    """Stable, collision-free id for a frame's path relative to ``frames_dir``.

    Percent-encode the POSIX relative path so a ``/`` in a folder name can
    never be confused with the separator, and a literal ``%`` or ``__`` in a
    file name can never collide with another nested path. Root-level frames keep
    their existing names (e.g. ``demo_clip__f000009.png`` is unchanged), so
    exports produced before this change remain comparable.
    """
    rel = frame.relative_to(frames_dir)
    return quote(rel.as_posix(), safe="")


def _build_rows(frames: List[Path], frames_dir: Path = FRAMES_DIR) -> Tuple[list, list]:
    rows = []
    global_keys = []
    seen = set()
    for frame in frames:
        gkey = _global_key(frame, frames_dir)
        if gkey in seen:  # defensive: two frames cannot share a relative path
            raise ValueError(f"duplicate global_key {gkey!r} for {frame}")
        seen.add(gkey)
        global_keys.append(gkey)
        rows.append(
            {
                "row_data": str(frame),
                "global_key": gkey,
                "media_type": "IMAGE",
            }
        )
    return rows, global_keys


def _find_existing_dataset(client, name: str):
    """Return the accessible dataset called ``name``, or None.

    Filters client-side so the helper is usable with a plain fake client in the
    offline tests; ``client.get_datasets()`` without ``where`` is supported by
    the pinned 6.x SDK.
    """
    for dataset in client.get_datasets():
        if getattr(dataset, "name", None) == name:
            return dataset
    return None


def _get_or_create_dataset(client, name: str):
    """Return ``(dataset, reused)``; reuse an existing dataset of that name."""
    dataset = _find_existing_dataset(client, name)
    if dataset is not None:
        return dataset, True
    return client.create_dataset(name=name), False


def upload(settings: Settings, limit: int | None = None, client=None) -> dict:
    if client is None:
        import labelbox as lb

        client = lb.Client(api_key=settings.api_key)

    project = _find_existing_project(client, settings.project_name)
    if project is None:
        raise RuntimeError(
            f"Project '{settings.project_name}' not found. "
            "Run `python -m grasp_annot.create_project` first."
        )

    frames = _collect_frames(FRAMES_DIR, limit)
    dataset, reused = _get_or_create_dataset(client, settings.dataset_name)
    action = "reuse" if reused else "create"
    print(
        f"[upload] {len(frames)} frames -> {action} dataset '{dataset.name}'"
    )

    # global_key = stable, human-readable id (encoded relative path). Used
    # later to correlate the COCO export back to the source frame on disk.
    rows, global_keys = _build_rows(frames, FRAMES_DIR)

    task = dataset.create_data_rows(rows)
    task.wait_till_done()
    if task.errors:
        print(f"[warn] {len(task.errors)} data rows failed to upload", file=sys.stderr)
        for err in task.errors[:5]:
            print(f"       {err}", file=sys.stderr)

    batch = project.create_batch(
        name=settings.batch_name,
        global_keys=global_keys,
        priority=5,
    )
    print(f"[batch]  '{batch.name}' -> {len(global_keys)} data rows queued for labelling")
    print(f"\nLabel them here:\n  https://app.labelbox.com/projects/{project.uid}")
    return {
        "dataset_id": dataset.uid,
        "batch_id": batch.uid,
        "count": len(global_keys),
        "reused_dataset": reused,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Max frames to upload.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    settings = Settings.from_env()
    upload(settings, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
