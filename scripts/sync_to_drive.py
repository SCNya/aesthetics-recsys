#!/usr/bin/env python3
"""Prepare and describe a Drive sync of the Aesthetics recsys project.

This script does not talk to Google Drive (no credentials on the machine).
It rebuilds reusable cache archives and writes scripts/drive_manifest.json
so a later upload can replace the same Drive files instead of creating
duplicates.

Archives use paths relative to the project root, e.g.
raw/unofficial_collect/matches.parquet. restore_caches.py unpacks them
into that layout.

Usage:
  python scripts/sync_to_drive.py --pack
  python scripts/sync_to_drive.py --pack --write-manifest

After each collection batch: run --pack, then upload/replace the files
listed as "upload" in the manifest. Replacement rule for the Grok Bot /
Drive MCP: if a file already has drive_file_id, trash that id (Drive
trash, not permanent delete) and upload the new bytes into the same
parent folder under the same name, then store the new id in the
manifest. UploadFile always creates a new Drive file, so skipping the
trash step leaves duplicates.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

MSK = timezone(timedelta(hours=3), name="Europe/Moscow")

ARCHIVE_SPECS = (
    {
        "key": "unofficial_collect_zip",
        "source": "dataset/raw/unofficial_collect",
        "arc_prefix": "raw/unofficial_collect",
        "zip_name": "unofficial_collect.zip",
        "drive_path": "Aesthetics recsys/dataset/raw/unofficial_collect.zip",
        "parent_key": "raw",
    },
    {
        "key": "api_cache_zip",
        "source": "dataset/raw/api_cache",
        "arc_prefix": "raw/api_cache",
        "zip_name": "api_cache.zip",
        "drive_path": "Aesthetics recsys/dataset/raw/api_cache.zip",
        "parent_key": "raw",
    },
    {
        "key": "klemin_resolve_zip",
        "source": "dataset/raw/ext_datasets/klemin_resolve",
        "arc_prefix": "raw/ext_datasets/klemin_resolve",
        "zip_name": "klemin_resolve.zip",
        "drive_path": "Aesthetics recsys/dataset/raw/klemin_resolve.zip",
        "parent_key": "raw",
    },
    {
        "key": "critics_collect_zip",
        "sources": (
            {"source": "dataset/raw/critics_collect", "arc_prefix": "raw/critics_collect"},
            {"source": "dataset/raw/critics", "arc_prefix": "raw/critics"},
        ),
        "zip_name": "critics_collect.zip",
        "drive_path": "Aesthetics recsys/dataset/raw/critics_collect.zip",
        "parent_key": "raw",
    },
)

# Clean browsable copies (also contained in the unofficial_collect / klemin zips).
CLEAN_FILES = {
    "kion": [
        "dataset/kion/interactions.parquet",
        "dataset/kion/items.parquet",
        "dataset/kion/users.parquet",
        "dataset/kion/item_matching_key.parquet",
        "dataset/kion/worklist.csv",
        "dataset/kion/worklist.meta.json",
        "dataset/kion/KION_README.md",
    ],
    "kinopoisk": [
        "dataset/raw/unofficial_collect/reviews_full.parquet",
        "dataset/raw/unofficial_collect/reviews_metadata.parquet",
        "dataset/raw/unofficial_collect/reviews_metadata.csv",
        "dataset/raw/unofficial_collect/texts_sample.parquet",
        "dataset/raw/unofficial_collect/texts_sample.csv",
        "dataset/raw/unofficial_collect/author_pairs.parquet",
        "dataset/raw/unofficial_collect/author_pairs.csv",
        "dataset/raw/unofficial_collect/matches.parquet",
        "dataset/raw/unofficial_collect/matches.csv",
        "dataset/raw/unofficial_collect/audit.json",
        "dataset/raw/unofficial_collect/build_summary.json",
        "dataset/raw/unofficial_collect/author_diagnostics.json",
        "dataset/raw/unofficial_collect/canonical_kp_map.parquet",
        "dataset/raw/unofficial_collect/canonical_kp_map.csv",
        "dataset/raw/unofficial_collect/reviews_text.parquet",
    ],
    "klemin_match": [
        "dataset/raw/ext_datasets/klemin_resolve/klemin_kion_films.parquet",
        "dataset/raw/ext_datasets/klemin_resolve/klemin_kion_films.csv",
        "dataset/raw/ext_datasets/klemin_resolve/klemin_kion_matches.parquet",
        "dataset/raw/ext_datasets/klemin_resolve/klemin_kion_matches.csv",
        "dataset/raw/ext_datasets/klemin_resolve/klemin_index.parquet",
        "dataset/raw/ext_datasets/klemin_resolve/summary.json",
        "dataset/raw/ext_datasets/klemin_resolve/selection.json",
        "dataset/raw/ext_datasets/klemin_resolve/state.json",
    ],
    "notes": [
        "notes/api_probe_report.md",
        "notes/collection_time_scenarios.md",
        "notes/critic_sources.md",
        "notes/ru_review_datasets.md",
    ],
    "critics": [
        "dataset/raw/critics_collect/critic_reviews.parquet",
        "dataset/raw/critics_collect/critic_reviews.csv",
        "dataset/raw/critics_collect/candidates.parquet",
        "dataset/raw/critics_collect/build_summary.json",
        "dataset/raw/critics_collect/index/summary.json",
        "dataset/raw/critics_collect/match/progress.json",
        "dataset/raw/critics_collect/fetch/progress.json",
        "dataset/raw/critics_collect/README.md",
        "dataset/raw/critics_collect/review_queue.csv",
        "dataset/raw/critics_collect/manual_decisions.csv",
    ],
}

SCRIPT_FILES = [
    "scripts/kp_unofficial_collect.py",
    "scripts/test_kp_unofficial_collect.py",
    "scripts/klemin_resolve_match.py",
    "scripts/critics_collect.py",
    "scripts/test_critics_collect.py",
    "scripts/kion_titles.py",
    "scripts/test_kion_titles.py",
    "scripts/restore_caches.py",
    "scripts/sync_to_drive.py",
    "scripts/drive_manifest.json",
    "scripts/requirements.txt",
    "scripts/colab_snippet.py",
    "scripts/collect_utils.py",
    "scripts/site_policy.py",
    "scripts/test_http_client.py",
    "scripts/kp_collect/__init__.py",
    "scripts/kp_collect/worklist.py",
    "scripts/kp_collect/build_io.py",
    "kp_client.py",
    "pk_client.py",
    "http_client.py",
]

NEVER_UPLOAD = [
    ".kp_token",
    "venv/",
    "__pycache__/",
    "quota_state.json",
    "quota_state_poiskkino.json",
    "dataset/raw/ext_datasets/klemin/",
    "dataset/raw/ext_datasets/brfrd_ipa/",
    "data/blinoff/",
    "dataset/raw/poiskkino_cache/",
    "dataset/raw/kinopoisk.jsonl",
]


def msk_now() -> str:
    return datetime.now(MSK).isoformat(timespec="seconds")


def resolve_root(cli_root: Path | None) -> Path:
    if cli_root is not None:
        return cli_root.expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def pack_archive(pairs: list[tuple[Path, str]], dest: Path) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    n = 0
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc_prefix in pairs:
            if not src.is_dir():
                raise SystemExit(f"cache source not found: {src}")
            for path in sorted(src.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(src).as_posix()
                    zf.write(path, arcname=f"{arc_prefix}/{rel}")
                    n += 1
    tmp.replace(dest)
    return {"files": n, "bytes": dest.stat().st_size, "path": str(dest)}


CRITICS_DRIVE_NAMES = {
    "dataset/raw/critics_collect/index/summary.json": "index_summary.json",
    "dataset/raw/critics_collect/match/progress.json": "match_progress.json",
    "dataset/raw/critics_collect/fetch/progress.json": "fetch_progress.json",
}


def drive_name_for_clean(local_rel: str, folder: str) -> str:
    if folder == "kion" and local_rel.endswith("KION_README.md"):
        return "KION_README.md"
    if folder == "critics" and local_rel in CRITICS_DRIVE_NAMES:
        return CRITICS_DRIVE_NAMES[local_rel]
    return Path(local_rel).name


def build_file_entries(root: Path, zip_dir: Path, prev: dict) -> list[dict]:
    prev_by_key = {}
    for item in prev.get("files") or []:
        key = item.get("key") or item.get("drive_path")
        if key:
            prev_by_key[key] = item

    files = []

    def remember(key: str, local: Path, drive_path: str, parent_key: str, role: str) -> None:
        old = prev_by_key.get(key) or prev_by_key.get(drive_path) or {}
        entry = {
            "key": key,
            "local_path": str(local.relative_to(root)) if root in local.parents or local == root else str(local),
            "abs_path": str(local),
            "drive_path": drive_path,
            "parent_key": parent_key,
            "role": role,
            "exists": local.is_file(),
            "bytes": local.stat().st_size if local.is_file() else 0,
            "drive_file_id": old.get("drive_file_id"),
            "drive_web_view": old.get("drive_web_view"),
        }
        files.append(entry)

    for rel in SCRIPT_FILES:
        src = root / rel
        # Root clients (kp_client.py, pk_client.py, http_client.py) live at the
        # project root locally and on Drive under scripts/. Package modules
        # keep their scripts/kp_collect/... path so names do not collide.
        if rel.startswith("scripts/"):
            drive_rel = rel
            key_name = rel[len("scripts/"):]
        else:
            drive_rel = f"scripts/{Path(rel).name}"
            key_name = Path(rel).name
        remember(
            f"script:{key_name}",
            src if src.is_file() else root / "scripts" / Path(rel).name,
            f"Aesthetics recsys/{drive_rel}",
            "scripts",
            "script",
        )

    remember(
        "dataset_readme",
        root / "drive_sync" / "DATASET_README.md",
        "Aesthetics recsys/dataset/README.md",
        "dataset",
        "readme",
    )
    remember(
        "author_hash_salt",
        root / "drive_sync" / "salt" / "author_hash_salt.txt",
        "Aesthetics recsys/dataset/author_hash_salt.txt",
        "dataset",
        "salt",
    )

    for folder, rels in CLEAN_FILES.items():
        for rel in rels:
            src = root / rel
            name = drive_name_for_clean(rel, folder)
            remember(
                f"{folder}:{name}",
                src,
                f"Aesthetics recsys/dataset/{folder}/{name}",
                folder,
                "dataset",
            )

    for spec in ARCHIVE_SPECS:
        remember(
            spec["key"],
            zip_dir / spec["zip_name"],
            spec["drive_path"],
            spec["parent_key"],
            "cache_zip",
        )
    return files


def pack_all(root: Path, zip_dir: Path) -> list[dict]:
    results = []
    for spec in ARCHIVE_SPECS:
        if spec.get("sources"):
            pairs = [(root / item["source"], item["arc_prefix"]) for item in spec["sources"]]
        else:
            pairs = [(root / spec["source"], spec["arc_prefix"])]
        info = pack_archive(pairs, zip_dir / spec["zip_name"])
        info["key"] = spec["key"]
        results.append(info)
        print(f"packed {spec['zip_name']}: {info['files']} files, {info['bytes']} bytes")
    return results


def load_manifest(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, root: Path, zip_dir: Path, folders: dict, packed: list[dict] | None) -> dict:
    prev = load_manifest(path)
    folders = folders or prev.get("folders") or {}
    doc = {
        "project": "Aesthetics recsys",
        "updated_at_msk": msk_now(),
        "drive_root_name": "Aesthetics recsys",
        "drive_root_id": folders.get("root", {}).get("id") or prev.get("drive_root_id"),
        "drive_root_url": folders.get("root", {}).get("url") or prev.get("drive_root_url"),
        "folders": folders or prev.get("folders"),
        "replace_policy": (
            "UploadFile always creates a new Drive file. To refresh after a batch "
            "without duplicates: if drive_file_id is set, trash that file, upload "
            "the new bytes into the same parent folder with the same name, and "
            "write the new id back here. Do not leave two files with the same name."
        ),
        "restore": "python scripts/restore_caches.py --full --project-root <dir> --dataset-dir <downloaded>/dataset",
        "never_upload": NEVER_UPLOAD,
        "packed": packed or prev.get("packed"),
        "files": build_file_entries(root, zip_dir, prev),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return doc


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("Usage:")[0].strip())
    p.add_argument("--root", type=Path, default=None, help="project root (default: parent of this script)")
    p.add_argument("--zip-dir", type=Path, default=None, help="where to write cache zips (default: <root>/drive_sync/zips)")
    p.add_argument("--manifest", type=Path, default=None, help="manifest path (default: <root>/scripts/drive_manifest.json)")
    p.add_argument("--pack", action="store_true", help="rebuild cache zip archives")
    p.add_argument("--write-manifest", action="store_true", help="rewrite drive_manifest.json")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = resolve_root(args.root)
    zip_dir = (args.zip_dir or (root / "drive_sync" / "zips")).resolve()
    manifest_path = (args.manifest or (root / "scripts" / "drive_manifest.json")).resolve()
    packed = None
    if args.pack:
        packed = pack_all(root, zip_dir)
    if args.write_manifest or args.pack:
        doc = write_manifest(manifest_path, root, zip_dir, {}, packed)
        missing = [f["drive_path"] for f in doc["files"] if not f["exists"]]
        print(f"manifest written: {manifest_path}")
        print(f"entries: {len(doc['files'])}")
        if missing:
            print("missing local files:")
            for m in missing:
                print(f"  {m}")
        ready = [f for f in doc["files"] if f["exists"]]
        print(f"ready to upload or replace: {len(ready)} files")
        return 0
    print("nothing to do; pass --pack and/or --write-manifest")
    return 1


if __name__ == "__main__":
    sys.exit(main())
