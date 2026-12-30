#!/usr/bin/env python3
"""Unpack Drive cache archives into a project root so the collectors can resume.

Archives are stored under dataset/raw/*.zip and use paths relative to a
project-root raw/ folder (for example raw/unofficial_collect/matches.parquet).
This script strips that prefix and writes the working tree to dataset/raw/.

Works on Windows, macOS, and Linux. Never overwrites .kp_token.
Does not contact any API.

Usage:
  python scripts/restore_caches.py
  python scripts/restore_caches.py --project-root D:\\aesthetics\\kp --dataset-dir "D:\\Aesthetics recsys\\dataset"
  python scripts/restore_caches.py --full
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ARCHIVE_NAMES = (
    "unofficial_collect.zip",
    "api_cache.zip",
    "klemin_resolve.zip",
    "critics_collect.zip",
)


def default_script_dir() -> Path:
    return Path(__file__).resolve().parent


def infer_dataset_dir(project_root: Path) -> Path:
    candidates = [
        project_root / "dataset",
        project_root.parent / "dataset",
        project_root / "Aesthetics recsys" / "dataset",
    ]
    for c in candidates:
        raw = c / "raw"
        if raw.is_dir() and any(raw.glob("*.zip")):
            return c
    return project_root / "dataset"


def safe_members(zf: zipfile.ZipFile, dest: Path) -> list[zipfile.ZipInfo]:
    dest = dest.resolve()
    ok = []
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        if not name or name.startswith("/") or name.startswith("\\"):
            raise SystemExit(f"refusing unsafe zip path: {info.filename!r}")
        parts = Path(name).parts
        if ".." in parts:
            raise SystemExit(f"refusing unsafe zip path: {info.filename!r}")
        target = (dest / Path(*Path(name).parts)).resolve()
        try:
            target.relative_to(dest)
        except ValueError:
            raise SystemExit(f"refusing zip path that escapes project root: {info.filename!r}")
        ok.append(info)
    return ok


def extract_zip(zip_path: Path, project_root: Path) -> int:
    """Extract a cache zip into dataset/raw, stripping the leading raw/ prefix."""
    dest_root = (project_root / "dataset" / "raw").resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in safe_members(zf, project_root):
            name = info.filename.replace("\\", "/")
            if name.startswith("raw/"):
                name = name[len("raw/"):]
            if not name or name.endswith("/"):
                continue
            target = (dest_root / Path(*Path(name).parts)).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError:
                raise SystemExit(f"refusing zip path that escapes dataset/raw: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info.filename))
            written += 1
    return written


def copy_file(src: Path, dest: Path, overwrite: bool) -> str:
    if not src.is_file():
        return "missing"
    if dest.exists() and not overwrite:
        return "exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return "copied"


def setup_full(project_root: Path, dataset_dir: Path, scripts_dir: Path, overwrite: bool, force_salt: bool) -> list[str]:
    notes = []
    kion_src = dataset_dir / "kion"
    if kion_src.is_dir():
        dest = project_root / "data" / "kion"
        dest.mkdir(parents=True, exist_ok=True)
        for src in sorted(kion_src.iterdir()):
            if src.is_file():
                status = copy_file(src, dest / src.name, overwrite)
                notes.append(f"data/kion/{src.name}: {status}")
    notes_src = dataset_dir / "notes"
    if notes_src.is_dir():
        dest = project_root / "notes"
        dest.mkdir(parents=True, exist_ok=True)
        for src in sorted(notes_src.iterdir()):
            if src.is_file():
                status = copy_file(src, dest / src.name, overwrite)
                notes.append(f"notes/{src.name}: {status}")
    salt_src = dataset_dir / "author_hash_salt.txt"
    salt_dest = project_root / ".salt"
    if salt_src.is_file():
        status = copy_file(salt_src, salt_dest, overwrite or force_salt)
        notes.append(f".salt: {status}")
        try:
            salt_dest.chmod(0o600)
        except OSError:
            pass
    # Collectors import kp_client from the project root.
    dest_scripts = project_root / "scripts"
    if scripts_dir.resolve() != dest_scripts.resolve() and scripts_dir.is_dir():
        dest_scripts.mkdir(parents=True, exist_ok=True)
        for src in sorted(scripts_dir.iterdir()):
            if src.is_file() and src.suffix in {".py", ".txt", ".json"}:
                status = copy_file(src, dest_scripts / src.name, overwrite)
                notes.append(f"scripts/{src.name}: {status}")
    for name in ("kp_client.py", "pk_client.py"):
        src = scripts_dir / name
        if not src.is_file():
            src = dataset_dir.parent / "scripts" / name
        if src.is_file():
            status = copy_file(src, project_root / name, overwrite)
            notes.append(f"{name} (project root): {status}")
    token = project_root / ".kp_token"
    if not token.is_file():
        notes.append(
            ".kp_token: not present (create this file yourself, one line, "
            "or set KP_TOKEN; it is never stored on Drive)"
        )
    return notes


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("Usage:")[0].strip())
    p.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="folder that should contain data/, raw/, .salt (default: parent of this script, or cwd if it has dataset/raw zips)",
    )
    p.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Drive dataset/ folder that contains raw/*.zip (default: auto-detect)",
    )
    p.add_argument(
        "--scripts-dir",
        type=Path,
        default=None,
        help="folder with kp_client.py / collectors (default: this script's directory)",
    )
    p.add_argument("--full", action="store_true", help="also copy kion tables, notes, salt, and kp_client.py into the project root")
    p.add_argument("--overwrite", action="store_true", help="overwrite existing copied files (zips always refresh extracted caches)")
    p.add_argument("--force-salt", action="store_true", help="overwrite an existing .salt (needed for identical author hashes)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    scripts_dir = (args.scripts_dir or default_script_dir()).resolve()
    cwd = Path.cwd()
    if args.project_root is not None:
        project_root = args.project_root.expanduser().resolve()
    elif (cwd / "dataset" / "raw").is_dir() and any((cwd / "dataset" / "raw").glob("*.zip")):
        project_root = cwd.resolve()
    else:
        project_root = scripts_dir.parent
    dataset_dir = (args.dataset_dir or infer_dataset_dir(project_root)).expanduser().resolve()
    raw_dir = dataset_dir / "raw"
    project_root.mkdir(parents=True, exist_ok=True)

    print(f"project root: {project_root}")
    print(f"dataset dir:  {dataset_dir}")
    if not raw_dir.is_dir():
        raise SystemExit(f"no dataset/raw folder at {raw_dir}")

    found = []
    for name in ARCHIVE_NAMES:
        path = raw_dir / name
        if path.is_file():
            found.append(path)
    extra = sorted(p for p in raw_dir.glob("*.zip") if p not in found)
    found.extend(extra)
    if not found:
        raise SystemExit(f"no zip archives in {raw_dir}")

    total = 0
    for path in found:
        n = extract_zip(path, project_root)
        total += n
        print(f"extracted {path.name}: {n} files")

    if args.full:
        for line in setup_full(project_root, dataset_dir, scripts_dir, args.overwrite, args.force_salt):
            print(line)

    print(f"done: {len(found)} archives, {total} files under {project_root}")
    print("Set KP_ROOT to this project root (or pass --root) before running the collectors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
