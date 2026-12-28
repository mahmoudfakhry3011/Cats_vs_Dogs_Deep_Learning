"""Download, validate and split the Kaggle Cats vs Dogs dataset.

Usage (from any directory):
    D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe prepare_data.py
    ... prepare_data.py --force        # rebuild the split folders from scratch

The script is safe to re-run: it skips an already-complete download, skips
extraction when the extracted images are already present, and skips copying
when the existing split folders match the manifest that would be produced.
All large files live under D:\\Cats_vs_Dogs_storage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import config as cfg  # noqa: E402  (import first: creates folders)
import requests  # noqa: E402
from PIL import Image  # noqa: E402

warnings.simplefilter("ignore", Image.DecompressionBombWarning)

KNOWN_CORRUPT = ("Cat/666.jpg", "Dog/11702.jpg")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_FREE_BYTES = 3 * 1024**3  # safety margin for archive + extraction + splits


def human_gb(n: int) -> str:
    return f"{n / 1024**3:.2f} GB"


def check_disk_space() -> None:
    cfg.STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cfg.STORAGE_ROOT).free
    print(f"[disk] storage root: {cfg.STORAGE_ROOT}")
    print(f"[disk] free space  : {human_gb(free)}")
    if free < MIN_FREE_BYTES:
        raise RuntimeError(
            f"Not enough free space on {cfg.STORAGE_ROOT.drive}: {human_gb(free)} free, "
            f"need at least {human_gb(MIN_FREE_BYTES)}."
        )


# --------------------------------------------------------------------------
# 1. Download
# --------------------------------------------------------------------------
def download_archive(archive: Path, url: str, expected_bytes: int) -> None:
    if archive.exists():
        size = archive.stat().st_size
        if size == expected_bytes:
            print(f"[download] archive already present and complete ({size / 1e6:.2f} MB)")
            return
        if size > expected_bytes:
            raise RuntimeError(
                f"{archive} is larger ({size} bytes) than expected ({expected_bytes}). "
                f"Delete it manually and re-run."
            )
        print(f"[download] incomplete archive found ({size / 1e6:.2f} MB); resuming ...")
    else:
        print(f"[download] downloading {url}")
        print(f"[download] target: {archive}")

    archive.parent.mkdir(parents=True, exist_ok=True)
    offset = archive.stat().st_size if archive.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    mode = "ab" if offset else "wb"
    t0 = time.time()
    with requests.get(url, stream=True, headers=headers, timeout=(30, 180)) as r:
        if r.status_code == 416 and offset == expected_bytes:
            print("[download] server reports archive already complete")
            return
        r.raise_for_status()
        if offset and r.status_code != 206:
            # Server ignored the Range header: restart from scratch.
            print("[download] server ignored resume request; restarting download")
            offset, mode = 0, "wb"
        done = offset
        last_report = 0.0
        with open(archive, mode) as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                elapsed = time.time() - t0
                if elapsed - last_report >= 10:
                    speed = (done - offset) / max(elapsed, 1e-6) / 1e6
                    print(
                        f"[download] {done / 1e6:8.1f} / {expected_bytes / 1e6:.1f} MB "
                        f"({100 * done / expected_bytes:5.1f}%)  {speed:5.1f} MB/s",
                        flush=True,
                    )
                    last_report = elapsed

    final = archive.stat().st_size
    if final != expected_bytes:
        raise RuntimeError(
            f"Downloaded archive is {final} bytes, expected {expected_bytes}. "
            f"Re-run the script to resume."
        )
    print(f"[download] complete: {final / 1e6:.2f} MB in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------
# 2. Extract
# --------------------------------------------------------------------------
def _pet_counts_ok(pet_dir: Path) -> bool:
    if not pet_dir.is_dir():
        return False
    for cls in cfg.CLASS_NAMES:
        d = pet_dir / cls
        if not d.is_dir():
            return False
        if sum(1 for p in d.iterdir() if p.is_file()) < 12_400:
            return False
    return True


def extract_archive(archive: Path, raw_dir: Path) -> Path:
    pet_dir = raw_dir / "PetImages"
    if _pet_counts_ok(pet_dir):
        print(f"[extract] extracted images already present: {pet_dir}")
        return pet_dir

    print(f"[extract] extracting {archive.name} -> {raw_dir} ...")
    t0 = time.time()
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt archive: CRC check failed for {bad}. Delete and re-download.")
        raw_resolved = raw_dir.resolve()
        members = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if not name.startswith("PetImages/"):
                continue
            target = (raw_dir / name).resolve()
            if raw_resolved not in target.parents:
                raise RuntimeError(f"Unsafe path inside archive: {info.filename}")
            members.append(info)
        print(f"[extract] archive CRC OK; extracting {len(members)} files")
        zf.extractall(raw_dir, members=members)
    print(f"[extract] done in {time.time() - t0:.1f}s")
    return pet_dir


# --------------------------------------------------------------------------
# 3. Validate
# --------------------------------------------------------------------------
def validate_image(path: Path) -> tuple[bool, str]:
    """Fully decode an image; returns (is_valid, reason)."""
    try:
        if path.stat().st_size == 0:
            return False, "empty file (0 bytes)"
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            img.convert("RGB")
    except Exception as exc:  # PIL raises several exception types for bad files
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def _validate_task(item: tuple[str, Path]):
    cls, path = item
    ok, reason = validate_image(path)
    return cls, path.name, ok, reason


def collect_and_validate(pet_dir: Path, workers: int):
    classes = sorted(p.name for p in pet_dir.iterdir() if p.is_dir())
    if classes != sorted(cfg.CLASS_NAMES):
        raise RuntimeError(f"Unexpected class folders in {pet_dir}: {classes}")
    print(f"[validate] classes found: {classes}")

    files_by_class: dict[str, list[Path]] = {}
    non_image_files: list[str] = []
    for cls in classes:
        files = []
        for p in sorted((pet_dir / cls).iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() not in IMAGE_EXTS:
                non_image_files.append(f"{cls}/{p.name}")
                continue
            files.append(p)
        files_by_class[cls] = files
        print(f"[validate] {cls}: {len(files)} image files found")

    tasks = [(cls, p) for cls in classes for p in files_by_class[cls]]
    total = len(tasks)
    print(f"[validate] decoding and checking {total} images with {workers} threads ...")
    t0 = time.time()
    invalid: list[dict] = []
    valid_by_class: dict[str, list[str]] = {cls: [] for cls in classes}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_validate_task, item) for item in tasks]
        for fut in as_completed(futures):
            cls, name, ok, reason = fut.result()
            if ok:
                valid_by_class[cls].append(name)
            else:
                invalid.append({"class": cls, "file": name, "reason": reason})
            done += 1
            if done % 2500 == 0 or done == total:
                print(f"[validate] {done}/{total} checked ({len(invalid)} invalid so far)", flush=True)

    for cls in valid_by_class:
        valid_by_class[cls].sort()
    invalid.sort(key=lambda d: (d["class"], d["file"]))
    print(f"[validate] finished in {time.time() - t0:.1f}s: "
          f"{total - len(invalid)} valid, {len(invalid)} invalid")

    if non_image_files:
        print(f"[validate] ignored {len(non_image_files)} non-image file(s): {non_image_files}")
    for item in invalid:
        print(f"[validate] INVALID  {item['class']}/{item['file']}  ->  {item['reason']}")

    # Explicit check for the well-known corrupt files from this dataset.
    invalid_keys = {(d["class"], d["file"]) for d in invalid}
    known_status = {}
    for rel in KNOWN_CORRUPT:
        cls, name = rel.split("/")
        exists = (pet_dir / cls / name).exists()
        detected = (cls, name) in invalid_keys
        if exists and detected:
            known_status[rel] = "detected and removed"
        elif exists and not detected:
            known_status[rel] = "present in archive but passed full decode"
        else:
            known_status[rel] = "not present in archive"
        print(f"[validate] known problematic image {rel}: {known_status[rel]}")

    return classes, valid_by_class, invalid, non_image_files, known_status


# --------------------------------------------------------------------------
# 4. Split
# --------------------------------------------------------------------------
def make_assignment(valid_by_class: dict[str, list[str]], seed: int):
    """Stratified, balanced 70 / 15 / 15 split per class using a fixed seed.

    For 12,499 usable images per class this gives exactly:
        train 8,749 | val 1,874 | test 1,876   (per class)
    """
    rng = random.Random(seed)
    assignment = {split: {cls: [] for cls in sorted(valid_by_class)} for split in cfg.SPLITS}
    for cls in sorted(valid_by_class):
        names = sorted(valid_by_class[cls])
        rng.shuffle(names)
        n = len(names)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        assignment["train"][cls] = sorted(names[:n_train])
        assignment["val"][cls] = sorted(names[n_train:n_train + n_val])
        assignment["test"][cls] = sorted(names[n_train + n_val:])
        print(f"[split] {cls}: total={n} -> train={len(assignment['train'][cls])} "
              f"val={len(assignment['val'][cls])} test={len(assignment['test'][cls])}")
    return assignment


def check_leakage(assignment, valid_by_class) -> dict:
    seen: dict[tuple[str, str], str] = {}
    duplicates = []
    for split in cfg.SPLITS:
        for cls, names in assignment[split].items():
            for name in names:
                key = (cls, name)
                if key in seen:
                    duplicates.append(f"{cls}/{name} in {seen[key]} and {split}")
                seen[key] = split
    expected = {(cls, name) for cls, names in valid_by_class.items() for name in names}
    missing = expected - set(seen)
    extra = set(seen) - expected
    if duplicates or missing or extra:
        raise RuntimeError(
            f"Split leakage/integrity error: duplicates={duplicates[:5]} "
            f"missing={len(missing)} extra={len(extra)}"
        )
    return {
        "disjoint": True,
        "covers_all_usable": True,
        "unique_source_images": len(seen),
        "note": "Each source image is assigned to exactly one split; stratified per class.",
    }


def splits_match(data_dir: Path, assignment) -> bool:
    for split in cfg.SPLITS:
        for cls, names in assignment[split].items():
            d = data_dir / split / cls
            if not d.is_dir():
                return False
            existing = {p.name for p in d.iterdir() if p.is_file()}
            if existing != set(names):
                return False
    return True


def materialize_splits(data_dir: Path, pet_dir: Path, assignment, workers: int, force: bool) -> None:
    if not force and splits_match(data_dir, assignment):
        print("[split] existing split folders already match the expected assignment; skipping copy")
        return
    if force:
        print("[split] --force given: rebuilding split folders")

    staging = data_dir / "_staging_splits"
    if staging.exists():
        shutil.rmtree(staging)

    copy_jobs = [
        (pet_dir / cls / name, staging / split / cls / name)
        for split in cfg.SPLITS
        for cls, names in assignment[split].items()
        for name in names
    ]
    print(f"[split] copying {len(copy_jobs)} images into staging folder ...")
    t0 = time.time()

    def _copy(job):
        src, dst = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(_copy, copy_jobs), 1):
            if i % 5000 == 0 or i == len(copy_jobs):
                print(f"[split] copied {i}/{len(copy_jobs)}", flush=True)

    # Swap staging folders into place only after every copy succeeded.
    for split in cfg.SPLITS:
        target = data_dir / split
        old = data_dir / f"_{split}_old"
        if old.exists():
            shutil.rmtree(old)
        if target.exists():
            os.replace(target, old)
        os.replace(staging / split, target)
        if old.exists():
            shutil.rmtree(old)
    shutil.rmtree(staging, ignore_errors=True)
    print(f"[split] split folders ready in {time.time() - t0:.1f}s")


def split_summary(assignment) -> dict:
    summary = {}
    for split in cfg.SPLITS:
        entry = {cls: len(names) for cls, names in sorted(assignment[split].items())}
        entry["total"] = sum(entry.values())
        summary[split] = entry
    return summary


def sha256_of_lines(lines) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the Cats vs Dogs dataset on D:")
    parser.add_argument("--seed", type=int, default=cfg.SEED, help="random seed for the split")
    parser.add_argument("--force", action="store_true", help="rebuild split folders even if they match")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    print("=" * 70)
    print("Cats vs Dogs - dataset preparation")
    print(f"archive : {cfg.ARCHIVE_PATH}")
    print(f"data dir: {cfg.DATA_DIR}")
    print(f"seed    : {args.seed}")
    print("=" * 70)

    check_disk_space()
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_archive(cfg.ARCHIVE_PATH, cfg.DATASET_URL, cfg.ARCHIVE_EXPECTED_BYTES)
    pet_dir = extract_archive(cfg.ARCHIVE_PATH, cfg.RAW_DIR)
    classes, valid_by_class, invalid, non_image_files, known_status = collect_and_validate(
        pet_dir, args.workers
    )

    raw_counts = {
        cls: sum(1 for p in (pet_dir / cls).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for cls in classes
    }
    usable_total = sum(len(v) for v in valid_by_class.values())

    assignment = make_assignment(valid_by_class, args.seed)
    leakage = check_leakage(assignment, valid_by_class)
    materialize_splits(cfg.DATA_DIR, pet_dir, assignment, args.workers, args.force)

    summary = split_summary(assignment)
    total_sum = sum(summary[s]["total"] for s in cfg.SPLITS)
    if total_sum != usable_total:
        raise RuntimeError(f"Split total {total_sum} != usable total {usable_total}")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "archive": {
            "path": str(cfg.ARCHIVE_PATH),
            "size_bytes": cfg.ARCHIVE_PATH.stat().st_size,
            "url": cfg.DATASET_URL,
        },
        "extracted_dir": str(pet_dir),
        "raw_image_files": raw_counts,
        "non_image_files_ignored": non_image_files,
        "known_problematic_images": known_status,
        "invalid_count": len(invalid),
        "invalid_images": invalid,
        "usable": {**{cls: len(valid_by_class[cls]) for cls in classes}, "total": usable_total},
        "splits": summary,
        "split_percentages": {
            s: round(100.0 * summary[s]["total"] / usable_total, 3) for s in cfg.SPLITS
        },
        "split_ratios_target": {"train": 0.70, "val": 0.15, "test": 0.15},
        "class_to_idx": {cls: i for i, cls in enumerate(classes)},
        "leakage_check": leakage,
        "split_list_sha256": {
            split: {
                cls: sha256_of_lines(assignment[split][cls]) for cls in sorted(assignment[split])
            }
            for split in cfg.SPLITS
        },
        "split_dir": str(cfg.DATA_DIR),
    }
    cfg.save_json_atomic(cfg.MANIFEST_PATH, manifest)

    print()
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)
    print(f"raw image files   : {raw_counts}  (total {sum(raw_counts.values())})")
    print(f"invalid images    : {len(invalid)}")
    for split in cfg.SPLITS:
        s = summary[split]
        print(f"{split:<5}            : {s}  ({manifest['split_percentages'][split]:.2f}%)")
    print(f"usable total      : {usable_total}")
    print(f"leakage check     : {leakage['disjoint']}, unique images = {leakage['unique_source_images']}")
    print(f"manifest          : {cfg.MANIFEST_PATH}")
    print("=" * 70)

    expected_total = 24_998
    if usable_total != expected_total:
        print(f"[note] usable total is {usable_total}, not the reference {expected_total}. "
              f"Invalid images are removed and never duplicated to force counts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
