from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger


BASE_URL = "https://openi-vip.nlm.nih.gov/imgs/collections"
ARCHIVES = {
    "reports": "NLMCXR_reports.tgz",
    "images": "NLMCXR_png.tgz",
}


def safe_extract(tar: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in tar.getmembers():
        target = (destination / member.name).resolve()
        if destination not in target.parents and target != destination:
            raise RuntimeError(f"Unsafe archive path blocked: {member.name}")
    tar.extractall(destination)


def is_valid_tar_gz(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0 and tarfile.is_tarfile(path)


def download_file(url: str, output_path: Path, skip_existing: bool = True) -> None:
    logger = get_logger("download_iu_xray")
    if skip_existing and is_valid_tar_gz(output_path):
        logger.info("Archive exists, skipping download: %s", output_path)
        return
    if output_path.exists():
        logger.warning("Existing archive is missing or invalid; downloading again: %s", output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, output_path)
    with urllib.request.urlopen(url) as response, output_path.open("wb") as out_file:
        shutil.copyfileobj(response, out_file)
    logger.info("Downloaded %.2f MB", output_path.stat().st_size / (1024 * 1024))


def extract_archive(archive_path: Path, destination: Path) -> None:
    logger = get_logger("download_iu_xray")
    destination.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s -> %s", archive_path, destination)
    with tarfile.open(archive_path, "r:gz") as archive:
        safe_extract(archive, destination)


def flatten_files(root_dir: Path, suffix: str) -> int:
    moved = 0
    for path in sorted(root_dir.rglob(f"*{suffix}")):
        if path.parent == root_dir:
            continue
        target = root_dir / path.name
        if target.exists():
            continue
        shutil.move(str(path), str(target))
        moved += 1
    return moved


def remove_empty_dirs(root_dir: Path) -> None:
    for path in sorted(root_dir.rglob("*"), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass


def download_iu_xray(
    images_dir: Path,
    reports_dir: Path,
    archives_dir: Path,
    reports_only: bool,
    keep_archives: bool,
) -> None:
    logger = get_logger("download_iu_xray")
    targets = ["reports"] if reports_only else ["reports", "images"]
    for target in targets:
        archive_name = ARCHIVES[target]
        archive_path = archives_dir / archive_name
        destination = reports_dir if target == "reports" else images_dir
        suffix = ".xml" if target == "reports" else ".png"
        existing_count = len(list(destination.rglob(f"*{suffix}"))) if destination.exists() else 0
        if existing_count:
            logger.info(
                "%s files already extracted under %s; skipping %s download/extract.",
                existing_count,
                destination,
                target,
            )
            continue

        download_file(f"{BASE_URL}/{archive_name}", archive_path)
        extract_archive(archive_path, destination)
        moved = flatten_files(destination, suffix)
        remove_empty_dirs(destination)
        logger.info("Normalized %s files under %s; moved from nested dirs: %d", suffix, destination, moved)
        if not keep_archives:
            archive_path.unlink(missing_ok=True)
            logger.info("Removed archive: %s", archive_path)

    logger.info("Report XML files: %d", len(list(reports_dir.rglob("*.xml"))))
    logger.info("PNG image files: %d", len(list(images_dir.rglob("*.png"))))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download IU X-Ray/OpenI PNG images and XML reports.")
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw/images"))
    parser.add_argument("--reports-dir", type=Path, default=Path("data/raw/reports"))
    parser.add_argument("--archives-dir", type=Path, default=Path("data/raw/archives"))
    parser.add_argument("--reports-only", action="store_true", help="Download only the small XML report archive.")
    parser.add_argument("--keep-archives", action="store_true", help="Keep .tgz archives after extraction.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        download_iu_xray(
            images_dir=args.images_dir,
            reports_dir=args.reports_dir,
            archives_dir=args.archives_dir,
            reports_only=args.reports_only,
            keep_archives=args.keep_archives,
        )
    except Exception as exc:
        logger = get_logger("download_iu_xray")
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
