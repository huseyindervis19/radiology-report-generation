from __future__ import annotations

from pathlib import Path
import shutil
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_large_and_generated_artifacts_are_ignored() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    required_rules = {
        "data/raw/images/*",
        "data/raw/reports/*",
        "data/raw/mimic-cxr*",
        "data/processed/*",
        "data/mimic_cxr/",
        "data/splits/*",
        "checkpoints/*",
        "outputs/generated_reports/*",
        "outputs/metrics/*",
        "outputs/visualizations/*",
        "runs/",
        "*.pt",
        "*.pth",
        "*.ckpt",
    }
    assert required_rules.issubset(set(gitignore))


def test_source_config_and_docs_have_no_developer_home_paths() -> None:
    roots = [PROJECT_ROOT / name for name in ("src", "scripts", "configs", "docs")]
    offenders: list[str] = []
    for root in roots:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".md"}:
                if "/Users/" in path.read_text(encoding="utf-8"):
                    offenders.append(str(path.relative_to(PROJECT_ROOT)))
    assert offenders == []


def test_gitignore_rules_functionally_ignore_representative_artifacts(tmp_path: Path) -> None:
    shutil.copy2(PROJECT_ROOT / ".gitignore", tmp_path / ".gitignore")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    artifacts = [
        "data/raw/images/image.png",
        "data/raw/reports/report.xml",
        "data/raw/mimic-cxr-jpg/files/p10/image.jpg",
        "data/raw/mimic-cxr-2.0.0-metadata.csv.gz",
        "data/processed/reports.csv",
        "data/mimic_cxr/splits/train.csv",
        "data/splits/train.csv",
        "checkpoints/ramt/last.pt",
        "outputs/metrics/results.json",
        "outputs/generated_reports/pairs.csv",
        "outputs/visualizations/plot.png",
        "runs/ramt/events.out.tfevents",
    ]
    for relative in artifacts:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", *artifacts],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert set(result.stdout.splitlines()) == set(artifacts)
