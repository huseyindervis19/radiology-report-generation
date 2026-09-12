from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


SMOKE_SCRIPTS = (
    "smoke_test_device.py",
    "smoke_test_dataloader.py",
    "smoke_test_visual_encoder.py",
    "smoke_test_baseline.py",
    "smoke_test_semantic_embedding.py",
    "smoke_test_graph_embedding.py",
    "smoke_test_ghfe.py",
    "smoke_test_mean_teacher.py",
    "smoke_test_ramt_batch.py",
    "smoke_test_report_consistency.py",
    "smoke_test_feature_consistency.py",
    "smoke_test_mimic_cxr.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run project reproducibility checks.")
    parser.add_argument(
        "--with-model-smokes",
        action="store_true",
        help="Also run the model smoke scripts after the unit/smoke test suite.",
    )
    return parser.parse_args()


def run(command: list[str]) -> None:
    print(f"$ {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> int:
    args = parse_args()
    try:
        run([sys.executable, "-m", "pytest", "-q"])
        if args.with_model_smokes:
            for script in SMOKE_SCRIPTS:
                command = [sys.executable, str(PROJECT_ROOT / "scripts" / script)]
                if script == "smoke_test_mimic_cxr.py":
                    command.append("--synthetic")
                run(command)
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    print("Project verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
