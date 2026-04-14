from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML object at root in {path}")
    return data


def resolve_path(project_root: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return (project_root / candidate).resolve()

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent / "configs" / "pretrained_model.yaml"
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download pre-trained DeepFashion2 YOLOv8 segmentation model."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to pretrained model YAML config.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite local model even if it already exists.",
    )
    return parser.parse_args(argv)


def download_model(config_path: Path, force: bool) -> Path:
    cfg = load_yaml(config_path)
    project_root = Path(cfg.get("project_root", ".")).resolve()

    model_cfg = cfg.get("model", {})
    repo_id = str(model_cfg.get("repo_id", "")).strip()
    filename = str(model_cfg.get("filename", "")).strip()
    local_model_path = resolve_path(project_root, str(model_cfg.get("local_model_path", "")))

    if not repo_id or not filename:
        raise ValueError("model.repo_id and model.filename are required in config")
    if not str(local_model_path):
        raise ValueError("model.local_model_path is required in config")

    local_model_path.parent.mkdir(parents=True, exist_ok=True)

    if local_model_path.exists() and not force:
        print(f"[INFO] Model already exists: {local_model_path}")
        print("[INFO] Use --force to re-download.")
        return local_model_path

    print(f"[INFO] Downloading {repo_id}/{filename} from Hugging Face...")
    cached_path = hf_hub_download(repo_id=repo_id, filename=filename)

    shutil.copy2(cached_path, local_model_path)
    print(f"[INFO] Model saved to: {local_model_path}")
    return local_model_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    download_model(args.config.resolve(), force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
