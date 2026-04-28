from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "blokidde/firstmodel"
FILENAME = "segmentation_model/yolo26l-seg/run 1 14 april/weights/best.pt"

LOCAL_DIR = Path("checkpoints/segmentation_model")
LOCAL_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    file_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="model",
    )

    target_path = LOCAL_DIR / Path(FILENAME)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(Path(file_path).read_bytes())

    print(f"Model opgeslagen in: {target_path}")


if __name__ == "__main__":
    main()
