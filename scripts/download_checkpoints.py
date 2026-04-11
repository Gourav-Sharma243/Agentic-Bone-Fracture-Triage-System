#!/usr/bin/env python3

from pathlib import Path
import sys


CHECKPOINTS_DIR = Path(__file__).resolve().parents[1] / "checkpoints"

FILES = {
    "resnet18_best.pt": {
        "file_id": "1eiHhzmqPzryzu1jmWb2Vv7xsN8UwLE4K",
        "label": "ResNet-18 checkpoint",
    },
    "cnn_best.pt": {
        "file_id": "1Hie_hg1T3TpBvEp8-afjosFLq5FrtluA",
        "label": "CNN checkpoint",
    },
}


def main() -> None:
    try:
        import gdown
    except ImportError as exc:
        raise SystemExit(
            "gdown is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    for filename, metadata in FILES.items():
        output_path = CHECKPOINTS_DIR / filename
        if output_path.exists():
            print(f"Skipping {filename}: already exists at {output_path}")
            continue

        print(f"Downloading {metadata['label']} -> {output_path}")
        gdown.download(
            id=metadata["file_id"],
            output=str(output_path),
            quiet=False,
            fuzzy=True,
        )

        if not output_path.exists():
            raise SystemExit(f"Download failed for {filename}")

    print("Checkpoint download complete.")


if __name__ == "__main__":
    main()
