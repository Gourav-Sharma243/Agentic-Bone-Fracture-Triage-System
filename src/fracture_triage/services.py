import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from amazing import FractureResNet18
from .report_generator import generate_triage_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

RESNET_CKPT = CHECKPOINT_DIR / "resnet18_best.pt"
THRESHOLD_JSON = RESULTS_DIR / "optimal_threshold.json"
AUDIT_LOG_JSON = RESULTS_DIR / "mcp_audit_log.json"

IMAGE_SIZE = (224, 224)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_threshold_info() -> dict:
    if not THRESHOLD_JSON.exists():
        raise FileNotFoundError(
            f"Missing threshold file: {THRESHOLD_JSON}. "
            "Run src/checkpoint_2/task2.py first."
        )

    with open(THRESHOLD_JSON, "r", encoding="utf-8") as file_handle:
        threshold_info = json.load(file_handle)

    if "optimal_threshold" not in threshold_info:
        raise KeyError(
            f"Missing 'optimal_threshold' in {THRESHOLD_JSON}. "
            "Run src/checkpoint_2/task2.py to regenerate threshold artifacts."
        )

    return threshold_info


def build_single_image_transform(mean: float, std: float) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[mean], std=[std]),
        ]
    )


def load_model(device: torch.device) -> tuple[FractureResNet18, float, float]:
    if not RESNET_CKPT.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {RESNET_CKPT}. "
            "Run src/checkpoint_1/task4.py first."
        )

    checkpoint = torch.load(RESNET_CKPT, map_location=device, weights_only=False)

    if "mean" not in checkpoint or "std" not in checkpoint:
        raise KeyError(
            f"Checkpoint {RESNET_CKPT} is missing required 'mean' and 'std' keys. "
            "Please regenerate the checkpoint with src/checkpoint_1/task4.py."
        )

    model = FractureResNet18(
        num_classes=2,
        freeze_backbone=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, float(checkpoint["mean"]), float(checkpoint["std"])


def preprocess_uploaded_image(
    file_storage,
    mean: float,
    std: float,
    device: torch.device,
) -> torch.Tensor:
    try:
        file_storage.stream.seek(0)
        with Image.open(file_storage.stream) as image:
            grayscale_image = image.convert("L")
            transform = build_single_image_transform(mean=mean, std=std)
            return transform(grayscale_image).unsqueeze(0).to(device)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc


@torch.no_grad()
def run_inference(model: FractureResNet18, image_tensor: torch.Tensor) -> dict:
    logits = model(image_tensor)
    probabilities = torch.softmax(logits, dim=1)

    fracture_probability = float(probabilities[0, 1].item())
    predicted_index = int(torch.argmax(probabilities, dim=1).item())
    predicted_class = "fractured" if predicted_index == 1 else "not fractured"

    return {
        "fracture_probability": fracture_probability,
        "predicted_class": predicted_class,
    }


def determine_triage_level(fracture_probability: float, threshold_used: float) -> str:
    if fracture_probability >= threshold_used:
        return "fracture"
    if fracture_probability >= 0.5:
        return "borderline"
    return "normal"


def get_recommendation(triage_level: str) -> str:
    if triage_level == "fracture":
        return "Fracture likely under the sensitivity-optimized threshold. Escalate for clinical workup."
    if triage_level == "borderline":
        return "Borderline case. Consider repeat imaging or expert review."
    return "No fracture strongly indicated. Clinical review may still be needed if symptoms persist."


def ensure_audit_log_exists() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not AUDIT_LOG_JSON.exists():
        AUDIT_LOG_JSON.write_text("[]", encoding="utf-8")


def read_audit_log() -> list[dict]:
    ensure_audit_log_exists()

    try:
        with open(AUDIT_LOG_JSON, "r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)
    except json.JSONDecodeError:
        return []

    return data if isinstance(data, list) else []


def append_audit_log(entry: dict) -> None:
    logs = read_audit_log()
    logs.append(entry)

    with open(AUDIT_LOG_JSON, "w", encoding="utf-8") as file_handle:
        json.dump(logs, file_handle, indent=2)


def analyze_file(
    file_storage,
    model: FractureResNet18,
    device: torch.device,
    mean: float,
    std: float,
) -> dict:
    threshold_info = load_threshold_info()
    image_tensor = preprocess_uploaded_image(
        file_storage=file_storage,
        mean=mean,
        std=std,
        device=device,
    )
    inference = run_inference(model, image_tensor)

    fracture_probability = inference["fracture_probability"]
    predicted_class = inference["predicted_class"]
    threshold_used = float(threshold_info["optimal_threshold"])
    triage_level = determine_triage_level(fracture_probability, threshold_used)
    recommendation = get_recommendation(triage_level)
    request_id = str(uuid.uuid4())

    report = generate_triage_report(
        image_filename=file_storage.filename or "uploaded_image",
        fracture_probability=fracture_probability,
        threshold_used=threshold_used,
        triage_level=triage_level,
        recommendation=recommendation,
        predicted_class=predicted_class,
        body_part="unknown",
        gradcam_image_url=None,
        mcp_results={},
        notes=[
            "This backend currently performs binary fracture triage only.",
            "Body-part detection, Grad-CAM overlays, and MCP enrichment still need teammate integration.",
        ],
    )

    audit_entry = {
        "request_id": request_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/api/analyze",
        "status": "success",
        "image_filename": file_storage.filename or "uploaded_image",
        "predicted_class": predicted_class,
        "fracture_probability": round(fracture_probability, 6),
        "threshold_used": round(threshold_used, 6),
        "triage_level": triage_level,
        "mcp_calls": [],
    }
    append_audit_log(audit_entry)

    return {
        "success": True,
        "request_id": request_id,
        "report": report,
    }
