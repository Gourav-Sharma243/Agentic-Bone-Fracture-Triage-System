import json
import base64
import io
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from fracture_modeling import FractureResNet18
from fracture_modeling.gradcam import GradCAM
from clinical_agent.triage_agent import TriageAgent
from clinical_agent.medical_mcp_client import SSEMCPClient
from .report_generator import generate_triage_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

RESNET_CKPT = CHECKPOINT_DIR / "resnet18_best.pt"
THRESHOLD_JSON = RESULTS_DIR / "optimal_threshold.json"
AUDIT_LOG_JSON = RESULTS_DIR / "mcp_audit_log.json"

IMAGE_SIZE = (224, 224)

_GRADCAM_BY_MODEL_ID: dict[int, GradCAM] = {}
_MCP_CLIENT: SSEMCPClient | None = None
logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_gradcam(model: FractureResNet18) -> GradCAM:
    model_id = id(model)
    if model_id not in _GRADCAM_BY_MODEL_ID:
        _GRADCAM_BY_MODEL_ID[model_id] = GradCAM(model)
    return _GRADCAM_BY_MODEL_ID[model_id]


def get_mcp_client() -> SSEMCPClient:
    """Singleton SSE MCP client — connects to the MCP server on first use."""
    global _MCP_CLIENT
    if _MCP_CLIENT is None:
        logger.info("Connecting to MCP server at http://127.0.0.1:8001/sse")
        _MCP_CLIENT = SSEMCPClient(server_url="http://127.0.0.1:8001/sse")
        _MCP_CLIENT.connect()
        logger.info(
            "Connected to MCP server with tools: %s",
            ", ".join(_MCP_CLIENT.tool_names()) or "<none>",
        )
    return _MCP_CLIENT


def check_mcp_server() -> dict:
    """Probe the MCP SSE endpoint so the frontend can report real status."""
    try:
        response = requests.get(
            "http://127.0.0.1:8001/sse",
            timeout=1.5,
            stream=True,
        )
        response.close()
        return {
            "status": "ok",
            "detail": f"MCP server reachable on :8001 (HTTP {response.status_code})",
        }
    except requests.RequestException as exc:
        return {
            "status": "error",
            "detail": str(exc),
        }


def load_threshold_info() -> dict:
    if not THRESHOLD_JSON.exists():
        raise FileNotFoundError(
            f"Missing threshold file: {THRESHOLD_JSON}. "
            "Run src/fracture_modeling/tune_decision_threshold.py first."
        )

    with open(THRESHOLD_JSON, "r", encoding="utf-8") as file_handle:
        threshold_info = json.load(file_handle)

    if "optimal_threshold" not in threshold_info:
        raise KeyError(
            f"Missing 'optimal_threshold' in {THRESHOLD_JSON}. "
            "Run src/fracture_modeling/tune_decision_threshold.py to regenerate threshold artifacts."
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
            "Run src/fracture_modeling/train_resnet_classifier.py first."
        )

    checkpoint = torch.load(RESNET_CKPT, map_location=device, weights_only=False)

    if "mean" not in checkpoint or "std" not in checkpoint:
        raise KeyError(
            f"Checkpoint {RESNET_CKPT} is missing required 'mean' and 'std' keys. "
            "Please regenerate the checkpoint with src/fracture_modeling/train_resnet_classifier.py."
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


def read_uploaded_image_array(file_storage) -> np.ndarray:
    try:
        file_storage.stream.seek(0)
        with Image.open(file_storage.stream) as image:
            grayscale_image = image.convert("L").resize(IMAGE_SIZE)
            return np.array(grayscale_image)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc
    finally:
        file_storage.stream.seek(0)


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


def _image_to_data_url(image_array: np.ndarray) -> str:
    image = Image.fromarray(image_array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _image_to_b64(image_array: np.ndarray) -> str:
    """Convert numpy array to a plain base64 string (no data-URL prefix)."""
    image = Image.fromarray(image_array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def generate_gradcam_overlay(
    model: FractureResNet18,
    image_tensor: torch.Tensor,
    original_image: np.ndarray,
) -> dict:
    gradcam = get_gradcam(model)
    heatmap, class_index, class_probability = gradcam.generate_heatmap(
        image_tensor,
        target_class=1,
    )
    overlay = gradcam.overlay_heatmap(original_image, heatmap, alpha=0.4)

    return {
        "gradcam_image_url": _image_to_data_url(overlay),
        "gradcam_b64": _image_to_b64(overlay),
        "original_b64": _image_to_b64(original_image),
        "gradcam_meta": {
            "target_class_index": class_index,
            "target_class_probability": round(float(class_probability), 6),
        },
    }


def build_triage_meta(fracture_probability: float, threshold_used: float) -> dict:
    if fracture_probability >= threshold_used + 0.2:
        return {
            "level": "URGENT",
            "color": "#ef4444",
            "description": "High confidence fracture; immediate review recommended.",
        }
    if fracture_probability >= threshold_used:
        return {
            "level": "MODERATE",
            "color": "#f59e0b",
            "description": "Possible fracture; prioritize clinician review.",
        }
    return {
        "level": "ROUTINE",
        "color": "#22c55e",
        "description": "Low fracture probability; routine follow-up is reasonable.",
    }


def build_fallback_clinical_report(
    predicted_class: str,
    fracture_probability: float,
    triage_meta: dict,
    mcp_results: dict,
) -> str:
    icd10_count = len(mcp_results.get("icd10", [])) if isinstance(mcp_results.get("icd10"), list) else 0
    pubmed_count = len(mcp_results.get("pubmed", [])) if isinstance(mcp_results.get("pubmed"), list) else 0
    fda_count = len(mcp_results.get("fda_drugs", [])) if isinstance(mcp_results.get("fda_drugs"), list) else 0

    return (
        f"Clinical Summary: Model prediction is '{predicted_class}' with fracture probability "
        f"{fracture_probability:.1%}. Triage priority is {triage_meta['level']}.\n\n"
        f"Evidence Summary: Retrieved {icd10_count} ICD-10 result(s), {pubmed_count} PubMed article(s), "
        f"and {fda_count} FDA drug reference(s).\n\n"
        "Recommended Next Steps: Review the prediction alongside the Grad-CAM overlay and reference results; "
        "escalate to a clinician if the image or symptoms remain concerning."
    )


def run_agent_enrichment(
    fracture_probability: float,
    predicted_class: str,
    body_part: str,
    threshold_used: float,
    triage_meta: dict,
    image_b64: str | None = None,
    gradcam_b64: str | None = None,
) -> dict:
    """Run the Gemini-powered triage agent via the real MCP client."""
    api_key = os.getenv("GEMINI_API_KEY")
    analysis_id = uuid.uuid4().hex[:8]

    logger.info(
        "[agent:%s] Agent enrichment requested predicted_class=%s fracture_probability=%.4f body_part=%s threshold=%.4f gemini_configured=%s",
        analysis_id,
        predicted_class,
        fracture_probability,
        body_part,
        threshold_used,
        bool(api_key),
    )

    if api_key:
        try:
            mcp_client = get_mcp_client()
            agent = TriageAgent(
                mcp_client=mcp_client,
                api_key=api_key,
            )
            result = agent.analyze(
                {
                    "analysis_id": analysis_id,
                    "fracture_probability": fracture_probability,
                    "predicted_class": predicted_class,
                    "body_region": body_part,
                    "threshold": threshold_used,
                },
                image_b64=image_b64,
                gradcam_b64=gradcam_b64,
            )
            logger.info(
                "[agent:%s] Agent enrichment completed successfully with %d tool call(s)",
                analysis_id,
                len(result.get("tool_calls", [])),
            )
            return result
        except Exception as exc:
            error_text = str(exc)
            lowered_error = error_text.lower()
            looks_like_rate_limit = any(
                token in lowered_error
                for token in ("429", "rate limit", "quota", "resource exhausted")
            )
            logger.exception(
                "[agent:%s] Agent enrichment failed with %s: %s%s",
                analysis_id,
                type(exc).__name__,
                exc,
                " [possible Gemini rate limit/quota issue]" if looks_like_rate_limit else "",
            )
            return {
                "agent_reasoning": "Agent execution failed; using deterministic backend fallback.",
                "body_part": body_part,
                "tool_calls": [],
                "tool_results": {},
                "clinical_report": build_fallback_clinical_report(
                    predicted_class=predicted_class,
                    fracture_probability=fracture_probability,
                    triage_meta=triage_meta,
                    mcp_results={},
                ),
                "triage": triage_meta,
                "error": error_text,
                "error_type": type(exc).__name__,
                "error_is_rate_limit": looks_like_rate_limit,
                "analysis_id": analysis_id,
            }

    logger.warning(
        "[agent:%s] GEMINI_API_KEY is not configured; using deterministic fallback instead of the Gemini agent",
        analysis_id,
    )
    return {
        "agent_reasoning": "Gemini API key not configured; using deterministic backend fallback.",
        "body_part": body_part,
        "tool_calls": [],
        "tool_results": {},
        "clinical_report": build_fallback_clinical_report(
            predicted_class=predicted_class,
            fracture_probability=fracture_probability,
            triage_meta=triage_meta,
            mcp_results={},
        ),
        "triage": triage_meta,
        "analysis_id": analysis_id,
    }


def analyze_file(
    file_storage,
    model: FractureResNet18,
    device: torch.device,
    mean: float,
    std: float,
) -> dict:
    threshold_info = load_threshold_info()
    original_image = read_uploaded_image_array(file_storage)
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
    triage_meta = build_triage_meta(fracture_probability, threshold_used)

    gradcam_payload = generate_gradcam_overlay(
        model=model,
        image_tensor=image_tensor,
        original_image=original_image,
    )

    agent_payload = run_agent_enrichment(
        fracture_probability=fracture_probability,
        predicted_class=predicted_class,
        body_part="unknown",
        threshold_used=threshold_used,
        triage_meta=triage_meta,
        image_b64=gradcam_payload["original_b64"],
        gradcam_b64=gradcam_payload["gradcam_b64"],
    )

    body_part = agent_payload.get("body_part", "unknown")

    report = generate_triage_report(
        image_filename=file_storage.filename or "uploaded_image",
        fracture_probability=fracture_probability,
        threshold_used=threshold_used,
        triage_level=triage_level,
        recommendation=recommendation,
        predicted_class=predicted_class,
        body_part=body_part,
        gradcam_image_url=gradcam_payload["gradcam_image_url"],
        mcp_results=agent_payload.get("tool_results", {}),
        triage_meta=agent_payload.get("triage", triage_meta),
        agent={
            "reasoning": agent_payload.get("agent_reasoning", ""),
            "tool_calls": agent_payload.get("tool_calls", []),
            "clinical_report": agent_payload.get("clinical_report", ""),
        },
        notes=[
            "MCP tool calls executed via SSE transport to the MCP server.",
            "Body part identified by Gemini from the X-ray image.",
            "Grad-CAM and clinical report generated with image context.",
        ],
    )
    report["gradcam_meta"] = gradcam_payload["gradcam_meta"]
    if "error" in agent_payload:
        report["agent"]["error"] = agent_payload["error"]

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
        "body_part": body_part,
        "mcp_tools_called": [c.get("tool", "") for c in agent_payload.get("tool_calls", [])],
    }
    append_audit_log(audit_entry)

    return {
        "success": True,
        "request_id": request_id,
        "report": report,
    }
