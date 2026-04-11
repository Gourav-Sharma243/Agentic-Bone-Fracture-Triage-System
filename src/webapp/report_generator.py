from datetime import datetime, timezone


def generate_triage_report(
    image_filename: str,
    fracture_probability: float,
    threshold_used: float,
    triage_level: str,
    recommendation: str,
    predicted_class: str,
    body_part: str = "unknown",
    gradcam_image_url: str | None = None,
    mcp_results: dict | None = None,
    triage_meta: dict | None = None,
    agent: dict | None = None,
    notes: list[str] | None = None,
) -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "image_filename": image_filename,
        "predicted_class": predicted_class,
        "fracture_probability": round(float(fracture_probability), 6),
        "threshold_used": round(float(threshold_used), 6),
        "triage_level": triage_level,
        "recommendation": recommendation,
        "body_part": body_part,
        "gradcam_image_url": gradcam_image_url,
        "mcp_results": mcp_results or {},
        "triage_meta": triage_meta or {},
        "agent": agent or {},
        "notes": notes or [],
    }
