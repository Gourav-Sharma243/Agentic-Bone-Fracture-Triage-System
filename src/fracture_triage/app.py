from flask import Flask, jsonify, render_template, request

from .services import (
    analyze_file,
    get_device,
    load_model,
    read_audit_log,
)


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    device = get_device()
    model = load_model(device)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "device": str(device),
        })

    @app.route("/api/analyze", methods=["POST"])
    def analyze():
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "No image file provided under field name 'image'.",
            }), 400

        file = request.files["image"]

        if not file or not file.filename:
            return jsonify({
                "success": False,
                "error": "Empty upload.",
            }), 400

        try:
            result = analyze_file(file, model=model, device=device)
            return jsonify(result)
        except Exception as exc:
            return jsonify({
                "success": False,
                "error": str(exc),
            }), 500

    @app.route("/api/audit-log", methods=["GET"])
    def audit_log():
        return jsonify({
            "success": True,
            "entries": read_audit_log(),
        })

    return app