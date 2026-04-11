from pathlib import Path
import sys

# Make src/ importable without requiring manual PYTHONPATH setup.
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webapp import create_app


def main():
    app = create_app()

    print("=" * 70)
    print("Frontend demo starting...")
    print("Open this in your browser:")
    print("  http://127.0.0.1:5000")
    print("")
    print("Other useful routes:")
    print("  http://127.0.0.1:5000/api/health")
    print("  http://127.0.0.1:5000/api/audit-log")
    print("=" * 70)

    app.run(host="0.0.0.0", port=5000, debug=True)


if __name__ == "__main__":
    main()
