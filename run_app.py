"""Start the app. From the project root, run:  python -m app"""

from app.artifacts import load_artifacts
from app.ui import build_ui


def main():
    """Load what notebook 04 saved, build the interface and open it in the browser."""
    art = load_artifacts()
    build_ui(art).launch()


main()
