"""Generate the tutorial inputs using the installed public package."""
from pathlib import Path
from gwascape.demo import make_demo

if __name__ == "__main__":
    print(make_demo(Path(__file__).resolve().parent / "generated"))
