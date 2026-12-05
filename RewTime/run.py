"""Run the RewTime experiments from a source checkout."""

from pathlib import Path

from rewtime.cli import main


if __name__ == "__main__":
    main(project_root=Path(__file__).resolve().parent)
