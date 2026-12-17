import importlib.util
import subprocess
import sys
from pathlib import Path


DEPENDENCIES = (
    ("PyMuPDF", "fitz"),
    ("opencv-python", "cv2"),
    ("numpy", "numpy"),
)


def _missing_dependencies():
    return [
        (package, module)
        for package, module in DEPENDENCIES
        if importlib.util.find_spec(module) is None
    ]


def ensure_dependencies():
    missing = _missing_dependencies()
    if not missing:
        print("All required packages are already installed.")
        return 0

    for package, module in missing:
        print(f"Installing missing dependency: {package}")
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", package],
                check=False,
            )
        except OSError as exc:
            print(f"Could not run pip to install {package}: {exc}")
            return 1
        if result.returncode != 0:
            print(f"Failed to install {package}.")
            return result.returncode

        if importlib.util.find_spec(module) is None:
            print(f"Installation finished, but Python cannot import {module}.")
            return 1

    return 0


def main():
    dependency_status = ensure_dependencies()
    if dependency_status != 0:
        return dependency_status

    project_dir = Path(__file__).resolve().parent
    application = project_dir / "pdf_editor.py"
    if not application.is_file():
        print(f"Cannot find the application: {application}")
        return 1

    return subprocess.call(
        [sys.executable, str(application)],
        cwd=str(project_dir),
    )


if __name__ == "__main__":
    raise SystemExit(main())
