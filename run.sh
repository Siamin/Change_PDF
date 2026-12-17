#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"

if command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
elif command -v python >/dev/null 2>&1; then
    PYTHON=python
else
    echo "Python 3 was not found. Install Python 3 and try again." >&2
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating the project virtual environment..."
    "$PYTHON" -m venv .venv || {
        echo "Could not create the virtual environment." >&2
        exit 1
    }
fi

exec ".venv/bin/python" runner.py "$@"
