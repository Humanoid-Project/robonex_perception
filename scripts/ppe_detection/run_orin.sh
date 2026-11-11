#!/bin/bash
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.10/site-packages/nvidia/cu12/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec .venv/bin/python main.py --no-window --stream 8081 "$@"
