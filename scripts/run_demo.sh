#!/usr/bin/env bash
# Interactive demo: Llama stays loaded, type image paths.
set -e
cd "$(dirname "$0")/.."
source ~/qcenv/bin/activate
python app/app.py "$@"
