#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update
sudo apt-get install -y --no-install-recommends tesseract-ocr
sudo rm -rf /var/lib/apt/lists/*

python -m pip install --upgrade pip
python -m pip install -r requirements-codespaces.txt
