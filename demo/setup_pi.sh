#!/usr/bin/env bash
# One-time setup on a Raspberry Pi 4/5 running 64-bit Raspberry Pi OS (Bookworm or later).
set -e
cd "$(dirname "$0")"
uname -m | grep -q aarch64 || { echo "Needs 64-bit Raspberry Pi OS (aarch64); found $(uname -m)"; exit 1; }
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv
python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
sha256sum -c --ignore-missing checksums.sha256
echo "Setup done. Run:  source .venv/bin/activate && python3 havells_demo.py --scripted"
