#!/usr/bin/env bash
# Runs ON the instance (ec2.sh bake calls it): Python env with torch 2.10.0, GPU check, models/ and pool/.
# Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v cloud-init >/dev/null && sudo cloud-init status --wait >/dev/null || true   # let boot-time apt finish

if [ ! -x ~/venv/bin/python ]; then
  if ! python3 -m venv ~/venv 2>/dev/null; then
    rm -rf ~/venv
    sudo apt-get update -q && sudo apt-get install -y -q python3-venv
    python3 -m venv ~/venv
  fi
fi
# shellcheck disable=SC1090
source ~/venv/bin/activate
pip install --no-cache-dir -q --upgrade pip
pip install --no-cache-dir -q torch==2.10.0 numpy huggingface_hub
python3 -c "import torch; assert torch.cuda.is_available(), 'PyTorch sees no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

python3 code/download_data.py     # models/ and pool/, checked against MANIFEST.sha256

grep -q 'venv/bin/activate' ~/.bashrc || echo 'source ~/venv/bin/activate' >> ~/.bashrc
command -v tmux >/dev/null || sudo apt-get install -y -q tmux
echo "setup done"
