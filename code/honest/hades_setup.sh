#!/bin/bash
# One-off environment + data setup on hades (WSL). Idempotent.
set -e
export PATH="$HOME/.local/bin:$PATH"
W=/home/alexy/work/soilgsd
DROP=/mnt/c/Users/alexy/wsl/soilgsd
mkdir -p $W/data $W/runs $W/code
if [ ! -f $W/data/manifest.csv ]; then
  tar -xf $DROP/soilgsd_stage.tar -C $W/data
fi
cd $W
if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.11 .venv
  uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu124
  uv pip install --python .venv/bin/python timm numpy pandas opencv-python-headless scipy scikit-learn openpyxl
fi
cp $DROP/*.py $W/code/ 2>/dev/null || true
ls $W/data | head; ls $W/data/photos | wc -l
.venv/bin/python -c "import torch,timm,cv2;print(torch.__version__, torch.cuda.is_available(), timm.__version__, cv2.__version__)"
