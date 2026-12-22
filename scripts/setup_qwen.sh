#!/usr/bin/env bash
# Login-node setup for the ga30 aarch64 GPU nodes. No job submission.
set -euo pipefail
umask 077

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cache=${QWEN_CACHE:-/work/ga30/$USER/ES-weight-space/cache}
python="$cache/venv/bin/python"
export HF_HOME="$cache/huggingface" NLTK_DATA="$cache/nltk_data"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
export PYTHONNOUSERSITE=1 PYTHONPATH="$cache/google-research"
export UV_CACHE_DIR="${QWEN_UV_CACHE:-$cache/uv}" UV_PYTHON_INSTALL_DIR="$cache/python"
export UV_HTTP_TIMEOUT=180 TMPDIR="$cache/tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

check=0
ifeval=1
for option in "$@"; do
    case "$option" in
        --skip-ifeval) ifeval=0 ;;
        --check) check=1 ;;
        --help|-h) echo 'Usage: bash scripts/setup_qwen.sh [--skip-ifeval] [--check]'; exit 0 ;;
        *) echo "Unknown option: $option" >&2; exit 2 ;;
    esac
done

if ((check)); then
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
else
    if [[ -n ${PBS_JOBID:-} ]]; then
        echo "Run setup on a login node. Only --check is available inside PBS." >&2
        exit 2
    fi
    if [[ $(uname -m) != aarch64 ]]; then
        echo 'Run setup on an aarch64 login node.' >&2
        exit 2
    fi
    mkdir -p "$TMPDIR"
    if [[ ! -x $python ]]; then
        uv venv --managed-python --python 3.10 "$cache/venv"
    fi
    uv pip install --python "$python" --index https://download.pytorch.org/whl/cu124 'torch==2.5.1'
    uv pip install --python "$python" 'numpy==1.26.4' 'transformers==4.49.0' \
        'huggingface-hub==0.36.2' 'datasets==3.6.0' 'pyarrow==18.1.0'
    if ((ifeval)); then
        uv pip install --python "$python" 'absl-py==2.2.2' 'immutabledict==4.2.1' \
            'langdetect==1.0.9' 'nltk==3.9.2'
    fi
    uv pip check --python "$python"
    uv pip freeze --python "$python" > "$cache/requirements-installed.txt"
fi

exec "$python" -B -u "$scripts/prepare_qwen.py" --cache "$cache" "$@"
