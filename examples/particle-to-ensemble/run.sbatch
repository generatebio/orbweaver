#!/bin/bash
#SBATCH --job-name=orbweaver
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
set -euo pipefail
if [[ ${ORBWEAVER_CHECK_GPU:-0} == 1 ]]; then
    orbweaver covariance --check-gpu
fi
orbweaver run "${1:?supply the path to config.yaml}"
