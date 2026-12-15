#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -eu
# Submit with a site-specific partition/account and an activated environment.
# The compute node must have nvcc and a compatible host compiler on PATH.
exec orbweaver covariance "${1:?pass the path to config.yaml}"
