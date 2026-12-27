#!/bin/bash
#SBATCH --job-name=ntl9_bioemu2_revo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=ntl9_revo-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from info/examples/BioEmu2_NTL9}"
# Import the runner from the checkout containing this example.
export PYTHONPATH="$PWD/../../../src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi -L

# Small GPU check by default. Command-line arguments override these settings.
exec "${BIOEMU2_PYTHON:-python}" -u source/run_ntl9_revo.py \
    --workers "${SLURM_GPUS_ON_NODE:?Expected a GPU allocation}" \
    --walkers 4 --cycles 2 --lag-ns 1 --pmax 1 --merge-dist 10 \
    --out "ntl9_revo-${SLURM_JOB_ID}.wepy.h5" "$@"
