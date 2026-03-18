#!/bin/bash
#SBATCH --job-name=trad_patrimonio
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --gres=gpu:h100:4
#SBATCH --constraint=gpu_h100
#SBATCH --partition=genoa
#SBATCH --qos=normal
#SBATCH --time=5-00:00:00
#SBATCH --output=$HOME/traduccion/logs/trad_clean_%j.out
#SBATCH --error=$HOME/traduccion/logs/trad_clean_%j.err
#SBATCH --mail-type=ALL

# ── Variables de entorno ───────────────────────────────────────
export HF_HOME="$SCRATCH/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TMPDIR="$SCRATCH/tmp"
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16

# Rutas de datos — ajustar a tu entorno
export INPUT_PARQUET="$SCRATCH/data/ALIA-cultural-heritage-clean.parquet"
export MODEL_PATH="$SCRATCH/models/Qwen3-14B"
export OUTPUT_DIR="$SCRATCH/traduccion/results"
export FINAL_OUTPUT_DIR="$HOME/traduccion/results"

mkdir -p $TMPDIR $HF_HOME "$OUTPUT_DIR" "$FINAL_OUTPUT_DIR"

# ── Entorno software ───────────────────────────────────────────
module purge
module load CUDA/12.6.0
# Activar conda — ajustar la ruta a tu instalación de conda/miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gpt_env

echo "=========================================="
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURM_NODELIST"
echo "GPUs    : $CUDA_VISIBLE_DEVICES"
echo "Cores   : $SLURM_NTASKS"
echo "Inicio  : $(date)"
echo "=========================================="

cd $HOME/traduccion/src
python -u traduccion_clean.py

echo "=========================================="
echo "Fin: $(date)"
echo "=========================================="
