#!/bin/bash
#SBATCH --job-name=token_s
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --partition=genoa
#SBATCH --qos=normal
#SBATCH --time=0-03:00:00
#SBATCH --output=$HOME/traduccion/logs/token_s_%j.out
#SBATCH --error=$HOME/traduccion/logs/token_s_%j.err
#SBATCH --mail-type=ALL

# ── Variables de entorno ───────────────────────────────────────
export HF_HOME="$SCRATCH/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TMPDIR="$SCRATCH/tmp"

# Rutas de datos — ajustar a tu entorno
export JSONL_PATH="$SCRATCH/traduccion/results/patrimonio_clean_traducido.jsonl"
export MODEL_PATH="$SCRATCH/models/Qwen3-14B"

mkdir -p $TMPDIR $HF_HOME

# ── Entorno software ───────────────────────────────────────────
module purge
module load CUDA/12.6.0
# Activar conda — ajustar la ruta a tu instalación de conda/miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gpt_env

echo "=========================================="
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURM_NODELIST"
echo "Inicio  : $(date)"
echo "=========================================="

cd $HOME/traduccion/src
python metricas_traduccion.py

echo "=========================================="
echo "Fin: $(date)"
echo "=========================================="
