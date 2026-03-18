#!/bin/bash
#SBATCH --job-name=merge_patrimonio
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=64G
#SBATCH --partition=genoa
#SBATCH --qos=normal
#SBATCH --time=1-00:00:00
#SBATCH --output=$HOME/traduccion/logs/merge_patrimonio_%j.out
#SBATCH --error=$HOME/traduccion/logs/merge_patrimonio_%j.err
#SBATCH --mail-type=ALL

# ── Variables de entorno ───────────────────────────────────────
export TMPDIR="$SCRATCH/tmp"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# Rutas de datos — ajustar a tu entorno
INPUT="$SCRATCH/traduccion/results/patrimonio_clean_traducido.jsonl"
OUTPUT="$HOME/traduccion/results/traduccion_patrimonio_clean_merged.parquet"

mkdir -p $TMPDIR "$(dirname $OUTPUT)"

# ── Entorno software ───────────────────────────────────────────
module purge
# Activar conda — ajustar la ruta a tu instalación de conda/miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gpt_env

echo "=========================================="
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $SLURM_NODELIST"
echo "Cores   : $SLURM_NTASKS"
echo "Inicio  : $(date)"
echo "=========================================="

cd $HOME/traduccion/src
python -u merge_parts.py "$INPUT" "$OUTPUT"

echo "=========================================="
echo "Fin: $(date)"
echo "=========================================="
