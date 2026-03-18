#!/bin/bash
#SBATCH --job-name=reindex_patrimonio
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=64G
#SBATCH --partition=genoa
#SBATCH --qos=normal
#SBATCH --time=1-00:00:00
#SBATCH --output=$HOME/traduccion/logs/reindex_patrimonio_%j.out
#SBATCH --error=$HOME/traduccion/logs/reindex_patrimonio_%j.err
#SBATCH --mail-type=ALL

# ── Variables de entorno ───────────────────────────────────────
export TMPDIR="$SCRATCH/tmp"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# Rutas de datos — ajustar a tu entorno
export MERGED_INPUT="$HOME/traduccion/results/traduccion_patrimonio_clean_merged.parquet"
export CHUNKED_INPUT="$HOME/traduccion/results/traduccion_patrimonio_clean.parquet"
export OUTPUT_DIR="$HOME/traduccion/results/reindexed"

mkdir -p $TMPDIR "$OUTPUT_DIR"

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
python -u reindex_patrimonio.py

echo "=========================================="
echo "Fin: $(date)"
echo "=========================================="
