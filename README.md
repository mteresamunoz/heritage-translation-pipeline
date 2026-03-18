# Heritage Translation Pipeline · ES→EN

Large-scale automatic translation pipeline for Spanish Cultural Heritage documents, developed as part of the [ALIA project](https://github.com/sinai-uja/ALIA-UJA) at the **SINAI Research Group, Universidad de Jaén**.

The pipeline translates ~289,000 Spanish heritage documents (~1.08B tokens) into English using **Qwen3-14B** deployed on a GPU cluster via **vLLM**, producing a HuggingFace-ready parallel corpus used for training domain-specific machine translation models.

**Final output:** 683,919 parallel chunks / 288,955 full documents · 1.08B ES tokens · 848M EN tokens · published on HuggingFace under CC BY-SA 4.0

---

## What this project does

Spanish-language cultural heritage documentation (museum catalogues, academic journals, archaeological archives, UNESCO records…) is largely inaccessible to the international research community. This pipeline:

1. Takes a large Parquet file of Spanish heritage documents
2. Detects which text chunks are actually in Spanish (custom regex heuristic — no external library)
3. Splits documents into translation-friendly chunks respecting paragraph and sentence boundaries
4. Translates them at scale using Qwen3-14B + vLLM on 4×A100 GPUs with checkpointed resumption
5. Reconstructs full documents and assigns structured IDs for the final HuggingFace dataset

---

## Pipeline

```
Input Parquet
(Spanish documents)
        │
        ▼
┌─────────────────────────────────────────────────┐
│  1. traduccion_clean.py                         │
│     · Language detection (regex heuristic)      │
│     · Smart chunking (paragraph/sentence-aware) │
│     · Batch translation via Qwen3-14B + vLLM    │
│     · Checkpoint for safe resumption            │
└────────────────────┬────────────────────────────┘
                     │  JSONL (chunks)
                     ▼
┌─────────────────────────────────────────────────┐
│  2. merge_parts.py                              │
│     · Memory-efficient two-pass merge           │
│     · Reconstruct full documents from chunks    │
│     · Missing-part detection and reporting      │
└────────────────────┬────────────────────────────┘
                     │  Parquet (merged docs)
                     ▼
┌─────────────────────────────────────────────────┐
│  3. reindex_patrimonio.py                       │
│     · Assign structured IDs (01-XX-XXXXX)       │
│     · Build source index map (100 collections)  │
│     · Generate chunked + merged configurations  │
└────────────────────┬────────────────────────────┘
                     │  HuggingFace-ready Parquet
                     ▼
┌─────────────────────────────────────────────────┐
│  4. metricas_traduccion.py                      │
│     · Count tokens (tiktoken cl100k_base)       │
│     · Measure throughput (tokens/s)             │
│     · Estimate full-run time                    │
└─────────────────────────────────────────────────┘
```

---

## Scripts

### `src/traduccion_clean.py`

The main stage. For each document:

- **Quality filter** — skips texts under 50 characters or with less than 80% printable characters
- **Smart chunking** — splits at paragraph boundaries, then at sentence boundaries if a paragraph is too long, and only forces a word-level split as a last resort. Avoids breaking on abbreviations (`fig.`, `vol.`, `Dr.`, `p.`, etc.) using a curated list of academic/Spanish abbreviations
- **Spanish detection** — scores the text on three weighted signals, all computed with regex:
  - Spanish function words (`el`, `la`, `que`, `por`, `también`…) — weight ×1
  - Spanish-exclusive characters (`ñ`, `¿`, `¡`, diacritics) — weight ×3
  - Morphological endings (`-ción`, `-mente`, `-ando`, `-idad`…) — weight ×2

  A density threshold of 15 markers per 1,000 characters reliably separates Spanish from non-Spanish passages without any external library. Heritage documents contain multilingual passages (Latin, Catalan, French…) that this filter cleanly skips
- **Batch translation** — pending chunks are grouped into batches of 16 and sent to Qwen3-14B via vLLM
- **Checkpointing** — every translated chunk is written to a checkpoint file immediately; the pipeline can resume from any interruption without reprocessing

**Model and generation parameters:**

| Parameter | Value |
|---|---|
| Model | Qwen3-14B |
| Inference engine | vLLM |
| Hardware | 4 × NVIDIA A100 |
| `tensor_parallel_size` | 4 |
| `max_model_len` | 40,960 tokens |
| `gpu_memory_utilization` | 0.89 |
| `temperature` | 0.7 · `top_p` 0.8 · `top_k` 20 |
| `max_tokens` | 4,096 |

Non-thinking mode (`enable_thinking=False`) is used to avoid unnecessary chain-of-thought reasoning tokens in the output.

**System prompt:**
```
You are a professional Spanish-to-English translator.
Translate the following Spanish text into English.
Rules:
1. Output ONLY the English translation, nothing else.
2. Do NOT add any commentary, explanation, or extra text.
3. Do NOT add content that is not in the original text.
4. Maintain academic tone and technical terminology.
5. Preserve all formatting (line breaks, special characters, etc.).
6. Your output must be SHORTER or EQUAL in length to the input.
```

---

### `src/merge_parts.py`

Reconstructs full documents from the chunked JSONL output.

- **Two-pass strategy:** Pass 1 streams the file line by line and groups chunk records by document ID (memory-efficient — never loads the full file). Pass 2 sorts each group by part number and concatenates with `\n`
- Detects and reports gaps in the chunk numbering (missing parts)
- Outputs a Parquet file via Polars with `row_group_size=1000` for efficient streaming reads

Usage:
```bash
python merge_parts.py input.jsonl output_merged.parquet
```

---

### `src/reindex_patrimonio.py`

Assigns the standardized ID scheme used in the published HuggingFace dataset and renames columns to `id`, `text_es`, `text_en`.

**ID format:**

| Configuration | Format | Example |
|---|---|---|
| `merged` | `01-{source:02d}-{doc:05d}` | `01-99-00042` |
| `chunked` | `01-{source:02d}-{doc:05d}-{chunk:03d}` | `01-99-00042-003` |

- Domain prefix `01` = Heritage domain in the ALIA corpus family
- Source index assigned alphabetically across 100 source collections (deterministic)
- All segments zero-padded to a fixed width derived from the actual dataset size
- Prints the full source-index map to stdout for use in the dataset card

---

### `src/metricas_traduccion.py`

Throughput and quality statistics for the translation run:

- Counts tokens with `tiktoken cl100k_base` for Spanish originals and English translations
- Breaks down chunks by type (spanish / mixed / english)
- Computes tokens/second and estimates total run time for the full 1.1B-token corpus

---

## Cluster execution (SLURM)

Each stage has a corresponding job script under `slurm/`. Paths are configured via environment variables — set `INPUT_PARQUET`, `OUTPUT_DIR`, `MODEL_PATH`, etc. before submitting, or edit the exports at the top of each script.

| Script | Stage | Resources |
|---|---|---|
| `run_trad_patrimonio.sh` | Translation | 4 × H100 GPU, 32 cores, 5-day walltime |
| `run_merge_patrimonio.sh` | Merge | 8 cores, 64 GB RAM, 1-day walltime |
| `run_reindexed.sh` | Reindex | 8 cores, 64 GB RAM, 1-day walltime |
| `run_metricas_token_s.sh` | Metrics | 8 cores, 3-hour walltime |

---

## Configuration

All paths are controlled via environment variables. No hardcoded cluster paths.

| Variable | Used in | Default | Description |
|---|---|---|---|
| `INPUT_PARQUET` | `traduccion_clean.py` | `data/ALIA-cultural-heritage-clean.parquet` | Input Parquet file |
| `MODEL_PATH` | `traduccion_clean.py`, `metricas_traduccion.py` | `$SCRATCH/models/Qwen3-14B` | Path to Qwen3-14B weights |
| `OUTPUT_DIR` | `traduccion_clean.py` | `output/results` | Directory for JSONL + checkpoint |
| `FINAL_OUTPUT_DIR` | `traduccion_clean.py` | `output/results` | Directory for final Parquet |
| `MERGED_INPUT` | `reindex_patrimonio.py` | `output/results/traduccion_patrimonio_clean_merged.parquet` | Merged Parquet input |
| `CHUNKED_INPUT` | `reindex_patrimonio.py` | `output/results/traduccion_patrimonio_clean.parquet` | Chunked Parquet input |
| `JSONL_PATH` | `metricas_traduccion.py` | `output/results/patrimonio_clean_traducido.jsonl` | JSONL for metrics |

---

## Dataset output

| Configuration | Rows | ES tokens | EN tokens | Size |
|---|---|---|---|---|
| `chunked` | 683,919 | ~1.08B | ~848M | ~2.6 GB Parquet (Snappy) |
| `merged` | 288,955 | ~1.08B | ~848M | ~2.8 GB Parquet (Snappy) |

English translations are on average ~22% shorter than the Spanish originals (compression ratio 0.78), consistent with Spanish being a more verbose language for technical/academic register.

The dataset covers 100 source collections including museum catalogues, regional heritage portals, archaeological journals, UNESCO records, and cultural heritage documentation from Spanish public institutions.

---

## Requirements

```bash
pip install -r requirements.txt
```

```
polars>=0.20
vllm>=0.4
transformers>=4.40
tiktoken>=0.7
```

A machine with CUDA-capable GPUs is required for the translation stage. The merge, reindex, and metrics stages run on CPU only.

---

## Project context

Developed at the **SINAI Research Group** (Intelligent Systems for Information Access), Universidad de Jaén, as part of the **ALIA project** (*Desarrollo de Modelos ALIA*), funded by the Ministerio para la Transformación Digital y de la Función Pública — EU NextGenerationEU.

The Heritage domain is one of three domains in the ALIA parallel corpus (alongside Legal-Administrative and Biomedical). This pipeline covers the full data processing chain from raw Spanish documents to a published HuggingFace dataset.

- [SINAI Research Group](https://sinai.ujaen.es)
- [ALIA-UJA Project](https://github.com/sinai-uja/ALIA-UJA)
- License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
