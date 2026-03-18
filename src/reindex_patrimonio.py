"""
Reindexación de los .parquet de Heritage (dominio 01).

Genera dos nuevos .parquet con columnas: id | text_es | text_en
  - merged:  id = 01-{source_idx}-{doc_idx}
  - chunked: id = 01-{source_idx}-{doc_idx}-{chunk_idx}

Los source_idx de cada revista se imprimen en stdout para el .out de SLURM.
Los ficheros originales NO se modifican.
"""

import os
import polars as pl
from datetime import datetime

# ── Configuración ──────────────────────────────────────────────
# Configura las rutas de entrada/salida mediante variables de entorno,
# o modifica los valores por defecto para tu entorno.
MERGED_INPUT  = os.environ.get("MERGED_INPUT",  "output/results/traduccion_patrimonio_clean_merged.parquet")
CHUNKED_INPUT = os.environ.get("CHUNKED_INPUT", "output/results/traduccion_patrimonio_clean.parquet")

OUTPUT_DIR     = os.environ.get("OUTPUT_DIR", "output/results/reindexed")
MERGED_OUTPUT  = os.path.join(OUTPUT_DIR, "heritage_merged.parquet")
CHUNKED_OUTPUT = os.path.join(OUTPUT_DIR, "heritage_chunked.parquet")

DOMAIN_PREFIX  = "01"
# ───────────────────────────────────────────────────────────────


def zpad(n: int, total: int) -> str:
    """Zeropadea n según cuántos dígitos necesita total-1."""
    width = max(1, len(str(total - 1)))
    return str(n).zfill(width)


def print_section(title: str):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


def build_source_map(source_ids: list) -> tuple:
    """Devuelve {source_id: idx} y el total de sources únicas."""
    unique = sorted(set(source_ids))  # orden determinista alfabético
    return {s: i for i, s in enumerate(unique)}, len(unique)


# ─────────────────────────────────────────────────────────────
# MERGED
# ─────────────────────────────────────────────────────────────
def process_merged(source_map: dict, n_sources: int) -> pl.DataFrame:
    print_section("Procesando MERGED")
    df = pl.read_parquet(MERGED_INPUT)
    print(f"  Filas cargadas: {df.height:,}")

    # Máximo de docs por source (zeropadding global)
    docs_per_source = (
        df.group_by("source_id")
        .agg(pl.len().alias("n_docs"))
        ["n_docs"]
        .to_list()
    )
    max_docs = max(docs_per_source)

    rows = []
    for (source_id,), group in df.sort(["source_id", "id"]).group_by("source_id", maintain_order=True):
        s_idx = source_map[source_id]
        s_pad = zpad(s_idx, n_sources)
        for doc_idx, row in enumerate(group.iter_rows(named=True)):
            d_pad = zpad(doc_idx, max_docs)
            new_id = f"{DOMAIN_PREFIX}{s_pad}{d_pad}"
            rows.append({
                "id":      new_id,
                "text_es": row["text_original"],
                "text_en": row["text_traducido"],
            })

    result = pl.DataFrame(rows, schema={"id": pl.Utf8, "text_es": pl.Utf8, "text_en": pl.Utf8})
    print(f"  Filas procesadas: {result.height:,}")
    return result


# ─────────────────────────────────────────────────────────────
# CHUNKED
# ─────────────────────────────────────────────────────────────
def process_chunked(source_map: dict, n_sources: int) -> pl.DataFrame:
    print_section("Procesando CHUNKED")
    df = pl.read_parquet(CHUNKED_INPUT)
    print(f"  Filas cargadas: {df.height:,}")

    # Máximo de docs por source (global)
    docs_per_source = (
        df.select(["source_id", "id"])
        .unique()
        .group_by("source_id")
        .agg(pl.len().alias("n_docs"))
        ["n_docs"]
        .to_list()
    )
    max_docs = max(docs_per_source)

    # Máximo de chunks por documento (global)
    chunks_per_doc = (
        df.group_by("id")
        .agg(pl.len().alias("n_chunks"))
        ["n_chunks"]
        .to_list()
    )
    max_chunks = max(chunks_per_doc)

    rows = []
    df_sorted = df.sort(["source_id", "id", "part"])

    for (source_id,), s_group in df_sorted.group_by("source_id", maintain_order=True):
        s_idx = source_map[source_id]
        s_pad = zpad(s_idx, n_sources)
        s_group_sorted = s_group.sort(["id", "part"])
        for doc_idx, ((doc_id,), d_group) in enumerate(s_group_sorted.group_by("id", maintain_order=True)):
            d_pad = zpad(doc_idx, max_docs)
            d_group_sorted = d_group.sort("part")
            for chunk_idx, row in enumerate(d_group_sorted.iter_rows(named=True)):
                c_pad = zpad(chunk_idx, max_chunks)
                new_id = f"{DOMAIN_PREFIX}{s_pad}{d_pad}{c_pad}"
                rows.append({
                    "id":      new_id,
                    "text_es": row["text_original"],
                    "text_en": row["text_traducido"],
                })

    result = pl.DataFrame(rows, schema={"id": pl.Utf8, "text_es": pl.Utf8, "text_en": pl.Utf8})
    print(f"  Filas procesadas: {result.height:,}")
    return result


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print(f"\n{'='*55}")
    print(f"  REINDEXACIÓN HERITAGE (dominio {DOMAIN_PREFIX})")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*55}")

    # Construir source_map desde el merged (referencia canónica)
    df_merged_raw = pl.read_parquet(MERGED_INPUT)
    source_map, n_sources = build_source_map(df_merged_raw["source_id"].to_list())

    # ── Imprimir tabla source_idx para el HuggingFace card ──
    print_section(f"SOURCE INDEX MAP  ({n_sources} revistas)")
    print(f"  {'source_idx':>12}  source_id")
    print(f"  {'─'*12}  {'─'*40}")
    for source_id, idx in sorted(source_map.items(), key=lambda x: x[1]):
        pad = zpad(idx, n_sources)
        print(f"  {pad:>12}  {source_id}")

    # ── Procesar ficheros ──
    df_merged  = process_merged(source_map, n_sources)
    df_chunked = process_chunked(source_map, n_sources)

    # ── Guardar ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print_section("Guardando ficheros")
    df_merged.write_parquet(MERGED_OUTPUT)
    print(f"  Merged  → {MERGED_OUTPUT}")
    df_chunked.write_parquet(CHUNKED_OUTPUT)
    print(f"  Chunked → {CHUNKED_OUTPUT}")

    print(f"\n{'='*55}")
    print(f"  FIN  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
