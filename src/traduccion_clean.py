#!/usr/bin/env python3
"""
Pipeline traducción patrimonio CLEAN: ES→EN
Fuente: ALIA-cultural-heritage-clean.parquet (único archivo)
Detección de idioma: heurística regex mejorada (sin dependencias externas)
Solo output: chunks detectados como español, traducidos al inglés
Modelo: Qwen3-14B · 4×A100 · tensor_parallel_size=4
Checkpoint por chunks para reanudación segura
"""

import polars as pl
import json
import re
import os
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from pathlib import Path
import time
from typing import List
# ==================== CONFIGURACIÓN ====================

# ENTRADA: parquet único con todas las revistas
# Configura INPUT_PARQUET con la ruta a tu archivo de entrada, o establece
# la variable de entorno INPUT_PARQUET antes de ejecutar.
INPUT_PARQUET = Path(os.environ.get("INPUT_PARQUET", "data/ALIA-cultural-heritage-clean.parquet"))

# MODELO: ruta local al modelo descargado, o nombre HuggingFace ("Qwen/Qwen3-14B")
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(os.environ.get("SCRATCH", "."), "models/Qwen3-14B"))

# CHUNKS: 2560 tokens — buen balance entre calidad y throughput con vLLM batching
MAX_CHUNK_TOKENS = 2560

# OUTPUT
# JSONL y checkpoint → directorio temporal rápido (ej. $SCRATCH en cluster HPC)
SCRATCH_OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "output/results"))
OUTPUT_JSONL = SCRATCH_OUTPUT_DIR / "patrimonio_clean_traducido.jsonl"
CHECKPOINT_FILE = SCRATCH_OUTPUT_DIR / "chunks_clean_procesados.txt"

# Parquet final → directorio persistente
FINAL_OUTPUT_DIR = Path(os.environ.get("FINAL_OUTPUT_DIR", "output/results"))
OUTPUT_PARQUET = FINAL_OUTPUT_DIR / "traduccion_patrimonio_clean.parquet"

# BATCH SIZE para traducción con vLLM
TRANSLATION_BATCH_SIZE = 16

# TEST MODE: True para probar con pocos documentos
TEST_MODE = False
TEST_N_DOCS = 50  # Nº docs en modo test

print("=" * 70)
print("Pipeline Traducción Patrimonio CLEAN: ES→EN")
print("Detección de idioma: heurística regex mejorada | Solo chunks en español")
print("Modelo: Qwen3-14B · 4×A100")
print("=" * 70)


# ==================== CHECKPOINT ====================
chunks_procesados = set()
if CHECKPOINT_FILE.exists():
    with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as cp:
        for line in cp:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                source_id, doc_id, part_num = parts
                chunks_procesados.add((source_id, doc_id, int(part_num)))
    print(f"Checkpoint: {len(chunks_procesados)} chunks ya procesados")


# ==================== MODELO ====================
print(f"\nCargando modelo: {MODEL_PATH}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if not tokenizer.pad_token:
    tokenizer.pad_token = tokenizer.eos_token

llm = LLM(
    model=MODEL_PATH,
    max_model_len=40960,           # Grande para evitar error con prompts largos
    gpu_memory_utilization=0.89,
    max_num_batched_tokens=110592,  # Conservador: max_model_len es mayor, no saturar VRAM
    tensor_parallel_size=4,         # 4×A100
    trust_remote_code=True,
    download_dir=os.environ.get('HF_HOME', os.path.join(os.environ.get('SCRATCH', '.'), '.cache/huggingface'))
)

# Parámetros de generación — Qwen3 non-thinking mode
sparams = SamplingParams(
    temperature=0.7,
    max_tokens=4096,   # Suficiente para traducir un chunk de 2560 tokens
    top_p=0.8,
    top_k=20,
    min_p=0.0,
)

print("Modelo cargado\n")


# ==================== FUNCIONES ====================

def es_texto_valido(text: str) -> bool:
    """Verifica si el texto tiene contenido suficiente y legible."""
    if not text or len(text.strip()) < 50:
        return False
    printable_ratio = sum(c.isprintable() or c.isspace() for c in text) / len(text)
    return printable_ratio > 0.8


def es_texto_spanish(text: str) -> bool:
    """
    Detecta si un chunk es predominantemente español.
    Usa densidad de marcadores españoles por cada 1000 caracteres.
    No necesita comparar con otros idiomas.
    Returns: True si es español, False en caso contrario.
    """
    sample = text[:3000] if len(text) > 3000 else text
    sample_lower = sample.lower()
    sample_len = len(sample.strip())

    if sample_len < 50:
        return False

    # --- Marcadores de español ---

    # Palabras funcionales muy frecuentes en español
    es_words = len(re.findall(
        r'\b(el|la|los|las|un|una|unos|unas|del|al|que|por|para|con|como|'
        r'más|pero|sino|su|sus|este|esta|estos|estas|ese|esa|esos|esas|'
        r'son|fue|sido|ser|estar|está|están|estaba|hay|han|ha|había|'
        r'año|años|entre|desde|hasta|sobre|también|donde|cuando|'
        r'porque|aunque|según|durante|mediante|tras|hacia|ante|'
        r'todo|todos|toda|todas|otro|otra|otros|otras|'
        r'muy|ya|así|aquí|después|antes|bien|puede|pueden|'
        r'se|le|lo|nos|me|te|les|ello|ella|ellos|ellas|'
        r'sin|ni|no|sí|cada|cual|quien|cuyo)\b',
        sample_lower
    ))

    # Caracteres exclusivos del español (ñ, ¿, ¡ son casi 100% español)
    es_chars = len(re.findall(r'[áéíóúñü¿¡]', sample_lower))

    # Terminaciones morfológicas típicas españolas
    es_endings = len(re.findall(
        r'\b\w+(ción|sión|mente|ando|endo|iendo|ería|idad|imiento|amiento|anza|encia|ncia|oso|osa|izar)\b',
        sample_lower
    ))

    # Score total ponderado
    es_score = es_words + (es_chars * 3) + (es_endings * 2)

    # Densidad: marcadores por cada 1000 caracteres
    density = (es_score / sample_len) * 1000

    # Umbral: un texto español típico tiene densidad ~30-80+
    # Un texto en otro idioma raramente supera 8-10
    return density > 15

def smart_chunk_by_paragraphs(text: str, max_tokens: int) -> List[str]:
    """
    Divide texto en chunks respetando párrafos y límite de tokens.
    Si un párrafo excede el límite, lo divide por frases de forma inteligente,
    evitando cortar en abreviaturas (fig., vol., Dr., p., etc.).
    """
    # Limpia espacios excesivos pero preserva estructura de párrafos
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    paragraphs = re.split(r'\n\s*\n', text)

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para or len(para) < 20:
            continue

        test_chunk = current_chunk + "\n\n" + para if current_chunk else para

        if len(test_chunk) > max_tokens * 4:
            num_tokens = max_tokens + 1
        else:
            num_tokens = len(tokenizer.encode(test_chunk))

        if num_tokens <= max_tokens:
            current_chunk = test_chunk
        else:
            # Guardar chunk actual
            if current_chunk:
                chunks.append(current_chunk.strip())

            # Si el párrafo solo ya excede el límite, dividir por frases
            if len(para) > max_tokens * 4 or len(tokenizer.encode(para)) > max_tokens:
                sentences = split_sentences_smart(para)
                temp_chunk = ""

                for sent in sentences:
                    test_sent = temp_chunk + " " + sent if temp_chunk else sent
                    if len(test_sent) <= max_tokens * 4 and len(tokenizer.encode(test_sent)) <= max_tokens:
                        temp_chunk = test_sent
                    else:
                        if temp_chunk:
                            chunks.append(temp_chunk.strip())
                        # Si una sola frase excede el límite, forzar corte por palabras
                        if len(sent) > max_tokens * 4 or len(tokenizer.encode(sent)) > max_tokens:
                            sub_chunks = force_split_by_tokens(sent, max_tokens)
                            for sc in sub_chunks[:-1]:
                                chunks.append(sc.strip())
                            temp_chunk = sub_chunks[-1] if sub_chunks else ""
                        else:
                            temp_chunk = sent

                current_chunk = temp_chunk
            else:
                current_chunk = para

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


# Abreviaturas comunes en textos académicos españoles e ingleses
# que llevan punto pero NO indican fin de frase
_ABBREVIATIONS = {
    # Español académico
    'fig', 'figs', 'tab', 'vol', 'vols', 'núm', 'num', 'nº',
    'p', 'pp', 'pág', 'págs', 'cap', 'art', 'arts',
    'ed', 'eds', 'trad', 'coord', 'comp', 'dir',
    'op', 'cit', 'ibid', 'ibíd', 'cf', 'cfr', 'vid', 'apud',
    'etc', 'aprox', 'máx', 'mín',
    # Títulos
    'dr', 'dra', 'sr', 'sra', 'srta', 'prof', 'ing',
    'lic', 'arq', 'abog',
    # Inglés académico
    'et', 'al', 'no', 'nos', 'dept', 'div',
    'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec',
    # Unidades y medidas
    'km', 'cm', 'mm', 'ha', 'ca', 'approx',
    # Siglos y números romanos frecuentes
    'ss', 'sig', 'sigs',
}


def split_sentences_smart(text: str) -> List[str]:
    """
    Divide texto en frases de forma inteligente:
    - Solo corta en punto/!/? seguido de espacio y MAYÚSCULA (inicio real de frase)
    - No corta después de abreviaturas conocidas (fig., vol., Dr., p., etc.)
    - No corta en puntos dentro de números (3.14) o rangos (pp. 23-45)
    """
    # Patrón: punto/!/? + espacio(s) + letra mayúscula
    # Pero NO si antes del punto hay una abreviatura conocida
    #
    # Estrategia: buscar todos los posibles puntos de corte y filtrar
    sentences = []
    last_cut = 0

    # Busca: [.!?] seguido de espacio(s) y mayúscula
    for match in re.finditer(r'([.!?])\s+([A-ZÁÉÍÓÚÑÜ])', text):
        pos_punto = match.start()  # posición del . ! ?
        char_punto = match.group(1)

        # Si es ! o ? → siempre es fin de frase
        if char_punto in ('!', '?'):
            cut_pos = match.start(2)  # cortar justo antes de la mayúscula
            sentences.append(text[last_cut:cut_pos].strip())
            last_cut = cut_pos
            continue

        # Si es punto → verificar que no sea abreviatura
        # Extraer la palabra justo antes del punto
        before_dot = text[max(0, pos_punto - 50):pos_punto]
        word_match = re.search(r'(\w+)$', before_dot)

        if word_match:
            word_before = word_match.group(1).lower()

            # Es abreviatura conocida → NO cortar
            if word_before in _ABBREVIATIONS:
                continue

            # Es una sola letra (inicial) → NO cortar (ej: "J. García")
            if len(word_before) == 1:
                continue

            # Hay un número justo antes → NO cortar (ej: "3.5 metros")
            if word_before.isdigit():
                continue

        # Es un punto legítimo de fin de frase → cortar
        cut_pos = match.start(2)
        sentences.append(text[last_cut:cut_pos].strip())
        last_cut = cut_pos

    # Añadir el resto del texto
    remaining = text[last_cut:].strip()
    if remaining:
        sentences.append(remaining)

    # Si no se encontraron cortes, devolver el texto entero
    if not sentences:
        return [text]

    return sentences


def force_split_by_tokens(text: str, max_tokens: int) -> List[str]:
    """
    Último recurso: si una sola frase excede max_tokens,
    corta por palabras respetando el límite de tokens.
    """
    words = text.split()
    sub_chunks = []
    current = ""

    for word in words:
        test = current + " " + word if current else word
        if len(tokenizer.encode(test)) <= max_tokens:
            current = test
        else:
            if current:
                sub_chunks.append(current.strip())
            current = word

    if current.strip():
        sub_chunks.append(current.strip())

    return sub_chunks


def generar_prompt_traduccion(chunk: str) -> str:
    """
    Genera el prompt de traducción ES→EN usando el chat template de Qwen3
    con enable_thinking=False para evitar razonamiento innecesario.
    El system prompt es explícito: SOLO traducir, sin añadir nada.
    """
    SYSTEM_PROMPT = (
        "You are a professional Spanish-to-English translator. "
        "Translate the following Spanish text into English. "
        "Rules:\n"
        "1. Output ONLY the English translation, nothing else.\n"
        "2. Do NOT add any commentary, explanation, or extra text.\n"
        "3. Do NOT add content that is not in the original text.\n"
        "4. Maintain academic tone and technical terminology.\n"
        "5. Preserve all formatting (line breaks, special characters, etc.).\n"
        "6. Your output must be SHORTER or EQUAL in length to the input. "
        "Never produce a longer output than the source text."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": chunk}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False  # Qwen3 non-thinking mode
    )
    return prompt


def traducir_batch(chunks: List[str]) -> List[str]:
    """
    Traduce un batch de chunks (todos en español).
    Returns: Lista de traducciones al inglés.
    """
    if not chunks:
        return []

    prompts = [generar_prompt_traduccion(c) for c in chunks]
    outputs = llm.generate(prompts, sparams)

    resultados = []
    for i, output in enumerate(outputs):
        texto_generado = output.outputs[0].text.strip()
        # Si la generación falla o está vacía, mantener original
        if texto_generado:
            resultados.append(texto_generado)
        else:
            resultados.append(chunks[i])

    return resultados


# ==================== PROCESAMIENTO PRINCIPAL ====================
SCRATCH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FINAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

jsonl_file = open(OUTPUT_JSONL, 'a', encoding='utf-8')
checkpoint_file = open(CHECKPOINT_FILE, 'a', encoding='utf-8')

stats = {
    'docs_total': 0,
    'docs_sin_texto': 0,
    'chunks_total': 0,
    'chunks_spanish': 0,
    'chunks_traducidos': 0,
    'chunks_other_lang': 0,
    'chunks_ya_procesados': 0,
}
start_time = time.time()

# ==================== LEER PARQUET ====================
print(f"Leyendo: {INPUT_PARQUET}")
df = pl.read_parquet(INPUT_PARQUET)
print(f"Total documentos: {len(df):,}")
print(f"Columnas: {df.columns}")
print(f"Revistas únicas (source_id): {df['source_id'].n_unique()}")

if TEST_MODE:
    df = df.head(TEST_N_DOCS)
    print(f"[TEST MODE] Procesando solo {TEST_N_DOCS} documentos")

print("=" * 70)

# ==================== PROCESAR DOCUMENTOS ====================
# Procesamos en lotes de filas del dataframe para no saturar memoria
ROW_BATCH_SIZE = 10

for row_start in range(0, len(df), ROW_BATCH_SIZE):
    batch_df = df.slice(row_start, ROW_BATCH_SIZE)

    # Buffers para acumular chunks a traducir
    pending_chunks = []
    pending_metadata = []

    for row in batch_df.iter_rows(named=True):
        doc_id = str(row['id'])
        source_id = str(row['source_id']) if row['source_id'] is not None else "unknown"
        full_text = str(row['text']) if row['text'] is not None else ""

        stats['docs_total'] += 1

        # Validar texto
        if not es_texto_valido(full_text):
            stats['docs_sin_texto'] += 1
            continue

        # Dividir en chunks inteligentes
        chunks = smart_chunk_by_paragraphs(full_text, MAX_CHUNK_TOKENS)

        if not chunks:
            stats['docs_sin_texto'] += 1
            continue

        total_parts = len(chunks)

        for j, chunk in enumerate(chunks):
            part_num = j + 1
            stats['chunks_total'] += 1

            # SKIP si ya procesado (checkpoint)
            if (source_id, doc_id, part_num) in chunks_procesados:
                stats['chunks_ya_procesados'] += 1
                continue

            # Detectar si es español con heurística mejorada
            is_spanish = es_texto_spanish(chunk)

            # Solo nos quedamos con español
            if not is_spanish:
                stats['chunks_other_lang'] += 1
                # Registrar en checkpoint para no reprocesar
                checkpoint_file.write(f"{source_id}\t{doc_id}\t{part_num}\n")
                checkpoint_file.flush()
                chunks_procesados.add((source_id, doc_id, part_num))
                continue

            stats['chunks_spanish'] += 1

            pending_chunks.append(chunk)
            pending_metadata.append({
                'doc_id': doc_id,
                'source_id': source_id,
                'part_num': part_num,
                'total_parts': total_parts,
                'original': chunk,
            })

            # Traducir cuando hay suficientes en el buffer
            if len(pending_chunks) >= TRANSLATION_BATCH_SIZE:
                traducciones = traducir_batch(pending_chunks)

                for meta, trad in zip(pending_metadata, traducciones):
                    result = {
                        'id': meta['doc_id'],
                        'id_part_X': f"{meta['doc_id']}_part_{meta['part_num']}",
                        'text_original': meta['original'],
                        'text_traducido': trad,
                        'source_id': meta['source_id'],
                        'part': meta['part_num'],
                    }
                    jsonl_file.write(json.dumps(result, ensure_ascii=False) + '\n')
                    jsonl_file.flush()

                    checkpoint_file.write(f"{meta['source_id']}\t{meta['doc_id']}\t{meta['part_num']}\n")
                    checkpoint_file.flush()
                    chunks_procesados.add((meta['source_id'], meta['doc_id'], meta['part_num']))

                    stats['chunks_traducidos'] += 1

                pending_chunks = []
                pending_metadata = []

                # Progreso
                if stats['chunks_traducidos'] % 100 == 0:
                    elapsed = time.time() - start_time
                    cps = stats['chunks_traducidos'] / elapsed if elapsed > 0 else 0
                    print(f"   Docs: {stats['docs_total']:,} | "
                          f"Chunks ES traducidos: {stats['chunks_traducidos']:,} | "
                          f"Otros idiomas: {stats['chunks_other_lang']:,} | "
                          f"Ya procesados: {stats['chunks_ya_procesados']:,} | "
                          f"{cps:.1f} chunks/s")

    # Procesar chunks restantes del batch de filas
    if pending_chunks:
        traducciones = traducir_batch(pending_chunks)

        for meta, trad in zip(pending_metadata, traducciones):
            result = {
                'id': meta['doc_id'],
                'id_part_X': f"{meta['doc_id']}_part_{meta['part_num']}",
                'text_original': meta['original'],
                'text_traducido': trad,
                'source_id': meta['source_id'],
                'part': meta['part_num'],
            }
            jsonl_file.write(json.dumps(result, ensure_ascii=False) + '\n')
            jsonl_file.flush()

            checkpoint_file.write(f"{meta['source_id']}\t{meta['doc_id']}\t{meta['part_num']}\n")
            checkpoint_file.flush()
            chunks_procesados.add((meta['source_id'], meta['doc_id'], meta['part_num']))

            stats['chunks_traducidos'] += 1

    # Progreso por batch de filas
    if stats['docs_total'] % 500 == 0 and stats['docs_total'] > 0:
        elapsed = time.time() - start_time
        pct = (row_start + ROW_BATCH_SIZE) / len(df) * 100
        print(f"\n[Progreso {pct:.1f}%] Docs: {stats['docs_total']:,} | "
              f"Chunks traducidos: {stats['chunks_traducidos']:,} | "
              f"Tiempo: {elapsed/60:.1f} min\n")


# Cerrar archivos
jsonl_file.close()
checkpoint_file.close()


# ==================== CONVERSIÓN FINAL: JSONL → Parquet ====================
print(f"\n{'='*70}")
print("Convirtiendo JSONL → Parquet final...")

if OUTPUT_JSONL.exists() and OUTPUT_JSONL.stat().st_size > 0:
    df_final = pl.read_ndjson(OUTPUT_JSONL)

    # Eliminar posibles duplicados (por si se reanudó mal)
    duplicados = len(df_final) - df_final.select('id_part_X').unique().shape[0]
    if duplicados > 0:
        print(f"Encontrados {duplicados} duplicados, eliminando...")
        df_final = df_final.unique(subset=['id_part_X'], keep='last')

    # Asegurar tipos correctos
    df_final = df_final.with_columns([
        pl.col('id').cast(pl.Utf8),
        pl.col('id_part_X').cast(pl.Utf8),
        pl.col('text_original').cast(pl.Utf8),
        pl.col('text_traducido').cast(pl.Utf8),
        pl.col('source_id').cast(pl.Utf8),
        pl.col('part').cast(pl.Int32),
    ])

    # Ordenar por id y part para que quede limpio
    df_final = df_final.sort(['id', 'part'])

    df_final.write_parquet(OUTPUT_PARQUET, compression='snappy')
    print(f"Parquet guardado: {OUTPUT_PARQUET}")
    print(f"Total filas: {len(df_final):,}")
    print(f"Columnas: {df_final.columns}")
else:
    print("No hay datos en el JSONL. Revisa si hubo chunks en español.")


# ==================== ESTADÍSTICAS FINALES ====================
elapsed = time.time() - start_time
cps = stats['chunks_traducidos'] / elapsed if elapsed > 0 else 0

print(f"\n{'='*70}")
print("COMPLETADO")
print(f"{'='*70}")
print(f"Documentos procesados:       {stats['docs_total']:,}")
print(f"Documentos sin texto válido: {stats['docs_sin_texto']:,}")
print(f"Chunks totales generados:    {stats['chunks_total']:,}")
print(f"Chunks español (heurística):  {stats['chunks_spanish']:,}")
print(f"Chunks traducidos (ES→EN):   {stats['chunks_traducidos']:,}")
print(f"Chunks otros idiomas (skip): {stats['chunks_other_lang']:,}")
print(f"Chunks ya procesados (ckpt): {stats['chunks_ya_procesados']:,}")
print(f"Velocidad:                   {cps:.1f} chunks/s")
print(f"Tiempo total:                {elapsed/60:.1f} min ({elapsed/3600:.2f} h)")
print(f"\nOutputs:")
print(f"  - JSONL (temporal):  {OUTPUT_JSONL}")
print(f"  - Checkpoint:        {CHECKPOINT_FILE}")
print(f"  - Parquet final:     {OUTPUT_PARQUET}")
print(f"{'='*70}\n")
