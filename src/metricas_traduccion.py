#!/usr/bin/env python3
"""
Métricas de traducción patrimonio
Calcula tokens, tokens/s, chunks y documentos completos
"""

import json
import os
from collections import defaultdict
from transformers import AutoTokenizer

# ==================== CONFIGURACIÓN ====================
JSONL_PATH = os.environ.get("JSONL_PATH", "output/results/patrimonio_clean_traducido.jsonl")
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(os.environ.get("SCRATCH", "."), "models/Qwen3-14B"))
TIEMPO_TOTAL_SEGUNDOS = 3 * 60 * 60  # 3 horas = 10800 segundos

# ==================== CARGAR TOKENIZADOR ====================
print("Cargando tokenizador Qwen3-14B...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
print("Tokenizador cargado.\n")

# ==================== INICIALIZAR CONTADORES ====================
# Tokens
tokens_original_spanish = 0
tokens_traduccion_spanish = 0
tokens_traduccion_mixed = 0

# Chunks
chunks_spanish = 0
chunks_mixed = 0
chunks_english = 0
chunks_total = 0

# Para documentos completos: {doc_id: {'partes_encontradas': set(), 'total_partes': int, 'tipos': set()}}
documentos = defaultdict(lambda: {'partes_encontradas': set(), 'total_partes': 0, 'tipos': set()})

# ==================== PROCESAR JSONL ====================
print(f"Procesando {JSONL_PATH}...")
print("Esto puede tardar unos minutos...\n")

with open(JSONL_PATH, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if not line.strip():
            continue
        
        row = json.loads(line)
        
        tipo = row.get('tipo', '')
        original = row.get('original', '')
        traduccion = row.get('traduccion', '')
        part = row.get('part', '1/1')
        row_id = row.get('id', '')
        
        # Extraer doc_id base (quitar _part_X)
        if '_part_' in row_id:
            doc_id = row_id.rsplit('_part_', 1)[0]
        else:
            doc_id = row_id
        
        # Extraer número de parte y total
        try:
            part_num, total_partes = part.split('/')
            part_num = int(part_num)
            total_partes = int(total_partes)
        except:
            part_num = 1
            total_partes = 1
        
        # Registrar documento
        documentos[doc_id]['partes_encontradas'].add(part_num)
        documentos[doc_id]['total_partes'] = max(documentos[doc_id]['total_partes'], total_partes)
        documentos[doc_id]['tipos'].add(tipo)
        
        # Contar chunks por tipo
        chunks_total += 1
        if tipo == 'spanish':
            chunks_spanish += 1
            # Tokenizar original y traducción
            tokens_original_spanish += len(tokenizer.encode(original))
            tokens_traduccion_spanish += len(tokenizer.encode(traduccion))
        elif tipo == 'mixed':
            chunks_mixed += 1
            tokens_traduccion_mixed += len(tokenizer.encode(traduccion))
        elif tipo == 'english':
            chunks_english += 1
        
        # Progreso cada 1000 líneas
        if (i + 1) % 1000 == 0:
            print(f"  Procesadas {i + 1} líneas...")

print(f"\nTotal líneas procesadas: {chunks_total}\n")

# ==================== CALCULAR DOCUMENTOS COMPLETOS ====================
docs_completos_total = 0
docs_completos_spanish = 0

for doc_id, info in documentos.items():
    partes_encontradas = len(info['partes_encontradas'])
    total_esperado = info['total_partes']
    
    # Documento completo si tiene todas las partes
    if partes_encontradas == total_esperado:
        docs_completos_total += 1
        # Documento completo solo spanish: TODAS sus partes son spanish
        if info['tipos'] == {'spanish'}:
            docs_completos_spanish += 1

# ==================== CALCULAR TOKENS/S ====================
tokens_modelo = tokens_traduccion_spanish + tokens_traduccion_mixed  # Solo los que pasan por el modelo
tokens_s_spanish = tokens_traduccion_spanish / TIEMPO_TOTAL_SEGUNDOS
tokens_s_modelo = tokens_modelo / TIEMPO_TOTAL_SEGUNDOS

# ==================== MOSTRAR RESULTADOS ====================
print("=" * 70)
print("MÉTRICAS DE TRADUCCIÓN")
print("=" * 70)

print("\n--- TOKENS (tipo 'spanish') ---")
print(f"  Tokens [original]:    {tokens_original_spanish:,}")
print(f"  Tokens [traduccion]:  {tokens_traduccion_spanish:,}")

print("\n--- TOKENS/S (throughput del modelo) ---")
print(f"  Solo 'spanish':           {tokens_s_spanish:,.2f} tokens/s")
print(f"  'spanish' + 'mixed':      {tokens_s_modelo:,.2f} tokens/s")
print(f"  (Basado en {TIEMPO_TOTAL_SEGUNDOS:,} segundos = 3 horas)")

print("\n--- CHUNKS ---")
print(f"  Tipo 'spanish':  {chunks_spanish:,}")
print(f"  Tipo 'mixed':    {chunks_mixed:,}")
print(f"  Tipo 'english':  {chunks_english:,}")
print(f"  TOTAL:           {chunks_total:,}")

print("\n--- DOCUMENTOS COMPLETOS ---")
print(f"  Todos los tipos:    {docs_completos_total:,}")
print(f"  Solo tipo 'spanish': {docs_completos_spanish:,}")
print(f"  (Total documentos únicos en el archivo: {len(documentos):,})")

print("\n--- ESTIMACIÓN TIEMPO TOTAL (1.1B tokens) ---")
TOKENS_TOTALES_A_TRADUCIR = 1_100_000_000  # 1.1B tokens

if tokens_s_modelo > 0:
    segundos_estimados = TOKENS_TOTALES_A_TRADUCIR / tokens_s_modelo
    horas_estimadas = segundos_estimados / 3600
    dias_estimados = horas_estimadas / 24
    print(f"  Tokens totales a traducir: {TOKENS_TOTALES_A_TRADUCIR:,}")
    print(f"  Throughput actual:         {tokens_s_modelo:,.2f} tokens/s")
    print(f"  Tiempo estimado:           {segundos_estimados:,.0f} segundos")
    print(f"                             {horas_estimadas:,.1f} horas")
    print(f"                             {dias_estimados:,.1f} días")
else:
    print("  No se puede estimar (throughput = 0)")

print("\n" + "=" * 70)
print("FIN")
print("=" * 70)
