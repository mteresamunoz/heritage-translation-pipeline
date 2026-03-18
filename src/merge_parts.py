import json
import sys
from collections import defaultdict
from pathlib import Path
import polars as pl


def find_gaps(part_numbers: list[int]) -> list[int]:
    """Returns missing part numbers within the min-max range found."""
    if not part_numbers:
        return []
    full_range = set(range(min(part_numbers), max(part_numbers) + 1))
    return sorted(full_range - set(part_numbers))


def merge_parts(input_path: str, output_path: str):
    """
    Memory-efficient merge for large JSONL files using Polars.

    Strategy:
      - Pass 1: read line by line, store only the 5 needed fields in a dict.
      - Pass 2: sort by part, concatenate texts, detect gaps.
      - Build a Polars DataFrame and write to Parquet (snappy).
    """

    # -- Pass 1: read line by line, keep only needed fields ----------------
    # groups: { base_id: [(part_int, text_original, text_traducido, source_id), ...] }
    groups: dict[str, list] = defaultdict(list)

    print(f"[Pass 1] Reading '{input_path}' ...")
    malformed = 0
    total     = 0

    with open(input_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                malformed += 1
                print(f"  [WARNING] Malformed line {line_num}: {e}")
                continue

            groups[row["id"]].append((
                int(row["part"]),
                row.get("text_original",  ""),
                row.get("text_traducido", ""),
                row.get("source_id",      ""),
            ))
            total += 1

            if line_num % 100_000 == 0:
                print(f"  ... {line_num:,} lines read ({len(groups):,} unique IDs so far)")

    print(f"\n[Pass 1] Done. {total:,} valid rows | {malformed} malformed | {len(groups):,} unique IDs\n")

    # -- Pass 2: sort, detect gaps, merge ----------------------------------
    print("[Pass 2] Merging parts ...")

    ids            = []
    texts_original = []
    texts_trad     = []
    source_ids     = []
    docs_with_gaps = []

    for i, (base_id, parts) in enumerate(groups.items(), 1):
        parts_sorted = sorted(parts, key=lambda t: t[0])   # sort by part number
        part_numbers = [t[0] for t in parts_sorted]

        gaps = find_gaps(part_numbers)
        if gaps:
            docs_with_gaps.append((base_id, part_numbers, gaps))

        sep = "\n"
        ids.append(base_id)
        texts_original.append(sep.join(t[1] for t in parts_sorted))
        texts_trad.append(    sep.join(t[2] for t in parts_sorted))
        source_ids.append(parts_sorted[0][3])

        if i % 10_000 == 0:
            print(f"  ... {i:,} / {len(groups):,} documents merged")

    del groups  # free memory before building the DataFrame

    print(f"\n[Pass 2] Done. {len(ids):,} documents merged.\n")

    # -- Report gaps -------------------------------------------------------
    if docs_with_gaps:
        print(f"[WARNING] {len(docs_with_gaps)} document(s) have missing parts:\n")
        for base_id, found, gaps in docs_with_gaps:
            print(f"  ID      : {base_id}")
            print(f"  Found   : {found}")
            print(f"  Missing : {gaps}\n")
    else:
        print("No missing parts detected. All documents are complete.\n")

    # -- Build Polars DataFrame and write Parquet --------------------------
    print(f"[Write] Saving Parquet to '{output_path}' ...")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pl.DataFrame({
        "id":             ids,
        "text_original":  texts_original,
        "text_traducido": texts_trad,
        "source_id":      source_ids,
    })

    df.write_parquet(
        output_path,
        compression="snappy",
        row_group_size=1000,
    )

    size_mb = output_path.stat().st_size / 1024**2
    print(f"[Write] Done.")
    print(f"        Rows      : {len(df):,}")
    print(f"        Columns   : {df.columns}")
    print(f"        File size : {size_mb:.1f} MB")
    print(f"\nPolars schema:\n{df.schema}")


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) == 3:
        input_file  = sys.argv[1]
        output_file = sys.argv[2]
    elif len(sys.argv) == 2:
        input_file  = sys.argv[1]
        output_file = str(Path(input_file).stem) + "_merged.parquet"
    else:
        print("Usage: merge_parts.py <input.jsonl> [output.parquet]")
        print("       input.jsonl   — JSONL with translated chunks")
        print("       output.parquet — (optional) output path, defaults to <input>_merged.parquet")
        sys.exit(1)

    merge_parts(input_file, output_file)
