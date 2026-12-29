#!/usr/bin/env bash
# Download all raw brainrot datasets into data/raw/. Resumable; safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
HF=https://huggingface.co/datasets
mkdir -p "$RAW/brainrot" "$RAW/ud" "$RAW/shitpost"

get() { curl -sS -L --retry 3 -C - "$1" -o "$2"; echo "  -> $2"; }

# --- curated Gen Alpha brainrot datasets ---
get "$HF/shvn22k/brainrot-dataset/resolve/main/train.jsonl"        "$RAW/brainrot/shvn_train.jsonl"
get "$HF/shvn22k/brainrot-dataset/resolve/main/validation.jsonl"   "$RAW/brainrot/shvn_val.jsonl"
get "$HF/Andy-ML-And-AI/gen-alpha-brainrot/resolve/main/dataset.jsonl" "$RAW/brainrot/genalpha_andy.jsonl"
get "$HF/grenishrai/brainrot-conversation/resolve/main/data_min.jsonl" "$RAW/brainrot/grenishrai_conv.jsonl"
get "$HF/svshrithik12/brainrot/resolve/main/brainrot-training-dataset.jsonl" "$RAW/brainrot/svshrithik.jsonl"
get "$HF/GoofyLM/Brainrot-xK-large/resolve/main/gena_brainrot_dataset.csv" "$RAW/brainrot/goofy_xk_large.csv"
get "$HF/GoofyLM/Brainrot-xK/resolve/main/genz_brainrot_dataset.csv"      "$RAW/brainrot/goofy_xk.csv"
get "$HF/projolx/genz_brainrot_dataset/resolve/main/genz_dataset_cleaned_1.csv" "$RAW/brainrot/projolx_genz.csv"
get "$HF/MLBtrio/genz-slang-dataset/resolve/main/all_slangs.csv" "$RAW/brainrot/genz_slang.csv"

# --- slang + unfiltered internet slop for scale ---
get "$HF/georgiyozhegov/urbandictionary/resolve/main/urbandictionary-join-2025-04-20-22:44:35.413022.jsonl" "$RAW/ud/urban_dict.jsonl"
get "$HF/simonko912/chan-shitpost-2.5/resolve/main/chat_dataset.parquet" "$RAW/shitpost/chan25.parquet"
get "$HF/simonko912/chan-shitpost-3/resolve/main/chan3.jsonl" "$RAW/shitpost/chan3.jsonl"

echo "Done. Raw data in $RAW"
