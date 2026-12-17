import os
from pathlib import Path

from .paths import HF_HUB_CACHE, OPENBMB_DATASET, CONFIGS
from huggingface_hub import scan_cache_dir
from datasets import load_dataset
import yaml
cache = scan_cache_dir(HF_HUB_CACHE)

for repo in cache.repos:
    if repo.repo_id == "openbmb/Ultra-FineWeb":
        rev = [revision for revision in repo.revisions if revision.commit_hash == "02c85641e3d19a854be2e09139c25adaa9518063"][0]
        break

snapshot = rev.snapshot_path

parquet_files = sorted(snapshot.rglob("*.parquet"))
parquet_files = [str(file) for file in parquet_files]
LOADED_DATASET = load_dataset(
    "parquet",
    data_files=parquet_files,
    split="train",
    streaming=True
)
