#!/usr/bin/env python
"""Build a small, representative sample of every dataset for submission.

The sample mirrors the layout of data/raw/, so the loaders in
partisan_classifier.data.loader work on it unchanged when data.raw_dir points
at <out>/raw. It contains:

  <out>/raw/article-bias-prediction/data/jsons/*.json         sampled original articles
  <out>/raw/article-bias-prediction/data/splits/media/*.tsv   official split files, filtered to the sample
  <out>/raw/qbias/<original name>.csv                         stratified Qbias sample
  <out>/raw/ood-secondary/<original name>.csv                 stratified Kaggle AllSides sample
  <out>/articles/articles.jsonl                               processed articles (input to extraction/features.py)
  <out>/articles/features.jsonl                               processed features (only with --features)
  <out>/SAMPLE_INFO.json                                      what was sampled, with which seed
  <out>/README.md                                             schemas and instructions for the full data

Sampling is stratified by label and spread across publishers (round-robin), so
even a small sample covers many outlets. The official train/valid/test
assignment is preserved, so the sample keeps the publisher-disjoint design.

Example (run from the project root):

  python scripts/make_sample_data.py --raw-dir data/raw --out data_samples \
      --features data/articles/features_v5.jsonl

With --features, article sampling is restricted to articles that already have
extracted features, so scripts/train_features.py and scripts/stack_features.py
run on the sample as well.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

LABELS = {0: "left", 1: "center", 2: "right"}
KAGGLE_MAP = {
    "left": "left",
    "leaning-left": "left",
    "center": "center",
    "leaning-right": "right",
    "right": "right",
}
SPLITS = {"train": "train", "valid": "valid", "test": "test"}  # file stem -> split name in the jsonl files
QBIAS_NAME = "allsides_balanced_news_headlines-texts.csv"


# ----------------------------------------------------------------------------------------
# Article-Bias-Prediction
# ----------------------------------------------------------------------------------------
def year_of(date) -> int | None:
    m = re.search(r"(?:19|20)\d{2}", str(date or ""))
    return int(m.group()) if m else None


def read_split(path: Path) -> tuple[str, dict[str, str]]:
    """Header line and {article id: raw line} for one split file, preserving the original text."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        sys.exit(f"{path} is empty.")
    delim = "\t" if "\t" in lines[0] else ","
    header = [c.strip().lower() for c in lines[0].split(delim)]
    if "id" not in header:
        sys.exit(f"{path} has no ID column in its header: {lines[0][:80]!r}")
    col = header.index("id")
    rows = {}
    for line in lines[1:]:
        parts = line.split(delim)
        if len(parts) > col and parts[col].strip():
            rows[parts[col].strip()] = line
    return lines[0], rows


def scan_articles(json_dir: Path) -> dict[str, dict]:
    """Metadata (not text) for every usable article: path, label, publisher."""
    meta: dict[str, dict] = {}
    for p in sorted(json_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        bias = str(d.get("bias", "")).strip()
        text = d.get("content_original") or d.get("content") or ""
        if bias not in {"0", "1", "2"} or not str(text).strip():
            continue
        meta[str(d.get("ID") or p.stem)] = {
            "id": str(d.get("ID") or p.stem),
            "path": p,
            "label": LABELS[int(bias)],
            "publisher": d.get("source") or "unknown",
        }
    return meta


def balanced_sample(items: list[dict], per_label: int, rng: random.Random) -> list[dict]:
    """Up to per_label articles for each label, taking one per publisher in turn."""
    out: list[dict] = []
    for label in LABELS.values():
        by_pub: dict[str, list[dict]] = defaultdict(list)
        for it in sorted(items, key=lambda x: x["id"]):
            if it["label"] == label:
                by_pub[it["publisher"]].append(it)
        for v in by_pub.values():
            rng.shuffle(v)
        pubs = sorted(by_pub)
        rng.shuffle(pubs)
        picked: list[dict] = []
        while len(picked) < per_label and any(by_pub[p] for p in pubs):
            for p in pubs:
                if by_pub[p] and len(picked) < per_label:
                    picked.append(by_pub[p].pop())
        out.extend(picked)
    return out


def feature_ids(path: Path) -> set[str]:
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(str(json.loads(line)["id"]))
            except (ValueError, KeyError):
                continue
    return ids


# ----------------------------------------------------------------------------------------
# OOD sets
# ----------------------------------------------------------------------------------------
def stratified_rows(df: pd.DataFrame, col: str, n: int, seed: int) -> pd.DataFrame:
    parts = [g.sample(min(len(g), n), random_state=seed) for _, g in df.groupby(col)]
    return pd.concat(parts).sort_index()


# ----------------------------------------------------------------------------------------
# Output README
# ----------------------------------------------------------------------------------------
def sample_readme(info: dict, has_features: bool) -> str:
    c = info["counts"]
    feat = (
        "- `articles/features.jsonl`: one row per article that has extracted features. Keys: `id`, `label`, "
        "`publisher`, `split`, `features` (object of the 40 numeric features named in "
        "`partisan_classifier.extraction.features.FEATURE_NAMES`), and `primary` (list of the article's primary "
        "subjects with their lean). Full analyses are included only if the sample was built with `--keep-analysis`.\n"
        if has_features
        else "- `articles/features.jsonl` is not included in this sample. Build it from `articles/articles.jsonl` "
        "with `python -m partisan_classifier.extraction.features` (see the project README).\n"
    )
    return f"""# Data Samples

This folder holds a small, representative sample of every dataset used in the project. It exists so the code can
be run end to end and the data formats inspected without downloading the full datasets. Results on this sample
are NOT the numbers reported in the paper; those come from the full data.

Generated with `scripts/make_sample_data.py` (seed {info["seed"]}). The sample keeps the official publisher-disjoint
train/valid/test assignment and is stratified by label and spread across publishers.

## Contents

| Part | Rows |
|---|---|
| Article-Bias-Prediction train / valid / test | {c["abp"]["train"]} / {c["abp"]["valid"]} / {c["abp"]["test"]} articles |
| Qbias (OOD) | {c["qbias"]} excerpts |
| Kaggle AllSides (OOD) | {c["kaggle"]} articles |

## Layout and schemas

The `raw/` folder mirrors `data/raw/` so the loaders work unchanged.

- `raw/article-bias-prediction/data/jsons/<id>.json`: original article files. Fields: `ID`, `topic`, `source`
  (publisher), `source_url`, `url`, `date`, `authors`, `title`, `content` (cleaned text), `content_original`,
  `bias_text`, and `bias` (0 = left, 1 = center, 2 = right).
- `raw/article-bias-prediction/data/splits/media/{{train,valid,test}}.tsv`: the official media-based split files,
  filtered to the sampled articles. The `ID` column matches the `ID` field of the JSON files.
- `raw/qbias/{QBIAS_NAME}`: same columns as the original CSV. The loader reads the text
  (`text` or `heading`), publisher (`source` or `news_source`), label (`bias_rating` or `bias`), and `tags`.
- `raw/ood-secondary/*.csv`: same columns as the original Kaggle CSV. The loader reads `page_text`, `site`, and `bias`
  (five classes, collapsed to left / center / right by merging the "leaning" classes).
- `articles/articles.jsonl`: processed articles, one JSON object per line. Keys: `id`, `text` (the original-case
  article text), `label` (left / center / right), `publisher`, `year`, `title`, `split` (train / valid / test).
{feat}- `SAMPLE_INFO.json`: the exact settings and counts used to build this sample.

## Running the code on the sample

Point `data.raw_dir` at the sample. For example:

```bash
sed 's#data/raw#data_samples/raw#' configs/default.yaml > configs/sample.yaml
python scripts/train.py --config configs/sample.yaml --model tfidf_logreg
python scripts/evaluate.py --config configs/sample.yaml
python scripts/error_analysis.py --raw-dir data_samples/raw --split valid
```

`scripts/baseline_report.py` has `RAW_DIR = "data/raw"` at the top; change it to `data_samples/raw` to use the sample.
Evaluation scripts that load a saved checkpoint need a model trained first.

## Getting the full datasets

- **Article-Bias-Prediction** (Baly et al., 2020): https://github.com/ramybaly/Article-Bias-Prediction
- **Qbias**: https://github.com/irgroup/Qbias (file `{QBIAS_NAME}`)
- **Kaggle AllSides**: https://www.kaggle.com/datasets/gandpablo/news-articles-for-political-bias-classification
  (needs a Kaggle account and API credentials in `~/.kaggle/kaggle.json`)

`python scripts/download_data.py` fetches all three into `data/raw/`.

## Licensing

Article text belongs to the original publishers and the datasets carry their own terms. This sample is included for
course evaluation only. Check each dataset's license before redistributing it.
"""


# ----------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out", default="data_samples")
    ap.add_argument("--per-label-train", type=int, default=100, help="articles per label in the train split")
    ap.add_argument("--per-label-eval", type=int, default=40, help="articles per label in the valid and test splits")
    ap.add_argument("--ood-per-label", type=int, default=300, help="rows per label for Qbias and Kaggle")
    ap.add_argument("--features", help="features JSONL; restricts article sampling to articles with features")
    ap.add_argument("--keep-analysis", action="store_true", help="keep the (large) per-article analysis in the features sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="overwrite a non-empty output folder")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    abp = raw / "article-bias-prediction" / "data"
    json_dir, split_dir = abp / "jsons", abp / "splits" / "media"
    qbias_path = raw / "qbias" / QBIAS_NAME
    kaggle_files = sorted((raw / "ood-secondary").glob("*.csv"))
    for need, what in ((json_dir, "article JSON folder"), (split_dir, "split folder"), (qbias_path, "Qbias CSV")):
        if not need.exists():
            sys.exit(f"Missing {what}: {need}. Run scripts/download_data.py or fix --raw-dir.")
    if not kaggle_files:
        sys.exit(f"No CSV found in {raw / 'ood-secondary'}. Run scripts/download_data.py or fix --raw-dir.")

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        if not args.force:
            sys.exit(f"{out} is not empty. Use --force to overwrite it.")
        shutil.rmtree(out)
    out_abp = out / "raw" / "article-bias-prediction" / "data"
    (out_abp / "jsons").mkdir(parents=True)
    (out_abp / "splits" / "media").mkdir(parents=True)
    (out / "raw" / "qbias").mkdir(parents=True)
    (out / "raw" / "ood-secondary").mkdir(parents=True)
    (out / "articles").mkdir(parents=True)

    rng = random.Random(args.seed)

    # --- Article-Bias-Prediction -------------------------------------------------------
    print("Scanning articles...", file=sys.stderr)
    meta = scan_articles(json_dir)
    print(f"  {len(meta)} usable articles", file=sys.stderr)
    allowed = feature_ids(Path(args.features)) if args.features else None
    if allowed is not None:
        print(f"  restricting to {len(allowed)} articles with features", file=sys.stderr)

    chosen: dict[str, list[dict]] = {}
    for stem, name in SPLITS.items():
        header, rows = read_split(split_dir / f"{stem}.tsv")
        pool = [meta[i] for i in rows if i in meta and (allowed is None or i in allowed)]
        per_label = args.per_label_train if name == "train" else args.per_label_eval
        picked = balanced_sample(pool, per_label, rng)
        if not picked:
            sys.exit(f"No articles sampled for split {name}; check the split file and --features.")
        chosen[name] = picked
        keep = {a["id"] for a in picked}
        lines = [header] + [line for i, line in rows.items() if i in keep]
        (out_abp / "splits" / "media" / f"{stem}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for a in picked:
            shutil.copy2(a["path"], out_abp / "jsons" / a["path"].name)

    # processed articles for the extraction pipeline
    n_articles = 0
    with open(out / "articles" / "articles.jsonl", "w", encoding="utf-8") as f:
        for name, picked in chosen.items():
            for a in picked:
                d = json.loads(a["path"].read_text(encoding="utf-8"))
                row = {
                    "id": a["id"],
                    "text": d.get("content_original") or d.get("content") or "",
                    "label": a["label"],
                    "publisher": a["publisher"],
                    "year": year_of(d.get("date")),
                    "title": d.get("title"),
                    "split": name,
                }
                f.write(json.dumps(row) + "\n")
                n_articles += 1

    # processed features (the sampled articles that have them)
    n_features = 0
    if args.features:
        sampled_ids = {a["id"] for picked in chosen.values() for a in picked}
        with open(args.features, encoding="utf-8") as src, open(out / "articles" / "features.jsonl", "w", encoding="utf-8") as dst:
            for line in src:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if str(row.get("id")) in sampled_ids:
                    if not args.keep_analysis:
                        row.pop("analysis", None)
                    dst.write(json.dumps(row) + "\n")
                    n_features += 1

    # --- Qbias --------------------------------------------------------------------------
    q = pd.read_csv(qbias_path)
    q_col = next((c for c in ("bias_rating", "bias") if c in q.columns), None)
    if q_col is None:
        sys.exit(f"Qbias CSV has neither 'bias_rating' nor 'bias'. Columns: {list(q.columns)}")
    q["_label"] = q[q_col].astype(str).str.lower()
    q_sample = stratified_rows(q, "_label", args.ood_per_label, args.seed).drop(columns="_label")
    q_sample.to_csv(out / "raw" / "qbias" / QBIAS_NAME, index=False)

    # --- Kaggle AllSides ----------------------------------------------------------------
    k_path = kaggle_files[0]
    k = pd.read_csv(k_path)
    if "bias" not in k.columns:
        sys.exit(f"Kaggle CSV has no 'bias' column. Columns: {list(k.columns)}")
    k["_label"] = k["bias"].astype(str).str.lower().map(KAGGLE_MAP)
    k = k.dropna(subset=["_label"])
    k_sample = stratified_rows(k, "_label", args.ood_per_label, args.seed).drop(columns="_label")
    k_sample.to_csv(out / "raw" / "ood-secondary" / k_path.name, index=False)

    # --- summary files ------------------------------------------------------------------
    info = {
        "seed": args.seed,
        "settings": {k_: v for k_, v in vars(args).items() if k_ not in {"raw_dir", "out"}},
        "counts": {
            "abp": {name: len(p) for name, p in chosen.items()},
            "qbias": len(q_sample),
            "kaggle": len(k_sample),
            "articles_jsonl": n_articles,
            "features_jsonl": n_features,
        },
        "abp_labels": {name: dict(Counter(a["label"] for a in p)) for name, p in chosen.items()},
        "abp_publishers": {name: len({a["publisher"] for a in p}) for name, p in chosen.items()},
        "qbias_labels": dict(Counter(q_sample[q_col].astype(str).str.lower())),
        "kaggle_labels": dict(Counter(k_sample["bias"].astype(str).str.lower())),
    }
    (out / "SAMPLE_INFO.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (out / "README.md").write_text(sample_readme(info, has_features=bool(args.features)), encoding="utf-8")

    print(f"\nWrote sample to {out}")
    for name in chosen:
        print(f"  {name:5}: {info['abp_labels'][name]}, {info['abp_publishers'][name]} publishers")
    print(f"  qbias: {info['qbias_labels']}")
    print(f"  kaggle: {info['kaggle_labels']}")
    if args.features:
        print(f"  features.jsonl rows: {n_features}")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"  total size: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()