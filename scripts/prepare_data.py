"""Combine Amazon Reviews 2023 reviews and item metadata into one filtered CSV per dataset.

Inputs in data/raw/: <Dataset>.jsonl (reviews) and meta_<Dataset>.jsonl (item metadata),
several GB each, mostly review texts, images and videos that are not needed. Steps:

1. stream both JSONL files once into slim cached CSVs in data/processed/:
     <Dataset>_interactions.csv   user_id, item_id (= parent_asin), rating, timestamp (Unix ms)
     <Dataset>_items.csv          item_id, title, categories, store, description, features,
                                  average_rating, rating_number
2. remove repeated (user, item) pairs, keeping the earliest one,
3. drop interactions with items whose metadata has no title,
4. iterative k-core filtering: every user and item keeps >= k interactions,
5. join the item metadata onto every interaction, add item_interactions (the item's
   interaction count after filtering) and write data/processed/<Dataset>_<k>core.csv,
   sorted by user and time. A metadata coverage report of the kept items is printed.

Step 1 is the slow one, so its CSVs are reused on later runs (unless --overwrite);
trying another --k only repeats steps 2-5.

Text cleaning: list fields are joined into one string, HTML tags removed and whitespace
collapsed. categories is the category path joined with " > ". For CDs, store holds the
artist, so its trailing "Format: Audio CD" part is removed.

Usage, from the repository root with the project venv active:
    python scripts/prepare_data.py                          # both datasets, k = 5
    python scripts/prepare_data.py --datasets CDs_and_Vinyl --k 10
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from tqdm import tqdm

try:  # optional, several times faster than the stdlib parser
    import orjson

    _loads = orjson.loads
except ImportError:
    _loads = json.loads

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["CDs_and_Vinyl", "Office_Products"]
REVIEW_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]
ITEM_TEXT_COLUMNS = ["item_id", "title", "categories", "store", "description", "features"]
ITEM_COLUMNS = [*ITEM_TEXT_COLUMNS, "average_rating", "rating_number"]

_HTML_TAG = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")
_SPACES = re.compile(r"\s+")
_STORE_FORMAT = re.compile(r"\s*Format:.*$")


# --- step 1: JSONL -> slim CSV -------------------------------------------------------------


def clean(text: object) -> str:
    """Strip HTML tags and collapse whitespace."""
    if not text:
        return ""
    return _SPACES.sub(" ", _HTML_TAG.sub(" ", str(text))).strip()


def join(parts: object, sep: str = " ") -> str:
    """Join a JSON list field (occasionally a plain string or null) into one clean string."""
    if isinstance(parts, list):
        parts = sep.join(str(p) for p in parts)
    return clean(parts)


def review_row(r: dict) -> tuple:
    return r["user_id"], r["parent_asin"], r["rating"], r["timestamp"]


def item_row(r: dict) -> tuple:
    return (
        r["parent_asin"],
        clean(r.get("title")),
        join(r.get("categories"), " > "),
        _STORE_FORMAT.sub("", clean(r.get("store"))),
        join(r.get("description")),
        join(r.get("features")),
        r.get("average_rating"),
        r.get("rating_number"),
    )


def jsonl_to_csv(
    src: Path, dst: Path, columns: list[str], extract: Callable[[dict], tuple]
) -> None:
    """Stream a JSONL file line by line and write the extracted columns to a CSV."""
    n_kept = n_bad = 0
    tmp = dst.with_suffix(".csv.part")  # renamed only on success, so the cache is never partial
    with src.open("rb") as fin, tmp.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(columns)
        with tqdm(total=src.stat().st_size, unit="B", unit_scale=True, desc=src.name) as bar:
            for line in fin:
                bar.update(len(line))
                if not line.strip():
                    continue
                try:
                    row = extract(_loads(line))
                except (ValueError, KeyError, TypeError, AttributeError):
                    n_bad += 1
                    continue
                writer.writerow(row)
                n_kept += 1
    tmp.replace(dst)
    print(f"  kept {n_kept:,} rows, skipped {n_bad:,} malformed lines -> {dst}")


def cached_csv(
    src: Path, dst: Path, columns: list[str], extract: Callable[[dict], tuple], overwrite: bool
) -> Path:
    if dst.exists() and not overwrite:
        print(f"  reusing {dst}")
    elif src.exists():
        jsonl_to_csv(src, dst, columns, extract)
    else:
        raise SystemExit(f"Missing input file: {src}")
    return dst


# --- steps 2-4: filtering ------------------------------------------------------------------


def load_interactions(path: Path) -> pd.DataFrame:
    # category dtype keeps memory low and keeps IDs as strings (ASINs can have leading zeros)
    df = pd.read_csv(
        path,
        dtype={"user_id": "category", "item_id": "category", "rating": "float32"},
    )
    return df.dropna().astype({"timestamp": "int64"})


def titled_item_ids(items_path: Path) -> pd.Series:
    """IDs of items whose metadata has a non-empty title."""
    items = pd.read_csv(
        items_path,
        usecols=["item_id", "title"],
        dtype=str,
        keep_default_na=False,  # only empty fields are missing: a title "None" stays text
        na_values=[""],
    )
    return items.dropna()["item_id"]


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the earliest interaction of each (user, item) pair."""
    df = df.sort_values("timestamp", kind="stable")
    return df.drop_duplicates(["user_id", "item_id"], keep="first")


def k_core(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Repeatedly drop users and items with fewer than k interactions until none are left."""
    if k <= 1:
        return df
    while True:
        # observed=True: count only categories still present (unused ones would count as 0)
        user_n = df.groupby("user_id", observed=True)["timestamp"].transform("size")
        item_n = df.groupby("item_id", observed=True)["timestamp"].transform("size")
        keep = (user_n >= k) & (item_n >= k)
        if keep.all():
            return df
        df = df[keep]


def describe(df: pd.DataFrame, label: str) -> None:
    n_users, n_items = df["user_id"].nunique(), df["item_id"].nunique()
    density = len(df) / (n_users * n_items) if n_users and n_items else 0.0
    print(
        f"  {label:<13} {len(df):>12,} interactions {n_users:>10,} users "
        f"{n_items:>9,} items  density {density:.2e}"
    )


# --- step 5: join metadata -----------------------------------------------------------------


def load_items(items_path: Path, keep_ids: pd.Series) -> pd.DataFrame:
    """Metadata rows of the kept items, read in chunks to bound memory."""
    chunks = pd.read_csv(
        items_path,
        dtype=dict.fromkeys(ITEM_TEXT_COLUMNS, str),
        keep_default_na=False,
        na_values=[""],
        chunksize=200_000,
    )
    items = pd.concat(chunk[chunk["item_id"].isin(keep_ids)] for chunk in chunks)
    return items.drop_duplicates("item_id")


def report_metadata(items: pd.DataFrame) -> None:
    print(f"  metadata of the {len(items):,} kept items (share non-empty):")
    for col in ["description", "features", "categories", "store"]:
        print(f"    {col:<26}{items[col].notna().mean():7.1%}")
    has_text = items["description"].notna() | items["features"].notna()
    print(f"    {'description or features':<26}{has_text.mean():7.1%}")
    print(f"    median description length {items['description'].str.len().median():.0f} chars")


def prepare(name: str, raw_dir: Path, out_dir: Path, k: int, overwrite: bool) -> None:
    print(f"[{name}]")
    reviews_csv = cached_csv(
        raw_dir / f"{name}.jsonl",
        out_dir / f"{name}_interactions.csv",
        REVIEW_COLUMNS,
        review_row,
        overwrite,
    )
    items_csv = cached_csv(
        raw_dir / f"meta_{name}.jsonl",
        out_dir / f"{name}_items.csv",
        ITEM_COLUMNS,
        item_row,
        overwrite,
    )
    out = out_dir / (f"{name}_{k}core.csv" if k > 1 else f"{name}_dedup.csv")

    df = load_interactions(reviews_csv)
    describe(df, "all reviews")
    df = deduplicate(df)
    describe(df, "deduplicated")
    df = df[df["item_id"].isin(titled_item_ids(items_csv))]
    describe(df, "with metadata")
    df = k_core(df, k)
    describe(df, f"{k}-core" if k > 1 else "final")

    df = df.astype({"item_id": str})
    items = load_items(items_csv, df["item_id"].drop_duplicates())
    report_metadata(items)
    df = df.merge(items, on="item_id", how="left", validate="many_to_one")
    df = df.assign(item_interactions=df.groupby("item_id")["timestamp"].transform("size"))

    df.sort_values(["user_id", "timestamp"], kind="stable").to_csv(out, index=False)
    print(f"  -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS, help="JSONL base names")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--k", type=int, default=5, help="k-core threshold (<= 1 disables)")
    parser.add_argument(
        "--overwrite", action="store_true", help="rebuild the cached slim CSVs from the JSONL"
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        prepare(name, args.raw_dir, args.out_dir, args.k, args.overwrite)


if __name__ == "__main__":
    main()
