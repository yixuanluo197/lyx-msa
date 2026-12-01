"""Check the ordered FER2013 pixels and exclude PrivateTest from row parsing."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent


def check_digest(path, expected):
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if expected != digest.hexdigest():
        raise ValueError(f"Unexpected source bytes: {path}")


def parquet_pixels(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["image"]):
        for record in batch.column("image").to_pylist():
            with Image.open(BytesIO(record["bytes"])) as image:
                if image.size != (48, 48):
                    raise ValueError(f"Unexpected image size in {path}")
                yield image.convert("L").tobytes()


def verify(args):
    recipe = json.loads((HERE / "train_config.json").read_bytes())
    pinned = json.loads((HERE / "SOURCE_LINKAGE_RECEIPT.json").read_bytes())
    check_digest(args.pixels, recipe["fer2013_pixels"]["sha256"])
    check_digest(args.annotations, recipe["ferplus_annotations"]["sha256"])
    counts = {}
    with args.pixels.open(newline="", encoding="utf-8-sig") as pixels, args.annotations.open(
        newline="", encoding="utf-8-sig"
    ) as annotations:
        image_rows, label_rows = csv.DictReader(pixels), csv.DictReader(annotations)
        for role, path in (("Training", args.train_parquet), ("PublicTest", args.validation_parquet)):
            expected = recipe["split_rows_before_filter"][role]
            check_digest(path, pinned["roles"][role]["parquet_sha256"])
            counts[role] = Counter()
            images = parquet_pixels(path)
            for index in range(expected):
                image_row, label_row, raw = next(image_rows), next(label_rows), next(images)
                if image_row["Usage"].strip() != role or label_row["Usage"].strip() != role:
                    raise ValueError(f"Unexpected Usage at {role} row {index}")
                csv_pixels = np.fromstring(image_row["pixels"], dtype=np.uint8, sep=" ")
                if csv_pixels.tobytes() != raw:
                    raise ValueError(f"FER2013 CSV pixels differ at {role} row {index}")
                counts[role][sha256(raw).digest()] += 1
            if next(images, None) is not None or len(counts[role]) != pinned["roles"][role]["unique_image_bytes"]:
                raise ValueError(f"Unexpected counts in {role}")
    shared = counts["Training"].keys() & counts["PublicTest"].keys()
    if (len(shared) != pinned["exact_train_validation_duplicate_unique_images"]
            or sum(counts["PublicTest"][key] for key in shared) != pinned["exact_train_validation_duplicate_validation_rows"]):
        raise ValueError("Unexpected duplicate statistics")
    print(json.dumps(pinned, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pixels", "annotations", "train-parquet", "validation-parquet"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    verify(parser.parse_args())
