"""Fetch and fingerprint the audited official initializer and COSMIC assets."""
import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROBERTA = "https://dl.fbaipublicfiles.com/fairseq/models/roberta.large.tar.gz"
ARCHIVE_SHA = "df81bda888a7ecaad29daec091e4c2bc034a21af558a5c341a96c8d2b04c7235"
COSMIC = ("https://raw.githubusercontent.com/declare-lab/conv-emotion/"
          "6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/")
VERIFIED = {
    "dict.txt": "2c31c5b236661067fe8626775eb995ef5fe808ac87d2ad4a6ddbef68550f5cc6",
    "vocab.bpe": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "encoder.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "multiprocessing_bpe_encoder.py": "f5ab4e88436726981f191a45a5b862ea05ec8788efa3050cf3680189f338059d",
    "roberta_train_iemocap.sh": "6f818931875b96904aea9822d58123ed99411cceb0ee5eadaf8a3e7d96ac74bc",
    "roberta_train_meld.sh": "a0224f410d31365a85be59ef672aee7b4486b1a28dd19d9904faa407db40a6dc",
    "roberta_feature_extract_iemocap.py": "f995e79b32182416330903056354a9a73ece111cd2c88c285800abda33d08481",
    "roberta_feature_extract_meld.py": "733e109e72ed22b7ca34a8ca488b30229c8e17d6c3f95b3828646f2469f5f5d4",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, destination, expected):
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=30) as response, partial.open("xb") as output:
            shutil.copyfileobj(response, output)
        if digest(partial) != expected:
            raise ValueError(f"Downloaded file checksum mismatch: {partial}")
        partial.replace(destination)
    if digest(destination) != expected:
        raise ValueError(f"Existing file checksum mismatch: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    archive = root / "roberta.large.tar.gz"
    fetch(ROBERTA, archive, ARCHIVE_SHA)
    members = ("roberta.large/dict.txt", "roberta.large/model.pt", "roberta.large/NOTE")
    with tarfile.open(archive) as tar:
        for name in members:
            member = tar.getmember(name)
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not member.isfile():
                raise ValueError(f"Unexpected official archive member {name}")
            with tar.extractfile(member) as source:
                h = hashlib.sha256()
                if destination.is_file():
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        h.update(chunk)
                    if h.hexdigest() != digest(destination):
                        raise ValueError(f"Existing archive member checksum mismatch: {destination}")
                else:
                    partial = destination.with_suffix(destination.suffix + ".partial")
                    with partial.open("xb") as output:
                        shutil.copyfileobj(source, output)
                    partial.replace(destination)
    files = {name: ROBERTA + "#" + name for name in members}
    files[archive.name] = ROBERTA
    for name, expected in VERIFIED.items():
        fetch(COSMIC + name, root / "cosmic" / name, expected)
        files["cosmic/" + name] = COSMIC + name
    if digest(root / "roberta.large/dict.txt") != VERIFIED["dict.txt"]:
        raise ValueError("The Meta initializer and COSMIC must share the same token dictionary")
    manifest = {
        "initializer": "Meta official Fairseq RoBERTa-Large generic checkpoint",
        "cosmic_commit": "6128ca20e9c736605cce7e99d5d95db0356c35f5",
        "files": [{"path": name, "url": url, "sha256": digest(root / name),
                   "bytes": (root / name).stat().st_size}
                  for name, url in files.items()],
    }
    receipt = root / "asset_manifest.json"
    serialized = json.dumps(manifest, indent=2) + "\n"
    if receipt.exists() and receipt.read_text() != serialized:
        raise ValueError("Existing asset manifest differs from the verified files")
    if not receipt.exists():
        receipt.write_text(serialized)


if __name__ == "__main__":
    main()
