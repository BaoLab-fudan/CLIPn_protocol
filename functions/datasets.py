"""Verified public inputs for the protocol examples (Zenodo 13773117)."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ARCHIVE = "CLIPn_zenodo.zip"
URL = "https://zenodo.org/records/13773117/files/" + ARCHIVE + "?download=1"
RAW = Path("CLIPn_zenodo/raw_profiles")
FILES = json.loads(Path(__file__).with_name("example_files.json").read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_examples(dest_dir, groups=("HCS13",)):
    """Restore missing example files only, never replace local edits or unpack other members."""
    dest = Path(dest_dir)
    root = dest / RAW
    required = [name for name in FILES if name.split("/")[0] in groups]
    if not required or set(groups) - {name.split("/")[0] for name in FILES}:
        raise ValueError(f"Unknown example data group in {groups}")
    for name in required:
        path = root / name
        if path.is_file() and sha256(path) != FILES[name]:
            raise ValueError(f"Example file differs from Zenodo: {path}. Move it aside or use your own paths.")
    if all((root / name).is_file() for name in required):
        return root

    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        archive = dest / ARCHIVE
        if not archive.is_file():
            archive = Path(tmp) / ARCHIVE
            print(f"Downloading {URL}")
            with urllib.request.urlopen(URL, timeout=180) as source, archive.open("wb") as out:
                shutil.copyfileobj(source, out)
        # Extract only the 32 pinned CSVs and verify before placing any file.
        with zipfile.ZipFile(archive) as z:
            pending = []
            for name, expected in FILES.items():
                target = root / name
                if target.exists():
                    continue
                staged = Path(tmp) / name
                staged.parent.mkdir(parents=True, exist_ok=True)
                with z.open((RAW / name).as_posix()) as source, staged.open("wb") as out:
                    shutil.copyfileobj(source, out)
                if sha256(staged) != expected:
                    raise ValueError(f"Checksum mismatch for {name} in {ARCHIVE}")
                pending.append((staged, target))
        for staged, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                staged.replace(target)
    return root


def check_alignment(info, data):
    """A common index is meaningful only when the user has verified the row IDs/order."""
    if len(info) != len(data):
        raise ValueError(f"Metadata and feature row counts differ ({len(info)} vs {len(data)}).")
    if not info.index.is_unique or not info.index.equals(data.index):
        raise ValueError("Align feature and metadata rows on a shared unique index before continuing.")


def prep_query(info, data, hit_col="isHit"):
    check_alignment(info, data)
    if hit_col in info.columns:
        keep = pd.to_numeric(info[hit_col], errors="raise").eq(1)
        info, data = info.loc[keep], data.loc[keep]
    return info.reset_index(drop=True), data.reset_index(drop=True)


def load_query(dest_dir, name):
    """Read the deposited file layout and preserve the original zero-based row number."""
    if name == "RxRx3":
        root = ensure_examples(dest_dir, ("RxRx3",)) / "RxRx3"
        info = pd.read_csv(root / "RxRx3_meta_final.csv")
        data = pd.read_csv(root / "RxRx3_feature_final.csv")
    elif name in ("NCI", "Prestwick_UTSW"):
        root = ensure_examples(dest_dir, ("Uncharacterized_compounds",)) / "Uncharacterized_compounds"
        info = pd.read_csv(root / f"{name}_cpnInfo.csv", dtype={"Name": str})
        data = pd.read_csv(root / f"{name}_cpnData.csv", header=None)
    else:
        raise ValueError(f"No public query named {name}")
    info["source_row"] = np.arange(len(info))
    return prep_query(info, data)


def match_encoder_key(data, encoder_dims, preset=None):
    """An explicit key asserts verified feature definitions, ordering and preprocessing."""
    if preset is None:
        return None
    if preset not in encoder_dims or encoder_dims[preset] != data.shape[1]:
        raise ValueError(f"Encoder {preset} is incompatible with {data.shape[1]} input features.")
    return preset
