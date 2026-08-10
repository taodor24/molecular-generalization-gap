import os
import urllib.request
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.DataStructs import ConvertToNumpyArray

RDLogger.DisableLog("rdApp.*")

URLS = {
    "BBBP": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv",
    "BACE": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv",
}

_DESC_FNS = [
    Descriptors.MolWt,
    Descriptors.MolLogP,
    Descriptors.TPSA,
    Descriptors.NumHDonors,
    Descriptors.NumHAcceptors,
    Descriptors.NumRotatableBonds,
]

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def download(name, url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        return
    print(f"Downloading {name}...")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as exc:
        raise RuntimeError(
            f"Download failed for {name}.\nURL: {url}\nError: {exc}"
        ) from exc


def load_dataset(name):
    paths = {
        "BBBP": "data/raw/BBBP.csv",
        "BACE": "data/raw/bace.csv",
    }
    download(name, URLS[name], paths[name])
    df = pd.read_csv(paths[name])

    if name == "BBBP":
        smiles_col, label_col = "smiles", "p_np"
    else:
        smiles_col, label_col = "mol", "Class"

    df = df[[smiles_col, label_col]].rename(
        columns={smiles_col: "smiles", label_col: "label"}
    )

    raw_mols = [Chem.MolFromSmiles(str(s)) for s in df["smiles"]]
    valid = [m is not None for m in raw_mols]
    n_dropped = sum(not v for v in valid)
    if n_dropped:
        print(f"  {name}: dropped {n_dropped} unparseable SMILES")

    df = df[valid].copy()
    mols = [m for m, v in zip(raw_mols, valid) if v]

    df["canonical"] = [Chem.MolToSmiles(m) for m in mols]
    before = len(df)
    df = df.drop_duplicates("canonical").reset_index(drop=True)
    n_dup = before - len(df)
    if n_dup:
        print(f"  {name}: dropped {n_dup} duplicates on canonical SMILES")

    mols = [Chem.MolFromSmiles(s) for s in df["canonical"]]

    fps = [_MORGAN.GetFingerprint(m) for m in mols]

    fps_arr = np.zeros((len(fps), 2048), dtype=np.uint8)
    for i, fp in enumerate(fps):
        ConvertToNumpyArray(fp, fps_arr[i])

    descs_arr = np.array(
        [[fn(m) for fn in _DESC_FNS] for m in mols], dtype=np.float64
    )

    labels = df["label"].values.astype(np.int32)

    print(f"  {name}: {len(labels)} molecules retained")
    return df["canonical"].tolist(), labels, fps, fps_arr, descs_arr
