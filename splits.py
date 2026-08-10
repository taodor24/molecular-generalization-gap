import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles


def random_split(n, seed, train_frac=0.8):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    cut = int(n * train_frac)
    return idx[:cut].tolist(), idx[cut:].tolist()


def scaffold_split(smiles_list, seed, train_frac=0.8):
    scaffolds = {}
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        scaffold = MurckoScaffoldSmiles(mol=mol)
        scaffolds.setdefault(scaffold, []).append(i)

    # Sort groups largest-first; break ties by shuffling with seed so that
    # different seeds yield different test-set compositions.
    groups = sorted(scaffolds.values(), key=len, reverse=True)

    rng = np.random.RandomState(seed)
    shuffled = []
    i = 0
    while i < len(groups):
        j = i
        while j < len(groups) and len(groups[j]) == len(groups[i]):
            j += 1
        bucket = groups[i:j]
        order = rng.permutation(len(bucket))
        shuffled.extend([bucket[k] for k in order])
        i = j

    n_train = int(len(smiles_list) * train_frac)
    train_idx, test_idx = [], []
    for g in shuffled:
        if len(train_idx) < n_train:
            train_idx.extend(g)
        else:
            test_idx.extend(g)

    return train_idx, test_idx
