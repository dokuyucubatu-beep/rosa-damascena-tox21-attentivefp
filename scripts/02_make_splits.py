# -*- coding: utf-8 -*-
"""Adim 2: bolmeler (rastgele / iskelet-dengeli / benzerlik-kumesi) + egitim<->dogrulama/test benzerlik ozeti.
Benzerlik: sayim-tabanli Morgan (r=2, 2048) Tanimoto. (Bit-vektor Tanimoto uzun zincirli alkanlarda doygunlasir.)"""
import os, sys, json, time
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, os.path.dirname(__file__))
from common import *

CLUSTER_SIM = 0.6        # Butina: Tanimoto >= 0.6 ayni kume (mesafe 0.4)
FINAL_SEEDS = list(range(2026, 2033))
HPO_SEEDS = [1000, 1001]


def similarity_matrix(smiles):
    path = f'{DATA}/sim_count_morgan2.npy'
    if os.path.exists(path):
        return np.load(path)
    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetCountFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    N = len(fps); S = np.zeros((N, N), dtype=np.float32)
    t = time.time()
    for i in range(N):
        S[i] = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
    print('benzerlik matrisi', round(time.time() - t), 's', flush=True)
    np.save(path, S)
    return S


def scaffolds(smiles):
    sc = []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        try:
            sm = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        except Exception:
            sm = ''
        sc.append(sm if sm else f'__acyclic_{i}')      # halkasiz bilesikler: her biri ayri grup (bos iskelet tek dev gruba girmesin)
    return sc


def butina(S, thr):
    N = len(S)
    nb = S >= thr
    np.fill_diagonal(nb, True)
    assigned = np.zeros(N, bool); labels = -np.ones(N, int)
    counts = nb.sum(1)
    order = np.argsort(-counts, kind='stable')
    cid = 0
    for c in order:
        if assigned[c]:
            continue
        mem = np.where(nb[c] & ~assigned)[0]
        labels[mem] = cid; assigned[mem] = True; cid += 1
    return labels


def groups_from_labels(labels):
    g = {}
    for i, l in enumerate(labels):
        g.setdefault(l, []).append(i)
    return list(g.values())


def group_split(groups, N, seed, frac=(0.8, 0.1, 0.1)):
    """Chemprop 'scaffold_balanced' ile ayni mantik: buyuk gruplar once egitime, kalanlar tohumla karistirilip doldurulur."""
    tr_size, va_size, te_size = int(frac[0] * N), int(frac[1] * N), int(frac[2] * N)
    big = [g for g in groups if len(g) > va_size / 2 or len(g) > te_size / 2]
    small = [g for g in groups if not (len(g) > va_size / 2 or len(g) > te_size / 2)]
    rs = np.random.RandomState(seed)
    rs.shuffle(big); rs.shuffle(small)
    tr, va, te = [], [], []
    for g in big + small:
        if len(tr) + len(g) <= tr_size:
            tr += g
        elif len(va) + len(g) <= va_size:
            va += g
        else:
            te += g
    return sorted(tr), sorted(va), sorted(te)


def random_split(N, seed, frac=(0.8, 0.1, 0.1)):
    perm = np.random.RandomState(seed).permutation(N)
    ntr, nva = int(frac[0] * N), int(frac[1] * N)
    return sorted(perm[:ntr].tolist()), sorted(perm[ntr:ntr + nva].tolist()), sorted(perm[ntr + nva:].tolist())


def sim_summary(S, tr, other):
    nn = S[np.ix_(other, tr)].max(1)
    return dict(n=len(other), median=float(np.median(nn)), p10=float(np.percentile(nn, 10)), p90=float(np.percentile(nn, 90)),
                frac_ge_0_7=float((nn >= 0.7).mean()), frac_ge_0_5=float((nn >= 0.5).mean()), frac_lt_0_4=float((nn < 0.4).mean()))


def main():
    comp = pd.read_csv(f'{DATA}/compounds.csv')
    smiles = comp['smiles_std'].tolist(); N = len(smiles)
    S = similarity_matrix(smiles)
    np.fill_diagonal(S, 0.0)
    sc = scaffolds(smiles)
    scaf_groups = groups_from_labels(pd.factorize(pd.Series(sc))[0])
    clu_labels = butina(S, CLUSTER_SIM)
    clu_groups = groups_from_labels(clu_labels)
    comp.assign(scaffold=sc, cluster=clu_labels)[['key', 'scaffold', 'cluster']].to_csv(f'{DATA}/scaffolds_clusters.csv', index=False)
    print(f'N={N}  iskelet gruplari={len(scaf_groups)} (halkasiz tekil: {sum(s.startswith("__acyclic") for s in sc)})  '
          f'Butina kumeleri(sim>={CLUSTER_SIM})={len(clu_groups)}  en buyuk kume={max(map(len, clu_groups))}', flush=True)
    rows = []
    jobs = [('random', s) for s in FINAL_SEEDS] + [('scaffold', s) for s in FINAL_SEEDS + HPO_SEEDS] + [('cluster', s) for s in FINAL_SEEDS]
    for design, seed in jobs:
        if design == 'random':
            tr, va, te = random_split(N, seed)
        elif design == 'scaffold':
            tr, va, te = group_split(scaf_groups, N, seed)
        else:
            tr, va, te = group_split(clu_groups, N, seed)
        assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0
        sc_tr = set(sc[i] for i in tr)
        sc_overlap_te = sum(1 for i in te if sc[i] in sc_tr and not sc[i].startswith('__acyclic'))
        sc_overlap_va = sum(1 for i in va if sc[i] in sc_tr and not sc[i].startswith('__acyclic'))
        json.dump(dict(design=design, seed=seed, n=N, train=tr, valid=va, test=te), open(f'{SPLITS}/{design}_s{seed}.json', 'w'))
        st, sv = sim_summary(S, tr, te), sim_summary(S, tr, va)
        rows.append(dict(design=design, seed=seed, n_train=len(tr), n_valid=len(va), n_test=len(te),
                         test_scaffold_in_train=sc_overlap_te, valid_scaffold_in_train=sc_overlap_va,
                         **{f'test_nn_{k}': v for k, v in st.items() if k != 'n'}, **{f'valid_nn_{k}': v for k, v in sv.items() if k != 'n'}))
    df = pd.DataFrame(rows)
    df.to_csv(f'{SPLITS}/split_similarity_summary.csv', index=False)
    agg = df.groupby('design')[['test_scaffold_in_train', 'test_nn_median', 'test_nn_p10', 'test_nn_p90', 'test_nn_frac_ge_0_7', 'test_nn_frac_ge_0_5', 'test_nn_frac_lt_0_4']].mean().round(3)
    print(agg.to_string())


if __name__ == '__main__':
    main()
