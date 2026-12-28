# -*- coding: utf-8 -*-
"""Adim 13: baglam kontrolleri (modeli degistirmez; sonuclarin nasil okunmasi gerektigini olcer).
 (a) 'Iskelet-dengeli' bolmenin ne kadar sert oldugu: halkasiz bilesikler (iskelet kuralindan etkilenmeyen, tekil grup) ve benzen-iskeleti (hep egitimde) payi;
     test AUC'sinin yalnizca halkali bilesiklerde ve halkali + en yakin egitim komsusu < 0.5 olanlarda degeri (gorev-eslestirmeli, >=5 pozitif ve >=5 negatif).
 (b) Calisma flavonoid glikozitlerinin en yakin Tox21 komsulari ve Tox21'deki flavon/flavonol sinifinin deneysel aktif oranlari (okuyarak-capraz bilgi, modelden bagimsiz).
Cikti: outputs/split_difficulty_subsets.csv, split_difficulty_subsets_per_run.csv, tox21_flavonoid_context.csv, tox21_nearest_analogs_glycosides.csv"""
import os, sys, json
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{ROOT}/outputs'
TASKS = ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD', 'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53']
MIN = 5
comp = pd.read_csv(f'{ROOT}/data/compounds.csv'); Y = comp[TASKS].to_numpy(float)
sc = pd.read_csv(f'{ROOT}/data/scaffolds_clusters.csv', keep_default_na=False)
assert (sc['key'].values == comp['key'].values).all()
acyc = sc['scaffold'].astype(str).str.startswith('__acyclic').values
benz = (sc['scaffold'] == 'c1ccccc1').values
S = np.load(f'{ROOT}/data/sim_count_morgan2.npy', mmap_mode='r')
print(f'acyclic compounds: {acyc.sum()} of {len(acyc)} ({100 * acyc.mean():.1f} %); benzene-only scaffold: {benz.sum()} ({100 * benz.mean():.1f} %)')


def sd(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')


def auc_by_task(P, te, mask):
    out = {}
    for t in range(12):
        y = Y[te][mask, t]; p = P[te][mask, t]; m = ~np.isnan(y); y, p = y[m], p[m]
        if (y == 1).sum() >= MIN and (y == 0).sum() >= MIN:
            out[t] = roc_auc_score(y, p)
    return out


rows = []
for design in ('scaffold', 'random', 'cluster'):
    for seed in range(2026, 2033):
        sp = json.load(open(f'{ROOT}/splits/{design}_s{seed}.json')); tr = np.array(sp['train']); te = np.array(sp['test'])
        P = np.load(f'{ROOT}/runs/{design}_s{seed}/prob_all.npy')
        nn = np.asarray(S[np.ix_(te, tr)]).max(axis=1); a = acyc[te]
        masks = dict(all=np.ones(len(te), bool), cyclic=~a, cyclic_nn_lt_0_5=(~a) & (nn < 0.5), acyclic=a)
        res = {k: auc_by_task(P, te, m) for k, m in masks.items()}
        A = sorted(set(res['all']) & set(res['cyclic']) & set(res['cyclic_nn_lt_0_5'])); B = sorted(set(res['all']) & set(res['acyclic']))
        rows.append(dict(design=design, seed=seed, n_test=len(te), n_acyclic=int(a.sum()), frac_acyclic=float(a.mean()),
                         nn_median_cyclic=float(np.median(nn[~a])), nn_median_acyclic=float(np.median(nn[a])),
                         frac_nn_ge_0_7_cyclic=float((nn[~a] >= 0.7).mean()), frac_nn_ge_0_7_acyclic=float((nn[a] >= 0.7).mean()),
                         n_cyclic_nn_lt_0_5=int(masks['cyclic_nn_lt_0_5'].sum()),
                         tasks_A=len(A), auc_all_A=float(np.mean([res['all'][t] for t in A])) if A else np.nan,
                         auc_cyclic_A=float(np.mean([res['cyclic'][t] for t in A])) if A else np.nan,
                         auc_cyclic_nn_lt_0_5_A=float(np.mean([res['cyclic_nn_lt_0_5'][t] for t in A])) if A else np.nan,
                         tasks_B=len(B), auc_all_B=float(np.mean([res['all'][t] for t in B])) if B else np.nan,
                         auc_acyclic_B=float(np.mean([res['acyclic'][t] for t in B])) if B else np.nan))
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/split_difficulty_subsets_per_run.csv', index=False)
num = [c for c in df.columns if c not in ('design', 'seed')]
agg = df.groupby('design')[num].agg(['mean', sd]); agg.columns = [f'{c}_{"mean" if f == "mean" else "sd"}' for c, f in agg.columns]
agg = agg.reset_index(); agg.to_csv(f'{OUT}/split_difficulty_subsets.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
for design in ('scaffold', 'random', 'cluster'):
    d = df[df.design == design]
    print(f'\n[{design}] mean over 7 runs: acyclic share of test {d.frac_acyclic.mean():.3f}; NN median cyclic {d.nn_median_cyclic.mean():.3f} / acyclic {d.nn_median_acyclic.mean():.3f}; '
          f'NN>=0.7 cyclic {d.frac_nn_ge_0_7_cyclic.mean():.3f} / acyclic {d.frac_nn_ge_0_7_acyclic.mean():.3f}')
    print(f'   A) tasks matched {d.tasks_A.mean():.1f}: AUC all {d.auc_all_A.mean():.3f} -> cyclic {d.auc_cyclic_A.mean():.3f} -> cyclic & NN<0.5 {d.auc_cyclic_nn_lt_0_5_A.mean():.3f} '
          f'(n cyclic&NN<0.5 per run {d.n_cyclic_nn_lt_0_5.mean():.0f}; SDs {sd(d.auc_all_A):.3f} / {sd(d.auc_cyclic_A):.3f} / {sd(d.auc_cyclic_nn_lt_0_5_A):.3f})')
    print(f'   B) tasks matched {d.tasks_B.mean():.1f}: AUC all {d.auc_all_B.mean():.3f} -> acyclic only {d.auc_acyclic_B.mean():.3f} (n acyclic per run {d.n_acyclic.mean():.0f})')

# ---------------- (b) flavonoid baglami
sim = np.load(f'{ROOT}/data/sim_study_to_all.npy'); st = pd.read_csv(f'{ROOT}/data/study_compounds.csv')
nrows = []
for name in ('Isoquercitrin', 'Astragalin', 'Nicotoflorin'):
    i = st.index[st['name'] == name][0]; o = np.argsort(-sim[i])[:6]
    for rank, j in enumerate(o, 1):
        r = comp.iloc[j]; nrows.append(dict(study_compound=name, rank=rank, similarity=float(sim[i][j]), tox21_smiles=r['smiles_std'], **{t: r[t] for t in TASKS}))
pd.DataFrame(nrows).to_csv(f'{OUT}/tox21_nearest_analogs_glycosides.csv', index=False)
pat_flavonol = Chem.MolFromSmarts('O=c1c([OX2])c(-c2ccccc2)oc2ccccc12'); pat_flavone = Chem.MolFromSmarts('O=c1cc(-c2ccccc2)oc2ccccc12')
pat_sugar = Chem.MolFromSmarts('[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]([OX2H])')
fl = []
for k, s in zip(comp.index, comp['smiles_std']):
    m = Chem.MolFromSmiles(s)
    if m is not None and (m.HasSubstructMatch(pat_flavonol) or m.HasSubstructMatch(pat_flavone)):
        fl.append(dict(index=int(k), smiles_std=s, glycoside=bool(m.HasSubstructMatch(pat_sugar)), **{t: comp.at[k, t] for t in TASKS}))
fl = pd.DataFrame(fl); fl.to_csv(f'{OUT}/tox21_flavonoid_context.csv', index=False)
print(f'\nflavone/flavonol compounds in Tox21 (after standardization): {len(fl)} (glycosides {int(fl.glycoside.sum())}, aglycones {int((~fl.glycoside).sum())})')
for grp, g in (('all', fl), ('glycosides', fl[fl.glycoside]), ('aglycones', fl[~fl.glycoside])):
    print(f'  {grp:11s}', {t: f'{int(g[t].dropna().sum())}/{int(g[t].notna().sum())}' for t in ('NR-AhR', 'NR-ER', 'SR-ARE', 'SR-MMP', 'SR-p53')})
print('  all Tox21 active fraction:', {t: round(float(comp[t].mean()), 3) for t in ('NR-AhR', 'NR-ER', 'SR-ARE', 'SR-MMP', 'SR-p53')})
ref = dict(quercetin='O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12', kaempferol='O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12',
           rutin='O=c1c(OC2OC(COC3OC(C)C(O)C(O)C3O)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12')
keys = comp.set_index('key')
for n, s in ref.items():
    k = Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False)
    if k in keys.index:
        r = keys.loc[k]; print(f'  {n:10s} in Tox21; active:', [t for t in TASKS if r[t] == 1.0])
