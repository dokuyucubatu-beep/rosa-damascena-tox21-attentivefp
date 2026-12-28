# -*- coding: utf-8 -*-
"""Adim 1: Tox21 (MoleculeNet) -> standartlastirma, esdeger-yapi birlestirme, ozellestirme.
Her eleme/birlestirme sayisi prep_summary.json ve exclusions.csv'ye yazilir (hakem R2-8: 'molecular preprocessing')."""
import os, sys, json, pickle, hashlib, collections
import numpy as np, pandas as pd
os.environ["DGLBACKEND"] = "pytorch"
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, os.path.dirname(__file__))
from common import *

STUDY = {
    "Heneicosane": "CCCCCCCCCCCCCCCCCCCCC",
    "Nonadecane": "CCCCCCCCCCCCCCCCCCC",
    "Citronellol": "CC(C)=CCCC(C)CCO",
    "Geraniol": "CC(C)=CCC/C(C)=C/CO",
    "Quinic_acid": "C1[C@H](C([C@@H](CC1(C(=O)[O-])O)O)O)O",   # makale betiginde anyon; standartlastirma notrlestirir
    "Isoquercitrin": "C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O[C@H]4[C@@H]([C@H]([C@@H]([C@H](O4)CO)O)O)O)O)O",
    "Astragalin": "C1=CC(=CC=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O[C@H]4[C@@H]([C@H]([C@@H]([C@H](O4)CO)O)O)O)O",
    "Nicotoflorin": "C[C@H]1[C@@H]([C@H]([C@H]([C@@H](O1)OC[C@@H]2[C@H]([C@@H]([C@H]([C@@H](O2)OC3=C(OC4=CC(=CC(=C4C3=O)O)O)C5=CC=C(C=C5)O)O)O)O)O)O)O",
}

LFC = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
UNC = rdMolStandardize.Uncharger()


def standardize(smi):
    """Doner: (mol, None) ya da (None, neden). Adimlar: ayristirma -> Cleanup -> en buyuk (organik) parca -> notrlestirme."""
    if not isinstance(smi, str):
        return None, 'unparsable'
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, 'unparsable'
    try:
        m = rdMolStandardize.Cleanup(mol)
        m = LFC.choose(m)
        m = UNC.uncharge(m)
        Chem.SanitizeMol(m)
    except Exception:
        return None, 'standardization_failed'
    if m.GetNumHeavyAtoms() < 2:
        return None, 'single_heavy_atom'
    if not any(a.GetAtomicNum() == 6 for a in m.GetAtoms()):
        return None, 'no_carbon(inorganic)'
    return m, None


def main():
    raw = pd.read_csv(f'{DATA}/tox21_raw_moleculenet.csv.gz')
    sha = hashlib.sha256(open(f'{DATA}/tox21_raw_moleculenet.csv.gz', 'rb').read()).hexdigest()
    summ = dict(raw_file='tox21_raw_moleculenet.csv.gz', raw_sha256=sha, n_raw=len(raw))
    excl, rows, changed = [], [], 0
    for i, r in raw.iterrows():
        m, why = standardize(r['smiles'])
        if why:
            excl.append(dict(mol_id=r['mol_id'], smiles=r['smiles'], reason=why)); continue
        iso = Chem.MolToSmiles(m); key = Chem.MolToSmiles(m, isomericSmiles=False)
        orig = Chem.MolFromSmiles(r['smiles'])
        if Chem.MolToSmiles(orig) != iso:
            changed += 1
        rows.append(dict(mol_id=r['mol_id'], key=key, smiles_std=iso, **{t: r[t] for t in TASKS}))
    summ['n_excluded_standardization'] = len(excl)
    summ['excluded_by_reason'] = dict(collections.Counter(e['reason'] for e in excl))
    summ['n_changed_by_standardization'] = changed
    df = pd.DataFrame(rows)
    # Es graf (stereo hari) birlestirme: graf modeli stereo'yu gormez; ayni girdiye celisen etiket verilmesin
    merged, n_conflict = [], 0
    conflict_by_task = collections.Counter()
    for key, g in df.groupby('key', sort=False):
        rec = dict(key=key, smiles_std=g['smiles_std'].iloc[0], mol_ids=';'.join(g['mol_id']), n_merged=len(g))
        for t in TASKS:
            v = g[t].dropna().unique()
            if len(v) == 0:
                rec[t] = np.nan
            elif len(v) == 1:
                rec[t] = float(v[0])
            else:
                rec[t] = np.nan; n_conflict += 1; conflict_by_task[t] += 1
        merged.append(rec)
    comp = pd.DataFrame(merged)
    summ['n_after_standardization'] = len(df)
    summ['n_unique_graphs'] = len(comp)
    summ['n_duplicates_merged'] = len(df) - len(comp)
    summ['n_label_conflicts_set_missing'] = n_conflict
    summ['label_conflicts_by_task'] = dict(conflict_by_task)
    # Ozellestirme (DeepChem MolGraphConvFeaturizer, kenar ozellikli: 30 dugum / 11 kenar ozelligi; eskisiyle ayni)
    import deepchem as dc
    feat = dc.feat.MolGraphConvFeaturizer(use_edges=True)
    graphs, keep = [], []
    for j, smi in enumerate(comp['smiles_std']):
        try:
            g = feat.featurize([smi])[0]
            if not hasattr(g, 'node_features'):
                raise ValueError('bos')
            graphs.append(dict(node_features=g.node_features.astype(np.float32), edge_index=g.edge_index.astype(np.int64),
                               edge_features=g.edge_features.astype(np.float32)))
            keep.append(j)
        except Exception as ex:
            excl.append(dict(mol_id=comp['mol_ids'].iloc[j], smiles=smi, reason='featurization_failed'))
    comp = comp.iloc[keep].reset_index(drop=True)
    summ['n_featurization_failed'] = len(df) - 0 if False else len([e for e in excl if e['reason'] == 'featurization_failed'])
    summ['n_final'] = len(comp)
    # etiket sayilari (gorev basina)
    lc = []
    for t in TASKS:
        y = comp[t]
        lc.append(dict(task=t, n_labeled=int(y.notna().sum()), n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()),
                       n_missing=int(y.isna().sum()), pos_fraction=round(float((y == 1).sum() / max(y.notna().sum(), 1)), 4)))
    pd.DataFrame(lc).to_csv(f'{DATA}/label_counts.csv', index=False)
    summ['n_compounds_with_any_label'] = int(comp[TASKS].notna().any(axis=1).sum())
    summ['n_labels_total'] = int(comp[TASKS].notna().sum().sum())
    summ['label_matrix_missing_fraction'] = round(float(comp[TASKS].isna().mean().mean()), 4)
    comp.to_csv(f'{DATA}/compounds.csv', index=False)
    pickle.dump(graphs, open(f'{DATA}/graphs.pkl', 'wb'))
    pd.DataFrame(excl).to_csv(f'{DATA}/exclusions.csv', index=False)
    # calisma bilesikleri (ayni standartlastirma)
    srows, sg = [], []
    for name in STUDY_ORDER:
        smi = STUDY[name]
        m, why = standardize(smi)
        assert why is None, (name, why)
        s_std = Chem.MolToSmiles(m)
        g = feat.featurize([s_std])[0]
        sg.append(dict(node_features=g.node_features.astype(np.float32), edge_index=g.edge_index.astype(np.int64),
                       edge_features=g.edge_features.astype(np.float32)))
        srows.append(dict(name=name, smiles_input=smi, smiles_std=s_std, key=Chem.MolToSmiles(m, isomericSmiles=False),
                          in_tox21_after_std=bool((comp['key'] == Chem.MolToSmiles(m, isomericSmiles=False)).any())))
    pd.DataFrame(srows).to_csv(f'{DATA}/study_compounds.csv', index=False)
    pickle.dump(sg, open(f'{DATA}/study_graphs.pkl', 'wb'))
    json.dump(summ, open(f'{DATA}/prep_summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))
    print(pd.DataFrame(srows)[['name', 'smiles_std', 'in_tox21_after_std']].to_string())


if __name__ == '__main__':
    main()
