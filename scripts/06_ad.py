# -*- coding: utf-8 -*-
"""Adim 6: uygulanabilirlik alani (AD). Her kosu icin O KOSUNUN egitim kumesinden hesaplanir (esikler tohuma gore degisir).
 AD-sim : sayim-tabanli Morgan Tanimoto; egitimdeki en yakin k=5 komsunun ortalama benzerligi; esik = egitimin kendi
          (kendisi haric) dagiliminin %5'lik dilimi (egitimin %95'i icerde).
 AD-emb : modelin ogrendigi graf gommesi (okuma katmani cikisi, size=graph_feat_size) uzerinde Oklid mesafesi; k=5;
          esik = egitimin kendi dagiliminin %95'lik dilimi. Graf modeline dogrudan baglidir.
 AD-lev : onceki calismayla surekli olsun diye: 6 fizikokimyasal tanimlayici uzerinde kaldirac, h* = 3(p+1)/n (egitim kumesinden).
 Konsensus (birincil): AD-sim VE AD-emb icinde. AD-lev ek (tanimlayici uzayi) bilgi olarak raporlanir."""
import os, sys, json, glob
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors, rdFingerprintGenerator as rfg
from common import TASKS, RUNS, OUT, DATA, STUDY_ORDER, metrics, load_split
RDLogger.DisableLog('rdApp.*')
K = 5
DESIGNS = ['scaffold', 'random', 'cluster']


def descriptors(m):
    return [Descriptors.MolWt(m), Descriptors.MolLogP(m), Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m),
            rdMolDescriptors.CalcTPSA(m), Lipinski.NumRotatableBonds(m)]


def cache_inputs(comp, study):
    p1, p2, p3 = f'{DATA}/descriptors.npy', f'{DATA}/study_descriptors.npy', f'{DATA}/sim_study_to_all.npy'
    if not (os.path.exists(p1) and os.path.exists(p2) and os.path.exists(p3)):
        mols = [Chem.MolFromSmiles(s) for s in comp['smiles_std']]
        smols = [Chem.MolFromSmiles(s) for s in study['smiles_std']]
        np.save(p1, np.array([descriptors(m) for m in mols])); np.save(p2, np.array([descriptors(m) for m in smols]))
        gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)
        fps = [gen.GetCountFingerprint(m) for m in mols]
        np.save(p3, np.array([DataStructs.BulkTanimotoSimilarity(gen.GetCountFingerprint(m), fps) for m in smols], dtype=np.float32))
    return np.load(p1), np.load(p2), np.load(p3)


def knn_mean(M, k, largest):
    """M: (q, n) benzerlik ya da mesafe. Her satir icin en iyi k degerin ortalamasi."""
    part = np.partition(M, -k, axis=1)[:, -k:] if largest else np.partition(M, k - 1, axis=1)[:, :k]
    return part.mean(1)


def main():
    comp = pd.read_csv(f'{DATA}/compounds.csv'); study = pd.read_csv(f'{DATA}/study_compounds.csv')
    Y = comp[TASKS].to_numpy(np.float32)
    S = np.load(f'{DATA}/sim_count_morgan2.npy', mmap_mode='r')
    D, Ds, Sst = cache_inputs(comp, study)
    key2idx = {k: i for i, k in enumerate(comp['key'])}
    rows_study, rows_perf, rows_run = [], [], []
    for design in DESIGNS:
        for f in sorted(glob.glob(f'{RUNS}/{design}_s*/metrics.json')):
            seed = json.load(open(f))['seed']; d = f'{RUNS}/{design}_s{seed}'
            sp = load_split(design, seed); tr, te = np.array(sp['train']), np.array(sp['test'])
            tr_pos = {int(j): n for n, j in enumerate(tr)}
            E = np.load(f'{d}/emb_all.npy'); st = np.load(f'{d}/study.npz'); P = np.load(f'{d}/prob_all.npy')
            # ---- AD-sim
            Str = np.array(S[np.ix_(tr, tr)], dtype=np.float32); np.fill_diagonal(Str, -1.0)
            ref_sim = knn_mean(Str, K, True); t_sim = float(np.percentile(ref_sim, 5)); del Str
            q_sim_te = knn_mean(np.asarray(S[np.ix_(te, tr)]), K, True)
            Sst_tr = np.array(Sst[:, tr], dtype=np.float32)
            self_pos = {}      # calisma bilesigi Tox21'de ve bu kosunun egitiminde ise kendi kendine komsulugu dislanir
            for i_s, k_s in enumerate(study['key']):
                if k_s in key2idx and key2idx[k_s] in tr_pos:
                    self_pos[i_s] = tr_pos[key2idx[k_s]]; Sst_tr[i_s, self_pos[i_s]] = -1.0
            q_sim_st = knn_mean(Sst_tr, K, True)
            # ---- AD-emb
            Etr = torch.from_numpy(E[tr]); dd = torch.cdist(Etr, Etr); dd.fill_diagonal_(float('inf'))
            ref_d = knn_mean(dd.numpy(), K, False); t_emb = float(np.percentile(ref_d, 95)); del dd
            q_d_te = knn_mean(torch.cdist(torch.from_numpy(E[te]), Etr).numpy(), K, False)
            d_st = torch.cdist(torch.from_numpy(st['emb']), Etr).numpy()
            for i_s, pj in self_pos.items():
                d_st[i_s, pj] = np.inf
            q_d_st = knn_mean(d_st, K, False)
            # ---- AD-lev
            X = D[tr]; mu, sdv = X.mean(0), X.std(0); Xi = np.hstack([np.ones((len(X), 1)), (X - mu) / sdv]); inv = np.linalg.pinv(Xi.T @ Xi)
            hstar = 3 * 7 / len(X)
            lev = lambda V: np.einsum('ij,jk,ik->i', np.hstack([np.ones((len(V), 1)), (V - mu) / sdv]), inv, np.hstack([np.ones((len(V), 1)), (V - mu) / sdv]))
            h_te, h_st = lev(D[te]), lev(Ds)
            in_sim_te, in_emb_te = q_sim_te >= t_sim, q_d_te <= t_emb
            cons_te = in_sim_te & in_emb_te
            np.savez(f'{d}/ad.npz', q_sim_te=q_sim_te, q_d_te=q_d_te, h_te=h_te, q_sim_st=q_sim_st, q_d_st=q_d_st, h_st=h_st,
                     t_sim=t_sim, t_emb=t_emb, hstar=hstar)
            rows_run.append(dict(design=design, seed=seed, t_sim=t_sim, t_emb=t_emb, hstar=hstar, frac_test_in_sim=float(in_sim_te.mean()),
                                 frac_test_in_emb=float(in_emb_te.mean()), frac_test_in_consensus=float(cons_te.mean()), frac_test_in_lev=float((h_te <= hstar).mean())))
            for i, name in enumerate(study['name']):
                rows_study.append(dict(design=design, seed=seed, compound=name, knn_sim=float(q_sim_st[i]), sim_threshold=t_sim, in_sim=bool(q_sim_st[i] >= t_sim),
                                       knn_dist=float(q_d_st[i]), dist_threshold=t_emb, in_emb=bool(q_d_st[i] <= t_emb),
                                       h=float(h_st[i]), hstar=hstar, h_over_hstar=float(h_st[i] / hstar), in_lev=bool(h_st[i] <= hstar),
                                       consensus_in=bool(q_sim_st[i] >= t_sim and q_d_st[i] <= t_emb), training_compound=bool(i in self_pos)))
            # AD'ye gore test performansi (gorev bazinda en az 5 pozitif/5 negatif olan gorevlerin ortalamasi)
            for ad_name, mask in (('AD-sim', in_sim_te), ('AD-emb', in_emb_te), ('consensus', cons_te), ('AD-lev', h_te <= hstar)):
                for lab, sel in (('inside', te[mask]), ('outside', te[~mask])):
                    aucs = np.full(len(TASKS), np.nan)
                    if len(sel):
                        auc, _, npos, nlab = metrics(Y, P, sel); ok = (npos >= 5) & ((nlab - npos) >= 5); aucs = np.where(ok, auc, np.nan)
                    rows_perf.append(dict(design=design, seed=seed, ad=ad_name, region=lab, n_test=int(len(sel)), n_tasks_ok=int(np.sum(~np.isnan(aucs))),
                                          mean_auc=float(np.nanmean(aucs)) if np.any(~np.isnan(aucs)) else np.nan))
            print('AD', design, seed, f'inside(sim/emb/cons/lev) = {in_sim_te.mean():.2f}/{in_emb_te.mean():.2f}/{cons_te.mean():.2f}/{(h_te <= hstar).mean():.2f}', flush=True)
    pd.DataFrame(rows_run).to_csv(f'{OUT}/ad_per_run_thresholds.csv', index=False)
    ds = pd.DataFrame(rows_study); ds.to_csv(f'{OUT}/ad_study_compounds_per_run.csv', index=False)
    agg = ds.groupby(['design', 'compound']).agg(n_runs=('seed', 'size'), knn_sim_median=('knn_sim', 'median'), sim_threshold_median=('sim_threshold', 'median'),
                                                 in_sim_runs=('in_sim', 'sum'), knn_dist_median=('knn_dist', 'median'), dist_threshold_median=('dist_threshold', 'median'),
                                                 in_emb_runs=('in_emb', 'sum'), h_over_hstar_median=('h_over_hstar', 'median'), in_lev_runs=('in_lev', 'sum'),
                                                 consensus_in_runs=('consensus_in', 'sum'), training_compound_runs=('training_compound', 'sum')).reset_index()
    agg['compound'] = pd.Categorical(agg['compound'], STUDY_ORDER, ordered=True); agg = agg.sort_values(['design', 'compound'])
    agg.to_csv(f'{OUT}/ad_study_compounds.csv', index=False)
    pf = pd.DataFrame(rows_perf); pf.to_csv(f'{OUT}/ad_performance_per_run.csv', index=False)
    pagg = pf.groupby(['design', 'ad', 'region']).agg(n_test_mean=('n_test', 'mean'), tasks_ok_mean=('n_tasks_ok', 'mean'), auc_mean=('mean_auc', 'mean'),
                                                      auc_sd=('mean_auc', lambda x: x.std(ddof=1)), runs_with_value=('mean_auc', lambda x: int(x.notna().sum()))).reset_index()
    pagg.to_csv(f'{OUT}/ad_performance.csv', index=False)
    pd.set_option('display.width', 220)
    print(agg.round(3).to_string()); print(pagg.round(3).to_string())


if __name__ == '__main__':
    main()
