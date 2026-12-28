# -*- coding: utf-8 -*-
"""Adim 9: BAGIMSIZ dogrulama. Bu betik common.py'yi kullanmaz; 04-06. adimlarin yazdigi sayilari ham dosyalardan
(prob_all.npy, emb_all.npy, bolme JSON'lari, etiketler, benzerlik matrisi) yeniden hesaplar ve CSV/JSON ciktilariyla karsilastirir.
Sonuc: outputs/verification_report.json (+ ekrana PASS/FAIL).  Kullanim: python 09_verify_outputs.py"""
import os, sys, json, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics.pairwise import euclidean_distances

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, SPLITS, RUNS, OUT, HPO = (f'{ROOT}/{d}' for d in ('data', 'splits', 'runs', 'outputs', 'hpo'))
TASKS = ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD', 'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53']
DESIGNS = ['scaffold', 'random', 'cluster']
SEEDS = list(range(2026, 2033))
report, info = {}, {}


def check(name, ok, detail=''):
    report[name] = dict(passed=bool(ok), detail=detail)
    print(('PASS  ' if ok else 'FAIL  ') + name + (('  | ' + str(detail)) if detail != '' else ''), flush=True)


def per_task(Y, P, idx):
    auc, pr, npos, nlab = np.full(12, np.nan), np.full(12, np.nan), np.zeros(12, int), np.zeros(12, int)
    for t in range(12):
        y = Y[idx, t]; p = P[idx, t].astype(np.float64); m = ~np.isnan(y)
        nlab[t] = m.sum(); npos[t] = int((y[m] == 1).sum())
        if 0 < npos[t] < nlab[t]:
            auc[t] = roc_auc_score(y[m], p[m]); pr[t] = average_precision_score(y[m], p[m])
    return auc, pr, npos, nlab


def split(design, seed):
    s = json.load(open(f'{SPLITS}/{design}_s{seed}.json'))
    return np.array(s['train']), np.array(s['valid']), np.array(s['test'])


def main():
    comp = pd.read_csv(f'{DATA}/compounds.csv'); Y = comp[TASKS].to_numpy(float); N = len(comp)
    sc = pd.read_csv(f'{DATA}/scaffolds_clusters.csv').drop_duplicates('key').set_index('key').loc[comp['key']]
    scaf, clus = sc['scaffold'].to_numpy(), sc['cluster'].to_numpy()
    nonacyc = ~pd.Series(scaf).astype(str).str.startswith('__acyclic').to_numpy()
    study = pd.read_csv(f'{DATA}/study_compounds.csv')
    S = np.load(f'{DATA}/sim_count_morgan2.npy', mmap_mode='r'); D = np.load(f'{DATA}/descriptors.npy')

    # ---- 1. veri sayilari
    prep = json.load(open(f'{DATA}/prep_summary.json'))
    check('data_counts', N == prep['n_final'] == 7396 and int((~np.isnan(Y)).sum()) == prep['n_labels_total'] == 73538 and comp['key'].is_unique,
          f"graphs={N}, labels={int((~np.isnan(Y)).sum())}, missing={np.isnan(Y).mean():.4f}")

    # ---- 2-3. bolmeler: ayrik, kapsayici, iskelet / kume ayrimi
    bad_disjoint, bad_cover, shared = [], [], {}
    for design in DESIGNS:
        for seed in SEEDS:
            tr, va, te = split(design, seed); st = [set(tr.tolist()), set(va.tolist()), set(te.tolist())]
            if (st[0] & st[1]) or (st[0] & st[2]) or (st[1] & st[2]):
                bad_disjoint.append((design, seed))
            if len(st[0] | st[1] | st[2]) != N or len(tr) + len(va) + len(te) != N:
                bad_cover.append((design, seed))
            sh = {}
            for nm, g in (('scaffold', scaf), ('cluster', clus)):
                gt, gv, ge = (set(g[x][nonacyc[x]] if nm == 'scaffold' else g[x]) for x in (tr, va, te))
                sh[nm] = dict(test_in_train=len(ge & gt), valid_in_train=len(gv & gt), test_in_valid=len(ge & gv))
            shared[f'{design}_s{seed}'] = sh
    check('splits_disjoint', not bad_disjoint, bad_disjoint or 'train/valid/test pairwise disjoint in all 21 splits')
    check('splits_cover_all_compounds', not bad_cover, bad_cover or f'each split covers all {N} compounds exactly once')
    sc_ok = all(v['scaffold']['test_in_train'] == 0 and v['scaffold']['valid_in_train'] == 0 and v['scaffold']['test_in_valid'] == 0 for k, v in shared.items() if k.startswith('scaffold'))
    cl_ok = all(v['cluster']['test_in_train'] == 0 and v['cluster']['valid_in_train'] == 0 and v['cluster']['test_in_valid'] == 0 for k, v in shared.items() if k.startswith('cluster'))
    check('scaffold_design_no_shared_ring_scaffold', sc_ok, 'no non-acyclic Murcko scaffold shared between train/valid/test (7 seeds)')
    check('cluster_design_no_shared_cluster', cl_ok, 'no Butina cluster shared between train/valid/test (7 seeds)')
    info['random_design_shared_scaffolds_test_in_train_mean'] = float(np.mean([shared[f'random_s{s}']['scaffold']['test_in_train'] for s in SEEDS]))
    info['cluster_design_shared_scaffolds_test_in_train_mean'] = float(np.mean([shared[f'cluster_s{s}']['scaffold']['test_in_train'] for s in SEEDS]))

    # ---- 4-5. her kosu: metriklerin ham olasiliklardan yeniden hesabi + egitim gecmisi
    run_dirs = [(f'{d}_s{s}', d, s) for d in DESIGNS for s in SEEDS] + [(f'legacycfg_scaffold_s{s}', 'scaffold', s) for s in SEEDS] + [('rerun_scaffold_s2026', 'scaffold', 2026)]
    worst_metric, hist_bad, size_bad, n_runs = 0.0, [], [], 0
    metr = {}
    for dname, design, seed in run_dirs:
        d = f'{RUNS}/{dname}'
        if not os.path.exists(f'{d}/metrics.json'):
            hist_bad.append((dname, 'metrics.json yok')); continue
        n_runs += 1
        m = json.load(open(f'{d}/metrics.json')); metr[dname] = m
        P = np.load(f'{d}/prob_all.npy'); tr, va, te = split(design, seed)
        if (m['n_train'], m['n_valid'], m['n_test']) != (len(tr), len(va), len(te)) or P.shape != (N, 12):
            size_bad.append(dname)
        for part, idx in (('valid', va), ('test', te)):
            auc, pr, npos, nlab = per_task(Y, P, idx)
            for a, b in ((auc, np.array(m[f'{part}_auc'], float)), (pr, np.array(m[f'{part}_prauc'], float))):
                diff = np.nanmax(np.abs(a - b)) if not np.all(np.isnan(a) & np.isnan(b)) else 0.0
                nan_mismatch = bool(np.any(np.isnan(a) != np.isnan(b)))
                worst_metric = max(worst_metric, diff if np.isfinite(diff) else 1.0, 1.0 if nan_mismatch else 0.0)
            if part == 'test':
                if not (np.array_equal(npos, m['test_npos']) and np.array_equal(nlab, m['test_nlab'])):
                    size_bad.append(dname + ':counts')
        # erken durdurma: ayni kural ile en iyi epoch'un yeniden bulunmasi
        h = pd.read_csv(f'{d}/history.csv'); best, bep = -1.0, -1
        for e, v in zip(h['epoch'], h['val_auc']):
            if v > best + 1e-5:
                best, bep = v, int(e)
        pat, maxep = 15, 100
        ok_stop = (m['best_epoch'] == bep and m['epochs_run'] == len(h) and (len(h) - bep == pat or len(h) == maxep))
        ok_restore = abs(m['valid_mean_auc'] - float(h.loc[h['epoch'] == bep, 'val_auc'].iloc[0])) < 1e-4
        if not (ok_stop and ok_restore):
            hist_bad.append((dname, dict(best_epoch=m['best_epoch'], rule=bep, epochs_run=m['epochs_run'], rows=len(h), restore_ok=ok_restore)))
    check('runs_present', n_runs == len(run_dirs), f'{n_runs}/{len(run_dirs)} run folders with metrics.json')
    check('split_sizes_match_metrics', not size_bad, size_bad or 'n_train/n_valid/n_test and test label counts match')
    check('metrics_recomputed_from_prob_all', worst_metric < 1e-9, f'max |recomputed - stored| over AUC/PR-AUC, valid+test, all runs = {worst_metric:.2e}')
    check('early_stopping_rule_and_best_epoch_restore', not hist_bad, hist_bad or 'best_epoch, epochs_run, patience=15/max=100 and restored valid AUC consistent with history')

    # ---- 6. toplulastirma
    summ = pd.read_csv(f'{OUT}/performance_summary.csv').set_index('design'); worst_agg = 0.0
    for design in DESIGNS:
        a = np.array([np.nanmean(metr[f'{design}_s{s}']['test_auc']) for s in SEEDS]); p = np.array([np.nanmean(metr[f'{design}_s{s}']['test_prauc']) for s in SEEDS])
        worst_agg = max(worst_agg, abs(a.mean() - summ.loc[design, 'test_auc_mean']), abs(a.std(ddof=1) - summ.loc[design, 'test_auc_sd']),
                        abs(p.mean() - summ.loc[design, 'test_prauc_mean']), abs(p.std(ddof=1) - summ.loc[design, 'test_prauc_sd']))
        info[f'{design}_per_seed_test_auc'] = {int(s): round(float(x), 4) for s, x in zip(SEEDS, a)}
    check('aggregation_matches_summary_csv', worst_agg < 1e-9, f'max difference = {worst_agg:.2e}')

    # ---- 7. AD'nin bagimsiz yeniden hesabi (21 kosu)
    thr = pd.read_csv(f'{OUT}/ad_per_run_thresholds.csv').set_index(['design', 'seed']); worst_t, worst_f, nbad = 0.0, 0.0, 0
    flags = pd.read_csv(f'{OUT}/ad_study_compounds_per_run.csv'); key2idx = {k: i for i, k in enumerate(comp['key'])}; flag_bad = []
    nn_extra = {}
    for design in DESIGNS:
        for seed in SEEDS:
            tr, va, te = split(design, seed); E = np.load(f'{RUNS}/{design}_s{seed}/emb_all.npy').astype(np.float64)
            Str = np.array(S[np.ix_(tr, tr)], dtype=np.float32); np.fill_diagonal(Str, -1.0)
            t_sim = float(np.percentile(np.sort(Str, axis=1)[:, -5:].mean(1), 5)); del Str
            Ste = np.array(S[np.ix_(te, tr)], dtype=np.float32); q_sim = np.sort(Ste, axis=1)[:, -5:].mean(1); nn = Ste.max(1)
            nn_extra[(design, seed)] = (float((nn >= 0.9).mean()), float((nn >= 0.999).mean()))
            dtr = euclidean_distances(E[tr], E[tr]); np.fill_diagonal(dtr, np.inf)
            t_emb = float(np.percentile(np.sort(dtr, axis=1)[:, :5].mean(1), 95)); del dtr
            q_emb = np.sort(euclidean_distances(E[te], E[tr]), axis=1)[:, :5].mean(1)
            X = D[tr]; mu, sd = X.mean(0), X.std(0); Z = lambda V: np.hstack([np.ones((len(V), 1)), (V - mu) / sd])
            inv = np.linalg.inv(Z(X).T @ Z(X)); hstar = 3 * 7 / len(tr); h = np.einsum('ij,jk,ik->i', Z(D[te]), inv, Z(D[te]))
            r = thr.loc[(design, seed)]
            f_s, f_e, f_c, f_l = float((q_sim >= t_sim).mean()), float((q_emb <= t_emb).mean()), float(((q_sim >= t_sim) & (q_emb <= t_emb)).mean()), float((h <= hstar).mean())
            worst_t = max(worst_t, abs(t_sim - r['t_sim']), abs(t_emb - r['t_emb']) / r['t_emb'], abs(hstar - r['hstar']))
            dfrac = max(abs(f_s - r['frac_test_in_sim']), abs(f_e - r['frac_test_in_emb']), abs(f_c - r['frac_test_in_consensus']), abs(f_l - r['frac_test_in_lev']))
            worst_f = max(worst_f, dfrac); nbad += dfrac > 0.003
            # calisma bilesenlerinin egitim uyeligi
            fl = flags[(flags['design'] == design) & (flags['seed'] == seed)].set_index('compound')['training_compound']; trs = set(tr.tolist())
            for _, row in study.iterrows():
                exp = bool(row['key'] in key2idx and key2idx[row['key']] in trs)
                if bool(fl.loc[row['name']]) != exp:
                    flag_bad.append((design, seed, row['name']))
    check('ad_thresholds_recomputed', worst_t < 1e-3, f'max difference in t_sim / relative t_emb / h* over 21 runs = {worst_t:.2e}')
    check('ad_test_fractions_recomputed', worst_f <= 0.003 and nbad == 0, f'max difference in fraction of test compounds inside AD = {worst_f:.4f} (<= 2 compounds of ~741)')
    check('study_training_membership_flags', not flag_bad, flag_bad or 'training_compound flag equals split membership for all study compounds, 21 runs')
    info['test_nn_ge_0.9_and_ge_0.999_mean_by_design'] = {dz: [round(float(np.mean([nn_extra[(dz, s)][i] for s in SEEDS])), 4) for i in (0, 1)] for dz in DESIGNS}

    # ---- 8. calisma bilesenlerinin tahmin ozeti
    wp = 0.0
    for design in DESIGNS:
        long = pd.read_csv(f'{OUT}/study_predictions_{design}_long.csv'); arr = np.stack([np.load(f'{RUNS}/{design}_s{s}/study.npz')['prob'] for s in SEEDS])
        for i, nm in enumerate(study['name']):
            for t, task in enumerate(TASKS):
                row = long[(long['compound'] == nm) & (long['task'] == task)].iloc[0]
                wp = max(wp, abs(arr[:, i, t].mean() - row['mean']), abs(arr[:, i, t].std(ddof=1) - row['sd']))
    check('study_prediction_table_recomputed', wp < 1e-6, f'max |recomputed - table| (mean, SD over 7 runs) = {wp:.2e}')

    # ---- 9. tekrarlanabilirlik, eski yapilandirma, HPO
    a, b = np.load(f'{RUNS}/scaffold_s2026/prob_all.npy'), np.load(f'{RUNS}/rerun_scaffold_s2026/prob_all.npy')
    ea, eb = np.load(f'{RUNS}/scaffold_s2026/emb_all.npy'), np.load(f'{RUNS}/rerun_scaffold_s2026/emb_all.npy')
    check('rerun_bit_identical', np.array_equal(a, b) and np.array_equal(ea, eb), 'scaffold seed 2026 retrained from scratch: probabilities and embeddings bit-identical')
    leg = json.load(open(f'{HPO}/legacy_config.json'))['selected']; keys = ('num_layers', 'num_timesteps', 'graph_feat_size', 'dropout', 'lr', 'weight_decay', 'batch_size', 'balanced')
    sel = json.load(open(f'{HPO}/selected_config.json'))['selected']
    leg_ok = all({k: metr[f'legacycfg_scaffold_s{s}']['cfg'][k] for k in keys} == {k: leg[k] for k in keys} for s in SEEDS)
    fin_ok = all({k: metr[f'{d}_s{s}']['cfg'][k] for k in keys} == {k: sel[k] for k in keys} for d in DESIGNS for s in SEEDS)
    check('configs_used_by_runs', leg_ok and fin_ok, 'final runs use selected_config.json; sensitivity runs use legacy_config.json')
    rows = [json.loads(l) for f in glob.glob(f'{HPO}/results_*.jsonl') for l in open(f)]; h = pd.DataFrame(rows)
    g = h.groupby('cfg_id')['best_val_auc'].agg(['mean', 'min', 'count']); nonleg = g.drop(index=0)
    top = nonleg['mean'].sort_values(ascending=False)
    check('hpo_complete_and_selection_reproduced', int(g['count'].min()) == 2 and len(g) == 31 and int(top.index[0]) == json.load(open(f'{HPO}/selected_config.json'))['selected_cfg_id'],
          f"31 configurations x 2 splits; argmax of mean validation AUC among searched configs = cfg {int(top.index[0])}; legacy mean {g.loc[0, 'mean']:.4f}")
    info['hpo_top5'] = {int(i): round(float(v), 4) for i, v in top.head(5).items()}; info['hpo_legacy'] = round(float(g.loc[0, 'mean']), 4)
    hv = set(); [hv.update(split('scaffold', s)[1].tolist()) for s in (1000, 1001)]
    info['hpo_valid_overlap_with_final_scaffold_test'] = {int(s): round(len(hv & set(split('scaffold', s)[2].tolist())) / len(split('scaffold', s)[2]), 3) for s in SEEDS}

    ok = sum(v['passed'] for v in report.values())
    json.dump(dict(n_checks=len(report), n_passed=ok, checks=report, info=info), open(f'{OUT}/verification_report.json', 'w'), indent=1)
    print(f'\n{ok}/{len(report)} checks passed -> outputs/verification_report.json', flush=True)
    sys.exit(0 if ok == len(report) else 1)


if __name__ == '__main__':
    main()
