# -*- coding: utf-8 -*-
"""Adim 5: performans ozetleri (gorev bazinda ve genel), benzerlik-siniflarina gore performans, ROC egrileri.
Toplulastirma kurali (tablolarda yazili olmali): her tohum icin once 12 gorevin ROC-AUC ortalamasi alinir;
sonra yedi tohum uzerinden ortalama ± SD (n-1 paydali) verilir. Gorev bazinda: yedi tohumun ortalama ± SD'si."""
import os, sys, json, glob
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve
from common import TASKS, RUNS, OUT, DATA, SPLITS, metrics, load_split

DESIGNS = ['scaffold', 'random', 'cluster']
BINS = [(0.0, 0.4), (0.4, 0.6), (0.6, 1.01)]
MIN_CLASS = 5


def load_runs(design):
    out = []
    for f in sorted(glob.glob(f'{RUNS}/{design}_s*/metrics.json')):
        out.append(json.load(open(f)))
    return out


def sd(x):
    x = np.asarray(x, float)
    return float(np.nanstd(x, ddof=1)) if np.sum(~np.isnan(x)) > 1 else float('nan')


def main():
    S = np.load(f'{DATA}/sim_count_morgan2.npy', mmap_mode='r')
    comp = pd.read_csv(f'{DATA}/compounds.csv'); Y = comp[TASKS].to_numpy(np.float32); N = len(Y)
    summ, per_task_rows, bin_rows, roc, calib_rows = [], [], [], {}, []
    for design in DESIGNS:
        runs = load_runs(design)
        if not runs:
            continue
        seeds = [r['seed'] for r in runs]
        A = np.array([r['test_auc'] for r in runs]); PRm = np.array([r['test_prauc'] for r in runs])
        V = np.array([r['valid_auc'] for r in runs])
        per_seed_auc = np.nanmean(A, 1); per_seed_pr = np.nanmean(PRm, 1); per_seed_val = np.nanmean(V, 1)
        summ.append(dict(design=design, n_runs=len(runs), seeds=f'{min(seeds)}-{max(seeds)}',
                         test_auc_mean=per_seed_auc.mean(), test_auc_sd=sd(per_seed_auc), test_auc_min=per_seed_auc.min(), test_auc_max=per_seed_auc.max(),
                         test_prauc_mean=per_seed_pr.mean(), test_prauc_sd=sd(per_seed_pr),
                         valid_auc_mean=per_seed_val.mean(), valid_auc_sd=sd(per_seed_val),
                         best_epoch_median=float(np.median([r['best_epoch'] for r in runs])), epochs_run_median=float(np.median([r['epochs_run'] for r in runs]))))
        for t, task in enumerate(TASKS):
            per_task_rows.append(dict(design=design, task=task, test_auc_mean=np.nanmean(A[:, t]), test_auc_sd=sd(A[:, t]),
                                      test_prauc_mean=np.nanmean(PRm[:, t]), test_prauc_sd=sd(PRm[:, t]),
                                      test_npos_mean=float(np.mean([r['test_npos'][t] for r in runs])), test_nlab_mean=float(np.mean([r['test_nlab'][t] for r in runs])),
                                      valid_auc_mean=np.nanmean(V[:, t])))
        # benzerlik siniflarina gore performans + ROC
        grid = np.linspace(0, 1, 101); roc_t = {t: [] for t in TASKS}
        for r in runs:
            seed = r['seed']; sp = load_split(design, seed)
            P = np.load(f'{RUNS}/{design}_s{seed}/prob_all.npy')
            te, tr = np.array(sp['test']), np.array(sp['train'])
            nn = np.asarray(S[np.ix_(te, tr)]).max(1)
            for (lo, hi) in BINS:
                sel = te[(nn >= lo) & (nn < hi)]
                aucs = np.full(len(TASKS), np.nan)
                if len(sel):
                    auc, _, npos, nlab = metrics(Y, P, sel)
                    ok = (npos >= MIN_CLASS) & ((nlab - npos) >= MIN_CLASS)
                    aucs = np.where(ok, auc, np.nan)
                bin_rows.append(dict(design=design, seed=seed, bin=f'{lo:.1f}-{min(hi, 1.0):.1f}', n_test=int(len(sel)), n_tasks_ok=int(np.sum(~np.isnan(aucs))),
                                     mean_auc=float(np.nanmean(aucs)) if np.any(~np.isnan(aucs)) else np.nan))
            for t, task in enumerate(TASKS):
                y = Y[te, t]; m = ~np.isnan(y)
                if m.sum():
                    calib_rows.append(dict(design=design, seed=seed, task=task, n=int(m.sum()), prevalence=float((y[m] == 1).mean()),
                                           mean_pred=float(P[te, t][m].mean()), brier=float(np.mean((P[te, t][m] - y[m]) ** 2))))
                if m.sum() and 0 < (y[m] == 1).sum() < m.sum():
                    fpr, tpr, _ = roc_curve(y[m], P[te, t][m]); roc_t[task].append(np.interp(grid, fpr, tpr).tolist())
        roc[design] = dict(fpr=grid.tolist(), tasks={t: dict(mean=np.mean(v, 0).tolist(), sd=np.std(v, 0, ddof=1).tolist(), n=len(v)) for t, v in roc_t.items() if v})
    pd.DataFrame(summ).to_csv(f'{OUT}/performance_summary.csv', index=False)
    pd.DataFrame(per_task_rows).to_csv(f'{OUT}/performance_by_task.csv', index=False)
    bdf = pd.DataFrame(bin_rows); bdf.to_csv(f'{OUT}/performance_by_similarity_bin_per_run.csv', index=False)
    bagg = bdf.groupby(['design', 'bin']).agg(n_test_mean=('n_test', 'mean'), tasks_ok_mean=('n_tasks_ok', 'mean'),
                                              auc_mean=('mean_auc', 'mean'), auc_sd=('mean_auc', lambda x: x.std(ddof=1)), n_runs_with_value=('mean_auc', lambda x: int(x.notna().sum()))).reset_index()
    bagg.to_csv(f'{OUT}/performance_by_similarity_bin.csv', index=False)
    json.dump(roc, open(f'{OUT}/roc_curves_mean_sd.json', 'w'))
    cdf = pd.DataFrame(calib_rows)
    cdf.groupby(['design', 'task']).agg(prevalence=('prevalence', 'mean'), mean_pred=('mean_pred', 'mean'), brier=('brier', 'mean')).reset_index().to_csv(f'{OUT}/calibration_summary_by_task.csv', index=False)
    cal_all = cdf.groupby(['design', 'seed']).agg(prevalence=('prevalence', 'mean'), mean_pred=('mean_pred', 'mean')).reset_index().groupby('design').mean(numeric_only=True)
    print('Kalibrasyon (gorev ortalamasi): ortalama tahmin vs. gercek aktif orani\n', cal_all[['prevalence', 'mean_pred']].round(3).to_string())
    pd.set_option('display.width', 200)
    print(pd.DataFrame(summ).round(4).to_string()); print(bagg.round(3).to_string())


if __name__ == '__main__':
    main()
