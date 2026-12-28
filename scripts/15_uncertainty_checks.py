# -*- coding: utf-8 -*-
"""Adim 15 (Ek B3-B5): egitim YOK, mevcut AttentiveFP tahminlerini kullanir.
 B3: test kumesi ornekleme hatasi — bilesik duzeyinde bootstrap (1000, tohum 20261223) ile 12 gorev ortalama ROC-AUC'nin %95 araligi.
 B4: HPO-temiz test alt kumesi — iki HPO bolmesinin (iskelet tohum 1000/1001) dogrulama kumelerindeki test bilesikleri cikarilir.
 B5: Mondrian (sinif-kosullu) endüktif konformal tahmin — kalibrasyon = kosunun dogrulama kumesi; eps in {0.10, 0.20}; test kapsamasi AD ici/disi; calisma bilesikleri icin p-degerleri.
Cikti: outputs/bootstrap_ci_per_run.csv, bootstrap_ci_summary.csv, hpo_clean_subset.csv, hpo_clean_summary.csv, conformal_test_coverage_per_run.csv, conformal_test_coverage.csv,
       conformal_study_compounds.csv, figures/fig_conformal_coverage.png/.pdf"""
import os, sys, json
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy.stats import rankdata
from common import TASKS, RUNS, OUT, DATA, SPLITS, ROOT, STUDY_ORDER, metrics, load_split

DESIGNS = ['scaffold', 'random', 'cluster']
SEEDS = list(range(2026, 2033))
EPS = (0.10, 0.20)
NB = 1000
FIG = f'{ROOT}/figures'


def sd(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')


def auc_fast(y, p):
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def mean_auc(Yt, Pt):
    v = []
    for t in range(Yt.shape[1]):
        m = ~np.isnan(Yt[:, t]); v.append(auc_fast(Yt[m, t], Pt[m, t]))
    return float(np.nanmean(v))


def cp_pvalues(p_cal, y_cal, p_new):
    """Mondrian ICP: nonconformity alpha = 1 - p_hat(true class). Doner (p-deger sinif 0, p-deger sinif 1)."""
    out = []
    for c in (0, 1):
        a_cal = np.sort(1.0 - p_cal[y_cal == 1]) if c == 1 else np.sort(p_cal[y_cal == 0])
        a_new = (1.0 - p_new) if c == 1 else p_new
        cnt = len(a_cal) - np.searchsorted(a_cal, a_new, side='left')      # #{alpha_cal >= alpha_new}
        out.append((cnt + 1.0) / (len(a_cal) + 1.0))
    return out[0], out[1]


def set_label(in0, in1):
    return np.where(in0 & in1, 'both', np.where(in1, 'active', np.where(in0, 'inactive', 'empty')))


def main():
    comp = pd.read_csv(f'{DATA}/compounds.csv'); Y = comp[TASKS].to_numpy(np.float64); N = len(Y)
    hpo_valid = set()
    for s in (1000, 1001):
        hpo_valid |= set(json.load(open(f'{SPLITS}/scaffold_s{s}.json'))['valid'])
    print(f'HPO dogrulama kumeleri birlesimi: {len(hpo_valid)} bilesik', flush=True)
    rows_b, rows_h, rows_c, rows_s = [], [], [], []
    for di, design in enumerate(DESIGNS):
        for seed in SEEDS:
            d = f'{RUNS}/{design}_s{seed}'
            sp = load_split(design, seed); tr, va, te = (np.array(sp[k]) for k in ('train', 'valid', 'test'))
            P = np.load(f'{d}/prob_all.npy').astype(np.float64); met = json.load(open(f'{d}/metrics.json'))
            # ---------------- B3 bootstrap
            Yte, Pte = Y[te], P[te]
            point = mean_auc(Yte, Pte)
            assert abs(point - met['test_mean_auc']) < 1e-9, (design, seed, point, met['test_mean_auc'])
            rng = np.random.default_rng([20261223, di, seed]); n = len(te); bs = np.empty(NB)
            for b in range(NB):
                ii = rng.integers(0, n, n); bs[b] = mean_auc(Yte[ii], Pte[ii])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows_b.append(dict(design=design, seed=seed, auc=point, ci_lo=lo, ci_hi=hi, half_width=(hi - lo) / 2, boot_sd=float(bs.std(ddof=1))))
            # ---------------- B4 HPO-temiz altkume
            keep = np.array([i for i in te if i not in hpo_valid]); removed = len(te) - len(keep)
            a_full = float(np.nanmean(metrics(Y.astype(np.float32), P, te)[0])); a_clean = float(np.nanmean(metrics(Y.astype(np.float32), P, keep)[0]))
            rows_h.append(dict(design=design, seed=seed, n_test=len(te), n_removed=removed, frac_removed=removed / len(te), auc_full=a_full, auc_clean=a_clean, diff=a_clean - a_full))
            # ---------------- B5 konformal
            ad = np.load(f'{d}/ad.npz'); cons_te = (ad['q_sim_te'] >= float(ad['t_sim'])) & (ad['q_d_te'] <= float(ad['t_emb']))
            cons_full = np.zeros(N, bool); cons_full[te] = cons_te
            cons_st = (ad['q_sim_st'] >= float(ad['t_sim'])) & (ad['q_d_st'] <= float(ad['t_emb']))
            S = np.load(f'{d}/study.npz')['prob'].astype(np.float64)
            acc = {(e, r): dict(n=0, n_pos=0, n_neg=0, cov=0, cov_pos=0, cov_neg=0, single=0, both=0, empty=0, single_correct=0) for e in EPS for r in ('all', 'inside', 'outside')}
            for t, task in enumerate(TASKS):
                cal = va[~np.isnan(Y[va, t])]; y_cal = Y[cal, t].astype(int); p_cal = P[cal, t]
                if (y_cal == 1).sum() < 3 or (y_cal == 0).sum() < 3:
                    continue
                tl = te[~np.isnan(Y[te, t])]; y = Y[tl, t].astype(int); p = P[tl, t]
                p0, p1 = cp_pvalues(p_cal, y_cal, p)
                ins = cons_full[tl]
                for e in EPS:
                    in0, in1 = p0 > e, p1 > e; covered = np.where(y == 1, in1, in0); size = in0.astype(int) + in1.astype(int)
                    for r, msk in (('all', np.ones(len(tl), bool)), ('inside', ins), ('outside', ~ins)):
                        a = acc[(e, r)]; mm = msk
                        a['n'] += int(mm.sum()); a['n_pos'] += int((y[mm] == 1).sum()); a['n_neg'] += int((y[mm] == 0).sum())
                        a['cov'] += int(covered[mm].sum()); a['cov_pos'] += int(covered[mm & (y == 1)].sum()); a['cov_neg'] += int(covered[mm & (y == 0)].sum())
                        a['single'] += int((size[mm] == 1).sum()); a['both'] += int((size[mm] == 2).sum()); a['empty'] += int((size[mm] == 0).sum())
                        a['single_correct'] += int((covered[mm] & (size[mm] == 1)).sum())
                # calisma bilesikleri
                q0, q1 = cp_pvalues(p_cal, y_cal, S[:, t])
                for i, name in enumerate(STUDY_ORDER):
                    lab = str(set_label(np.array([q0[i] > 0.20]), np.array([q1[i] > 0.20]))[0])
                    rows_s.append(dict(design=design, seed=seed, compound=name, task=task, score=S[i, t], p_inactive=q0[i], p_active=q1[i], set_eps20=lab,
                                       set_eps10=str(set_label(np.array([q0[i] > 0.10]), np.array([q1[i] > 0.10]))[0]), consensus_in=bool(cons_st[i]),
                                       n_cal_pos=int((y_cal == 1).sum()), n_cal_neg=int((y_cal == 0).sum())))
            for (e, r), a in acc.items():
                rows_c.append(dict(design=design, seed=seed, eps=e, region=r, n_entries=a['n'], n_pos=a['n_pos'], n_neg=a['n_neg'],
                                   coverage=a['cov'] / max(a['n'], 1), coverage_active=a['cov_pos'] / max(a['n_pos'], 1), coverage_inactive=a['cov_neg'] / max(a['n_neg'], 1),
                                   frac_single=a['single'] / max(a['n'], 1), frac_both=a['both'] / max(a['n'], 1), frac_empty=a['empty'] / max(a['n'], 1),
                                   accuracy_single=a['single_correct'] / max(a['single'], 1)))
            print(f'{design} s{seed}: AUC {point:.4f} [{lo:.4f}, {hi:.4f}]  clean {a_clean:.4f} (removed {removed})  '
                  f'cov(eps=.2,all) {rows_c[-3]["coverage"]:.3f}', flush=True)
    pd.set_option('display.width', 250)
    b = pd.DataFrame(rows_b); b.to_csv(f'{OUT}/bootstrap_ci_per_run.csv', index=False)
    bs = b.groupby('design').agg(auc_mean=('auc', 'mean'), auc_sd_over_seeds=('auc', sd), ci_half_width_median=('half_width', 'median'), ci_half_width_mean=('half_width', 'mean'),
                                 boot_sd_mean=('boot_sd', 'mean')).reset_index(); bs.to_csv(f'{OUT}/bootstrap_ci_summary.csv', index=False)
    print('\nBOOTSTRAP\n', bs.round(4).to_string(index=False))
    h = pd.DataFrame(rows_h); h.to_csv(f'{OUT}/hpo_clean_subset.csv', index=False)
    hs = h.groupby('design').agg(n_removed_mean=('n_removed', 'mean'), frac_removed_mean=('frac_removed', 'mean'), auc_full_mean=('auc_full', 'mean'), auc_clean_mean=('auc_clean', 'mean'),
                                 diff_mean=('diff', 'mean'), diff_sd=('diff', sd), diff_min=('diff', 'min'), diff_max=('diff', 'max'),
                                 n_pos=('diff', lambda x: int((x > 0).sum()))).reset_index(); hs.to_csv(f'{OUT}/hpo_clean_summary.csv', index=False)
    print('\nHPO-CLEAN\n', hs.round(4).to_string(index=False))
    c = pd.DataFrame(rows_c); c.to_csv(f'{OUT}/conformal_test_coverage_per_run.csv', index=False)
    cols = ['n_entries', 'n_pos', 'coverage', 'coverage_active', 'coverage_inactive', 'frac_single', 'frac_both', 'frac_empty', 'accuracy_single']
    g = c.groupby(['design', 'eps', 'region'])[cols]; cs = g.mean().add_suffix('_mean').join(g.agg(sd).add_suffix('_sd')).reset_index()
    cs['region'] = pd.Categorical(cs['region'], ['all', 'inside', 'outside'], ordered=True); cs = cs.sort_values(['design', 'eps', 'region'])
    cs.to_csv(f'{OUT}/conformal_test_coverage.csv', index=False)
    print('\nCONFORMAL (mean over 7 runs)\n', cs[['design', 'eps', 'region', 'n_entries_mean', 'coverage_mean', 'coverage_active_mean', 'coverage_inactive_mean', 'frac_single_mean', 'frac_both_mean',
                                                  'frac_empty_mean', 'accuracy_single_mean']].round(3).to_string(index=False))
    s = pd.DataFrame(rows_s); s.to_csv(f'{OUT}/conformal_study_per_run.csv', index=False)

    def modal(x):
        vc = x.value_counts(); return vc.index[0]
    ss = s.groupby(['design', 'compound', 'task']).agg(score_mean=('score', 'mean'), score_sd=('score', sd), p_active_median=('p_active', 'median'), p_inactive_median=('p_inactive', 'median'),
                                                       modal_set_eps20=('set_eps20', modal), runs_modal=('set_eps20', lambda x: int((x == modal(x)).sum())),
                                                       modal_set_eps10=('set_eps10', modal), consensus_runs=('consensus_in', 'sum'), n_runs=('seed', 'size')).reset_index()
    ss['compound'] = pd.Categorical(ss['compound'], STUDY_ORDER, ordered=True); ss['task'] = pd.Categorical(ss['task'], TASKS, ordered=True)
    ss = ss.sort_values(['design', 'compound', 'task']); ss.to_csv(f'{OUT}/conformal_study_compounds.csv', index=False)
    print('\nSTUDY (scaffold, five endpoints, eps=0.20)')
    five = ['NR-AhR', 'NR-ER', 'SR-ARE', 'SR-MMP', 'SR-p53']
    print(ss[(ss.design == 'scaffold') & ss.task.isin(five)][['compound', 'task', 'score_mean', 'p_active_median', 'p_inactive_median', 'modal_set_eps20', 'runs_modal', 'consensus_runs']].round(3).to_string(index=False))
    # ---------------- sekil
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, e in zip(axes, EPS):
        w = 0.13; xs = np.arange(3)
        for k, (reg, col) in enumerate((('inside', '#2a6f97'), ('outside', '#c8553d'))):
            for j, (cls, hatch) in enumerate((('coverage_inactive', ''), ('coverage_active', '//'))):
                vals = [cs[(cs.design == dn) & (cs.eps == e) & (cs.region == reg)][cls + '_mean'].iloc[0] for dn in DESIGNS]
                errs = [cs[(cs.design == dn) & (cs.eps == e) & (cs.region == reg)][cls + '_sd'].iloc[0] for dn in DESIGNS]
                ax.bar(xs + (k * 2 + j - 1.5) * w, vals, w, yerr=errs, color=col, hatch=hatch, edgecolor='white', linewidth=0.5, capsize=2,
                       label=f'{"inside" if reg == "inside" else "outside"} AD, {"inactive" if j == 0 else "active"}')
        ax.axhline(1 - e, color='k', ls='--', lw=1); ax.set_xticks(xs); ax.set_xticklabels(DESIGNS); ax.set_title(f'ε = {e:.2f} (nominal coverage {1 - e:.2f})', fontsize=10)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel('class-conditional test coverage'); axes[1].legend(fontsize=7, loc='lower right', ncol=1, frameon=False)
    plt.tight_layout(); os.makedirs(FIG, exist_ok=True); plt.savefig(f'{FIG}/fig_conformal_coverage.png', dpi=200); plt.savefig(f'{FIG}/fig_conformal_coverage.pdf'); plt.close()


if __name__ == '__main__':
    main()
