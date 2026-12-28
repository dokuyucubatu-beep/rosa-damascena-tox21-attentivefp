# -*- coding: utf-8 -*-
"""Adim 10: ek analizler (05/06'nin sonuclarini degistirmez, yalnizca onlari daha adil okumak icin).
 (a) Gorev-eslestirmeli benzerlik siniflari: 05'te her sinifta AUC, o sinifta >=5 pozitif ve >=5 negatifi olan gorevlerin ortalamasidir;
     sinifler arasinda gorev kumesi farkli olabilir. Burada her kosu icin UC sinifta birden yeterli veri olan gorevler secilir ve AUC yalnizca onlarda hesaplanir.
 (b) Gorev-eslestirmeli AD karsilastirmasi: 'disarida' grubunda yeterli veri olan gorevlerde, ayni gorevlerde 'icerde' AUC'si ile fark.
 (c) Guvenilirlik (kalibrasyon) tablosu: test kumelerindeki tahmin skorlari araliklara ayrilir; her aralikta gozlenen aktif orani. Brier ve ECE.
 (d) Skor duzeyi: gonderilen (sinif agirlikli) yapilandirma ile secilen yapilandirmanin ayni yedi iskelet-dengeli bolmedeki ortalama skoru (test etiketleri ve 96 calisma-bilesigi cifti).
Cikti: outputs/similarity_bins_task_matched.csv, ad_performance_task_matched.csv, calibration_reliability_bins.csv, calibration_overall.csv, score_level_legacy_vs_selected.csv,
       figures/fig_reliability.png, figures/fig_auc_vs_similarity.png (gorev-eslestirmeli degerlerle; 07 artik bu sekli uretmez)"""
import os, sys, json
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import TASKS, RUNS, OUT, DATA, ROOT, metrics, load_split

DESIGNS = ['scaffold', 'random', 'cluster']; SEEDS = list(range(2026, 2033)); MIN = 5
BINS = [(0.0, 0.4), (0.4, 0.6), (0.6, 1.01)]; BIN_NAMES = ['0.0-0.4', '0.4-0.6', '0.6-1.0']
EDGES = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0001]
OI = dict(scaffold='#0072B2', random='#E69F00', cluster='#009E73')
DLAB = dict(scaffold='Scaffold-balanced split', random='Random split', cluster='Similarity-cluster split')


def enough(npos, nlab):
    return (npos >= MIN) & ((nlab - npos) >= MIN)


def sd(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')


def main():
    comp = pd.read_csv(f'{DATA}/compounds.csv'); Y = comp[TASKS].to_numpy(np.float32)
    S = np.load(f'{DATA}/sim_count_morgan2.npy', mmap_mode='r')
    bin_rows, ad_rows, cal_rows, pooled = [], [], [], {d: [] for d in DESIGNS}
    for design in DESIGNS:
        for seed in SEEDS:
            sp = load_split(design, seed); tr, te = np.array(sp['train']), np.array(sp['test'])
            d = f'{RUNS}/{design}_s{seed}'; P = np.load(f'{d}/prob_all.npy'); ad = np.load(f'{d}/ad.npz')
            # (a) gorev-eslestirmeli benzerlik siniflari
            nn = np.asarray(S[np.ix_(te, tr)]).max(1); res = []
            for lo, hi in BINS:
                sel = te[(nn >= lo) & (nn < hi)]
                if len(sel):
                    auc, _, npos, nlab = metrics(Y, P, sel); res.append((auc, enough(npos, nlab), len(sel)))
                else:
                    res.append((np.full(12, np.nan), np.zeros(12, bool), 0))
            ok = np.logical_and.reduce([r[1] for r in res])
            row = dict(design=design, seed=seed, n_tasks_matched=int(ok.sum()), tasks=','.join(np.array(TASKS)[ok]))
            for name, r in zip(BIN_NAMES, res):
                row[f'auc_{name}'] = float(np.nanmean(r[0][ok])) if ok.any() else np.nan; row[f'n_{name}'] = r[2]
            bin_rows.append(row)
            # (b) gorev-eslestirmeli AD
            in_sim, in_emb = ad['q_sim_te'] >= float(ad['t_sim']), ad['q_d_te'] <= float(ad['t_emb']); in_lev = ad['h_te'] <= float(ad['hstar'])
            for nm, mask in (('AD-sim', in_sim), ('AD-emb', in_emb), ('consensus', in_sim & in_emb), ('AD-lev', in_lev)):
                if mask.all() or (~mask).sum() == 0:
                    continue
                a_o, _, np_o, nl_o = metrics(Y, P, te[~mask]); a_i, _, np_i, nl_i = metrics(Y, P, te[mask])
                ok = enough(np_o, nl_o) & enough(np_i, nl_i)
                if ok.any():
                    ad_rows.append(dict(design=design, seed=seed, ad=nm, n_tasks=int(ok.sum()), n_out=int((~mask).sum()), auc_inside=float(np.mean(a_i[ok])),
                                        auc_outside=float(np.mean(a_o[ok])), diff=float(np.mean(a_i[ok]) - np.mean(a_o[ok]))))
            # (c) guvenilirlik: test kumesindeki tum (bilesik, gorev) ciftleri
            m = ~np.isnan(Y[te]); p, y = P[te][m], Y[te][m]; pooled[design].append((p, y))
            for t, task in enumerate(TASKS):
                mt = ~np.isnan(Y[te, t]); pt, yt = P[te, t][mt], Y[te, t][mt]; ref = np.mean((yt - yt.mean()) ** 2)
                cal_rows.append(dict(design=design, seed=seed, task=task, n=int(mt.sum()), prev=float(yt.mean()), mean_pred=float(pt.mean()), brier=float(np.mean((pt - yt) ** 2)), brier_ref=float(ref)))
    b = pd.DataFrame(bin_rows); b.to_csv(f'{OUT}/similarity_bins_task_matched_per_run.csv', index=False)
    cols = [f'auc_{n}' for n in BIN_NAMES]
    bagg = b.groupby('design').agg(**{'runs_with_matched_tasks': ('n_tasks_matched', lambda x: int((x > 0).sum())), 'tasks_matched_mean': ('n_tasks_matched', 'mean')},
                                   **{c + '_mean': (c, 'mean') for c in cols}, **{c + '_sd': (c, sd) for c in cols}).reset_index()
    bagg.to_csv(f'{OUT}/similarity_bins_task_matched.csv', index=False)
    fig, ax = plt.subplots(figsize=(5.6, 4.1))
    for design in ['random', 'scaffold', 'cluster']:
        r = bagg[bagg.design == design].iloc[0]
        ax.errorbar(range(3), [r[f'auc_{n}_mean'] for n in BIN_NAMES], yerr=[r[f'auc_{n}_sd'] for n in BIN_NAMES], color=OI[design], marker='o', capsize=3, lw=1.4,
                    label=f"{DLAB[design]} ({r['tasks_matched_mean']:.1f} endpoints)")
    ax.set_xticks(range(3), ['< 0.4', '0.4–0.6', '≥ 0.6']); ax.set_xlabel('Nearest-neighbour similarity to the training set\n(count-based Morgan Tanimoto)')
    ax.set_ylabel('Test ROC-AUC (mean ± SD of 7 runs;\nsame endpoints in all three classes)'); ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.tight_layout(); fig.savefig(f'{ROOT}/figures/fig_auc_vs_similarity.png', dpi=300); fig.savefig(f'{ROOT}/figures/fig_auc_vs_similarity.pdf'); plt.close(fig)
    a = pd.DataFrame(ad_rows); a.to_csv(f'{OUT}/ad_performance_task_matched_per_run.csv', index=False)
    aagg = a.groupby(['design', 'ad']).agg(runs=('seed', 'size'), tasks_mean=('n_tasks', 'mean'), n_out_mean=('n_out', 'mean'), auc_inside=('auc_inside', 'mean'), auc_outside=('auc_outside', 'mean'),
                                           diff_mean=('diff', 'mean'), diff_sd=('diff', sd), runs_inside_better=('diff', lambda x: int((x > 0).sum()))).reset_index()
    aagg.to_csv(f'{OUT}/ad_performance_task_matched.csv', index=False)
    # guvenilirlik tablosu
    rel_rows, overall = [], []
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for design in DESIGNS:
        p = np.concatenate([x[0] for x in pooled[design]]); y = np.concatenate([x[1] for x in pooled[design]])
        idx = np.digitize(p, EDGES[1:-1]); xs, ys, ns = [], [], []
        for k in range(len(EDGES) - 1):
            s = idx == k
            if s.sum():
                rel_rows.append(dict(design=design, bin=f'{EDGES[k]:.2f}-{min(EDGES[k + 1], 1.0):.2f}', n=int(s.sum()), mean_pred=float(p[s].mean()), observed_active_rate=float(y[s].mean())))
                xs.append(p[s].mean()); ys.append(y[s].mean()); ns.append(s.sum())
        ece = float(sum(n / len(p) * abs(yy - xx) for xx, yy, n in zip(xs, ys, ns)))
        c = pd.DataFrame([r for r in cal_rows if r['design'] == design]); skill = 1 - c['brier'].mean() / c['brier_ref'].mean()
        overall.append(dict(design=design, n_pairs_pooled=int(len(p)), mean_pred=float(p.mean()), prevalence=float(y.mean()), brier=float(c['brier'].mean()), brier_ref_task_prevalence=float(c['brier_ref'].mean()),
                            brier_skill_vs_task_prevalence=float(skill), ece=ece))
        for ax in axs:
            ax.plot(xs, ys, marker='o', color=OI[design], lw=1.4, label=DLAB[design])
    for ax, lim in zip(axs, (1.0, 0.3)):
        ax.plot([0, lim], [0, lim], color='0.6', ls=':', lw=0.9); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel('Mean predicted activity score in bin'); ax.set_ylabel('Observed fraction of active labels')
    axs[0].set_title('All bins', fontsize=9); axs[1].set_title('Zoom: scores below 0.3', fontsize=9); axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f'{ROOT}/figures/fig_reliability.png', dpi=300); fig.savefig(f'{ROOT}/figures/fig_reliability.pdf'); plt.close(fig)
    pd.DataFrame(rel_rows).to_csv(f'{OUT}/calibration_reliability_bins.csv', index=False); pd.DataFrame(overall).to_csv(f'{OUT}/calibration_overall.csv', index=False)
    # (d) skor duzeyi: sinif agirlikli eski yapilandirma ile secilen yapilandirma, ayni yedi iskelet-dengeli bolmede
    lvl = []
    for tag, label in (('legacycfg_scaffold', 'submitted configuration (class weights on)'), ('scaffold', 'selected configuration (class weights off)')):
        pp, yy, ss = [], [], []
        for seed in SEEDS:
            sp = load_split('scaffold', seed); te = np.array(sp['test']); d = f'{RUNS}/{tag}_s{seed}'
            P = np.load(f'{d}/prob_all.npy'); m = ~np.isnan(Y[te]); pp.append(P[te][m]); yy.append(Y[te][m]); ss.append(np.load(f'{d}/study.npz')['prob'])
        p = np.concatenate(pp); y = np.concatenate(yy); S = np.stack(ss)          # S: koşu x 8 bilesik x 12 uc nokta
        lvl.append(dict(configuration=label, run_tag=tag, mean_score_on_test_labels=float(p.mean()), observed_active_rate_test=float(y.mean()),
                        study_mean_score_96_pairs=float(S.mean(axis=0).mean()), study_max_score_five_nonflavonoids=float(S.mean(axis=0)[:5].max())))
    pd.DataFrame(lvl).to_csv(f'{OUT}/score_level_legacy_vs_selected.csv', index=False)
    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
    print('--- (a) gorev-eslestirmeli benzerlik siniflari ---'); print(bagg.round(4).to_string())
    print('--- (b) gorev-eslestirmeli AD ---'); print(aagg.round(4).to_string())
    print('--- (c) guvenilirlik ---'); print(pd.DataFrame(rel_rows).round(4).to_string()); print(pd.DataFrame(overall).round(4).to_string())
    print('--- (d) skor duzeyi: eski (sinif agirlikli) ve secilen yapilandirma, ayni 7 iskelet bolmesi ---'); print(pd.DataFrame(lvl).round(4).to_string())


if __name__ == '__main__':
    main()
