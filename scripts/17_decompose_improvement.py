# -*- coding: utf-8 -*-
"""Adim 17 (Ek B6): gonderilen 0.835 -> yeni 0.854 (rastgele tasarim) farkinin ayristirilmasi.
 Basamak 0: gonderilen surum (eski hat: DeepChem, standardizasyonsuz, birlestirmesiz, 30 sabit epoch, sinif agirligi acik); ensemble_aggregate.json (salt okunur).
 Basamak 1: gonderilen YAPILANDIRMA, yeni hat (standardizasyon + birlestirme + erken durdurma), ayni 7 rastgele bolme  [runs/legacycfg_random_s*]
 Basamak 2: SECILEN yapilandirma, yeni hat, ayni 7 rastgele bolme                                                       [runs/random_s*]
 Fark 0->1 = hat etkisi (veri hazirligi + erken durdurma + bolme tohumlari/test kumeleri; ayrilamaz), eslestirilmemis;  1->2 = yapilandirma etkisi, ayni bolmelerde eslestirilmis."""
import os, sys, json
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from math import comb
from scipy import stats
from common import RUNS, OUT, ROOT

OLD = os.environ.get('TOX21_PREVIOUS_AGGREGATE', 'previous_version/ensemble_aggregate.json')   # per-seed AUCs of the earlier pipeline (not part of this repository)
SEEDS = list(range(2026, 2033))


def sd(x):
    return float(np.std(np.asarray(x, float), ddof=1))


def sign_p(d):
    k = int((np.asarray(d) > 0).sum()); n = len(d)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n))


def main():
    sub = np.array(json.load(open(OLD))['mean_auc_per_seed'], float)
    need = [f'{RUNS}/legacycfg_random_s{s}/metrics.json' for s in SEEDS]
    miss = [p for p in need if not os.path.exists(p)]
    if miss:
        print('EKSIK koşular:', miss); return
    rd = lambda pre: [json.load(open(f'{RUNS}/{pre}random_s{s}/metrics.json')) for s in SEEDS]
    leg, sel = rd('legacycfg_'), rd('')
    leg_t, sel_t = np.array([r['test_mean_auc'] for r in leg]), np.array([r['test_mean_auc'] for r in sel])
    leg_v, sel_v = np.array([r['valid_mean_auc'] for r in leg]), np.array([r['valid_mean_auc'] for r in sel])
    leg_e, sel_e = np.array([r['best_epoch'] for r in leg]), np.array([r['best_epoch'] for r in sel])
    d12 = sel_t - leg_t; t12, p12 = stats.ttest_1samp(d12, 0.0)
    w = stats.ttest_ind(leg_t, sub, equal_var=False)
    rows = [dict(step=0, description='submitted (old pipeline; submitted configuration; 30 fixed epochs; no validation use)', mean_auc=sub.mean(), sd_n1=sd(sub), sd_population=float(np.std(sub)),
                 min_auc=sub.min(), max_auc=sub.max(), valid_auc=np.nan, best_epoch_median=np.nan),
            dict(step=1, description='submitted configuration, revised pipeline (standardisation, merging, early stopping), random split', mean_auc=leg_t.mean(), sd_n1=sd(leg_t), sd_population=float(np.std(leg_t)),
                 min_auc=leg_t.min(), max_auc=leg_t.max(), valid_auc=leg_v.mean(), best_epoch_median=float(np.median(leg_e))),
            dict(step=2, description='selected configuration, revised pipeline, random split', mean_auc=sel_t.mean(), sd_n1=sd(sel_t), sd_population=float(np.std(sel_t)),
                 min_auc=sel_t.min(), max_auc=sel_t.max(), valid_auc=sel_v.mean(), best_epoch_median=float(np.median(sel_e)))]
    df = pd.DataFrame(rows); df.to_csv(f'{OUT}/decomposition_0835_to_0854.csv', index=False)
    total = sel_t.mean() - sub.mean(); s1 = leg_t.mean() - sub.mean(); s2 = d12.mean()
    res = dict(total_change=total, step1_pipeline=s1, step1_welch_t=float(w.statistic), step1_welch_p=float(w.pvalue), step2_configuration=s2, step2_sd=sd(d12), step2_better_runs=int((d12 > 0).sum()),
               step2_sign_p=sign_p(d12), step2_paired_t=float(t12), step2_paired_p=float(p12), share_pipeline=s1 / total, share_configuration=s2 / total,
               valid_step2=float((sel_v - leg_v).mean()), per_seed=dict(submitted=sub.tolist(), legacy_new=leg_t.tolist(), selected_new=sel_t.tolist(), diff_selected_minus_legacy=d12.tolist()))
    json.dump(res, open(f'{OUT}/decomposition_0835_to_0854.json', 'w'), indent=1)
    pd.set_option('display.width', 250); print(df.round(4).to_string(index=False))
    print(f"\ntotal {total:+.4f} = pipeline {s1:+.4f} ({100 * s1 / total:.0f} %; Welch t={w.statistic:.2f}, p={w.pvalue:.3f}, unpaired, different test sets) "
          f"+ configuration {s2:+.4f} ({100 * s2 / total:.0f} %; paired SD {sd(d12):.4f}, selected better in {int((d12 > 0).sum())}/7, sign p={sign_p(d12):.3f}, paired t p={p12:.3f})")
    print('per-seed selected - legacy:', np.round(d12, 4).tolist())


if __name__ == '__main__':
    main()
