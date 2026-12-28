# -*- coding: utf-8 -*-
"""Adim 8: duyarlilik ve tekrarlanabilirlik kontrolleri.
 (a) Secilen hiperparametreler vs. gonderilen (eski) yapilandirma — ayni 7 iskelet-dengeli bolmede, ayni erken durdurma ile.
 (b) Ayni tohumla ikinci egitim (GPU scatter-add bitwise deterministik degil): test AUC farki."""
import os, sys, json, glob
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common import RUNS, OUT


def load(prefix, design='scaffold'):
    rows = {}
    for f in sorted(glob.glob(f'{RUNS}/{prefix}{design}_s*/metrics.json')):
        r = json.load(open(f)); rows[r['seed']] = r
    return rows


def sd(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')


def main():
    sel, leg = load(''), load('legacycfg_')
    seeds = sorted(set(sel) & set(leg))
    if seeds:
        df = pd.DataFrame([dict(seed=s, selected_test_auc=sel[s]['test_mean_auc'], legacy_test_auc=leg[s]['test_mean_auc'],
                                selected_valid_auc=sel[s]['valid_mean_auc'], legacy_valid_auc=leg[s]['valid_mean_auc'],
                                selected_test_prauc=sel[s]['test_mean_prauc'], legacy_test_prauc=leg[s]['test_mean_prauc'],
                                selected_epochs=sel[s]['best_epoch'], legacy_epochs=leg[s]['best_epoch']) for s in seeds])
        df['diff_test_auc'] = df.selected_test_auc - df.legacy_test_auc
        df['diff_valid_auc'] = df.selected_valid_auc - df.legacy_valid_auc
        df.to_csv(f'{OUT}/sensitivity_legacy_config.csv', index=False)
        print(df.round(4).to_string())
        print(f"\nselected test AUC {df.selected_test_auc.mean():.4f} ± {sd(df.selected_test_auc):.4f} | legacy {df.legacy_test_auc.mean():.4f} ± {sd(df.legacy_test_auc):.4f} | "
              f"paired diff {df.diff_test_auc.mean():+.4f} ± {sd(df.diff_test_auc):.4f} (n={len(df)}); valid diff {df.diff_valid_auc.mean():+.4f}")
        json.dump(dict(n=len(df), selected_mean=df.selected_test_auc.mean(), selected_sd=sd(df.selected_test_auc), legacy_mean=df.legacy_test_auc.mean(),
                       legacy_sd=sd(df.legacy_test_auc), paired_diff_mean=df.diff_test_auc.mean(), paired_diff_sd=sd(df.diff_test_auc),
                       valid_diff_mean=df.diff_valid_auc.mean()), open(f'{OUT}/sensitivity_legacy_config.json', 'w'), indent=1)
    rer, base = load('rerun_'), load('')
    rs = sorted(set(rer) & set(base))
    if rs:
        rr = pd.DataFrame([dict(seed=s, test_auc_first=base[s]['test_mean_auc'], test_auc_rerun=rer[s]['test_mean_auc'],
                                diff=rer[s]['test_mean_auc'] - base[s]['test_mean_auc'], best_epoch_first=base[s]['best_epoch'], best_epoch_rerun=rer[s]['best_epoch'],
                                max_task_diff=float(np.nanmax(np.abs(np.array(rer[s]['test_auc']) - np.array(base[s]['test_auc']))))) for s in rs])
        rr.to_csv(f'{OUT}/reproducibility_rerun.csv', index=False); print(rr.round(5).to_string())


if __name__ == '__main__':
    main()
