# -*- coding: utf-8 -*-
"""Adim 18: makale/SI tablolarini (Ek B1-B6) CSV ciktilarindan uretir — elle yazilmaz; sayilar kaynak dosyalarla ayni.
Cikti: outputs/manuscript_tables_addendum.md  (Table V, W, S-f, S-g, S-h, S-i, S-j). Eksik girdi varsa ilgili tablo atlanir ve belirtilir."""
import os, sys
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common import OUT, TASKS, STUDY_ORDER

FIVE = ['NR-AhR', 'NR-ER', 'SR-ARE', 'SR-MMP', 'SR-p53']
DN = {'scaffold': 'Scaffold-balanced', 'random': 'Random', 'cluster': 'Similarity-cluster'}
DESIGNS = ['scaffold', 'random', 'cluster']
out = []


def ex(name):
    return os.path.exists(f'{OUT}/{name}')


def pm(m, s, k=3):
    return f'{m:.{k}f} ± {s:.{k}f}'


def pfmt(p):
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


# ---------------- Table V: conformal coverage
if ex('conformal_test_coverage.csv'):
    c = pd.read_csv(f'{OUT}/conformal_test_coverage.csv')
    out.append('**Table V. Class-conditional conformal prediction on the test sets (Mondrian inductive; calibration = validation compounds of the run; mean ± SD over seven runs).** [outputs/conformal_test_coverage.csv]\n')
    out.append('Nominal coverage is 1 − ε. Entries are labelled compound–endpoint pairs, pooled over the 12 endpoints within a run. "Single" = prediction set with one class; "accuracy" = share of single-class sets that contain the true class.\n')
    out.append('| Partitioning | ε | Region | Entries per run | Coverage | Coverage, actives | Coverage, inactives | Single / both / empty (%) | Accuracy of single-class sets |')
    out.append('|---|---|---|---|---|---|---|---|---|')
    for d in DESIGNS:
        for e in (0.2, 0.1):
            for reg in ('all', 'inside', 'outside'):
                r = c[(c.design == d) & (c.eps == e) & (c.region == reg)].iloc[0]
                out.append(f'| {DN[d]} | {e:.2f} | {reg if reg != "all" else "all"} | {r.n_entries_mean:,.0f} | {pm(r.coverage_mean, r.coverage_sd)} | {pm(r.coverage_active_mean, r.coverage_active_sd)} | '
                           f'{pm(r.coverage_inactive_mean, r.coverage_inactive_sd)} | {100 * r.frac_single_mean:.0f} / {100 * r.frac_both_mean:.0f} / {100 * r.frac_empty_mean:.0f} | {r.accuracy_single_mean:.3f} |')
    out.append('')

# ---------------- Table W: model comparison
if ex('model_comparison_summary.csv'):
    s = pd.read_csv(f'{OUT}/model_comparison_summary.csv')
    n_runs = s.groupby('design').n_runs.min().to_dict()
    out.append('**Table W. AttentiveFP compared with fingerprint baselines on the same splits (test sets; mean ± SD over the seeds; paired differences AttentiveFP − baseline).** [outputs/model_comparison_summary.csv]\n')
    out.append('Baselines use count-based Morgan fingerprints (radius 2, 2,048 positions). Random forest: 300 trees, untuned; logistic regression and feed-forward network: at most four configurations chosen on the validation set of each run; AttentiveFP: 31 configurations. '
               'p-values are indicative only (the seeds share one compound pool): exact two-sided sign test; for the random design also the Nadeau–Bengio corrected resampled t-test.\n')
    out.append('| Partitioning | Model | Runs | ROC-AUC | PR-AUC | ΔROC-AUC (AttentiveFP − model) | AttentiveFP better in | Sign test p | Corrected t-test p |')
    out.append('|---|---|---|---|---|---|---|---|---|')
    for d in DESIGNS:
        for m in ['AttentiveFP', 'RF', 'LR', 'MLP']:
            q = s[(s.design == d) & (s.model == m)]
            if q.empty:
                continue
            r = q.iloc[0]
            if m == 'AttentiveFP':
                out.append(f'| {DN[d]} | AttentiveFP | {int(r.n_runs)} | {pm(r.test_auc_mean, r.test_auc_sd)} | {pm(r.test_prauc_mean, r.test_prauc_sd)} | – | – | – | – |')
            else:
                nb = pfmt(r.nb_p) if d == 'random' and not np.isnan(r.nb_p) else 'n/a'
                out.append(f'| {DN[d]} | {m} | {int(r.n_runs)} | {pm(r.test_auc_mean, r.test_auc_sd)} | {pm(r.test_prauc_mean, r.test_prauc_sd)} | {r.diff_auc_mean:+.3f} ± {r.diff_auc_sd:.3f} | '
                           f'{int(r.afp_better_runs)} of {int(r.n_runs)} | {pfmt(r.sign_test_p)} | {nb} |')
    out.append('')
    if ex('model_comparison_by_similarity.csv'):
        sm = pd.read_csv(f'{OUT}/model_comparison_by_similarity.csv'); ad = pd.read_csv(f'{OUT}/model_comparison_by_ad.csv')
        out.append('**Table S-g. Test ROC-AUC of the four models by nearest-neighbour similarity to the training set and by applicability domain of the AttentiveFP run (task-matched across strata and models; mean ± SD over seven runs).** '
                   '[outputs/model_comparison_by_similarity.csv, outputs/model_comparison_by_ad.csv]\n')
        out.append('| Partitioning | Model | Endpoints matched (similarity) | < 0.4 | 0.4–0.6 | ≥ 0.6 | Endpoints matched (AD) | Inside AD | Outside AD |')
        out.append('|---|---|---|---|---|---|---|---|---|')
        for d in DESIGNS:
            for m in ['AttentiveFP', 'RF', 'LR', 'MLP']:
                a = sm[(sm.design == d) & (sm.model == m)].set_index('group'); b = ad[(ad.design == d) & (ad.model == m)].set_index('group')
                if a.empty:
                    continue
                ks = list(a.index)
                out.append(f'| {DN[d]} | {m} | {a.n_tasks_matched.iloc[0]:.1f} | ' + ' | '.join(pm(a.loc[k].auc_mean, a.loc[k].auc_sd) for k in ks) +
                           f' | {b.n_tasks_matched.iloc[0]:.1f} | ' + ' | '.join(pm(b.loc[k].auc_mean, b.loc[k].auc_sd) for k in ['inside', 'outside']) + ' |')
        out.append('')

# ---------------- Table S-f: study compounds, conformal
if ex('conformal_study_compounds.csv'):
    s = pd.read_csv(f'{OUT}/conformal_study_compounds.csv'); adc = pd.read_csv(f'{OUT}/ad_study_compounds.csv')
    for d in DESIGNS:
        out.append(f'**Table S-f ({DN[d]}). Predicted scores and class-conditional conformal p-values for the phytochemicals (mean ± SD of scores over seven runs; median p-values; set at ε = 0.20 and number of runs with that set).** [outputs/conformal_study_compounds.csv]\n')
        out.append('Reading: p(A) / p(I) = conformal p-values for the classes active / inactive; a class is excluded at ε = 0.20 if its p-value is ≤ 0.20. "inactive" means activity is excluded, "active" that inactivity is excluded (class-conditional error control; it is not a statement that the compound is likely to be active), '
                   '"both" that neither class can be excluded, "empty" that both are excluded (atypical score). Citronellol and geraniol were training compounds in some runs. Consensus AD = runs (of 7) inside.\n')
        out.append('| Compound | Consensus AD | ' + ' | '.join(FIVE) + ' |'); out.append('|---|---|' + '---|' * len(FIVE))
        for comp_name in STUDY_ORDER:
            a = adc[(adc.design == d) & (adc.compound == comp_name)]
            cons = int(a.consensus_in_runs.iloc[0]) if len(a) else -1
            cells = []
            for t in FIVE:
                r = s[(s.design == d) & (s.compound == comp_name) & (s.task == t)].iloc[0]
                cells.append(f'{r.score_mean:.2f} ± {r.score_sd:.2f}<br>p(A) {r.p_active_median:.2f}, p(I) {r.p_inactive_median:.2f}<br>{r.modal_set_eps20} ({int(r.runs_modal)}/7)')
            out.append(f'| {comp_name.replace("_", " ")} | {cons} / 7 | ' + ' | '.join(cells) + ' |')
        out.append('')

# ---------------- Table S-h: decomposition, bootstrap, HPO-clean
if ex('decomposition_0835_to_0854.csv'):
    import json
    dd = pd.read_csv(f'{OUT}/decomposition_0835_to_0854.csv'); js = json.load(open(f'{OUT}/decomposition_0835_to_0854.json'))
    out.append('**Table S-h. Decomposition of the change from the previously reported 0.835 to 0.854 (random split, seven runs; mean ± SD with denominator n − 1).** [outputs/decomposition_0835_to_0854.csv]\n')
    out.append('| Step | Test ROC-AUC | Validation ROC-AUC | Median best epoch |'); out.append('|---|---|---|---|')
    for _, r in dd.iterrows():
        out.append(f'| {r.description} | {pm(r.mean_auc, r.sd_n1)} | {"–" if np.isnan(r.valid_auc) else f"{r.valid_auc:.3f}"} | {"–" if np.isnan(r.best_epoch_median) else f"{r.best_epoch_median:.0f}"} |')
    out.append(f'\nChange +{js["total_change"]:.3f} = revised pipeline +{js["step1_pipeline"]:.3f} (unpaired, different test sets; Welch p = {js["step1_welch_p"]:.3f}) + selected configuration +{js["step2_configuration"]:.3f} '
               f'(paired SD {js["step2_sd"]:.3f}; better in {js["step2_better_runs"]} of 7 splits; sign test p = {js["step2_sign_p"]:.3f}).\n')
if ex('bootstrap_ci_summary.csv') and ex('hpo_clean_summary.csv'):
    b = pd.read_csv(f'{OUT}/bootstrap_ci_summary.csv').set_index('design'); h = pd.read_csv(f'{OUT}/hpo_clean_summary.csv').set_index('design')
    out.append('**Table S-i. Sampling error of one test set and control for the configuration search.** [outputs/bootstrap_ci_summary.csv, outputs/hpo_clean_summary.csv]\n')
    out.append('| Partitioning | Mean test ROC-AUC | SD over seven runs | Median half-width of the 95 % bootstrap interval of one test set | Test compounds removed (in an HPO validation set) | ROC-AUC without them | Change (mean ± SD; runs with increase) |')
    out.append('|---|---|---|---|---|---|---|')
    for d in DESIGNS:
        out.append(f'| {DN[d]} | {b.loc[d].auc_mean:.3f} | {b.loc[d].auc_sd_over_seeds:.3f} | {b.loc[d].ci_half_width_median:.3f} | {h.loc[d].n_removed_mean:.0f} ({100 * h.loc[d].frac_removed_mean:.0f} %) | {h.loc[d].auc_clean_mean:.3f} | '
                   f'{h.loc[d]["diff_mean"]:+.3f} ± {h.loc[d].diff_sd:.3f} ({int(h.loc[d].n_pos)} of 7) |')
    out.append('')

# ---------------- Table S-j: split difficulty + Tox21 flavonoid context
if ex('split_difficulty_subsets.csv'):
    sd_ = pd.read_csv(f'{OUT}/split_difficulty_subsets.csv').set_index('design')
    out.append('**Table S-j. How demanding the partitions are (seven runs; task-matched ROC-AUC on the subsets).** [outputs/split_difficulty_subsets.csv]\n')
    out.append('| Partitioning | Acyclic share of test set | Median nearest-neighbour similarity, ring / acyclic compounds | AUC all compounds | AUC ring compounds | AUC ring compounds with nearest neighbour < 0.5 (compounds per run) | AUC acyclic compounds (same endpoints; all compounds) |')
    out.append('|---|---|---|---|---|---|---|')
    for d in DESIGNS:
        r = sd_.loc[d]
        out.append(f'| {DN[d]} | {100 * r.frac_acyclic_mean:.1f} % | {r.nn_median_cyclic_mean:.2f} / {r.nn_median_acyclic_mean:.2f} | {r.auc_all_A_mean:.3f} | {r.auc_cyclic_A_mean:.3f} | {r.auc_cyclic_nn_lt_0_5_A_mean:.3f} ({r.n_cyclic_nn_lt_0_5_mean:.0f}) | '
                   f'{r.auc_acyclic_B_mean:.3f} ({r.auc_all_B_mean:.3f}) |')
    out.append('')
if ex('tox21_flavonoid_context.csv'):
    fl = pd.read_csv(f'{OUT}/tox21_flavonoid_context.csv')
    out.append('**Table S-k. Experimental Tox21 labels of the flavone and flavonol structures in the training data (after standardization; active / labelled).** [outputs/tox21_flavonoid_context.csv; structures identified by substructure search]\n')
    out.append('| Group | n | ' + ' | '.join(FIVE) + ' |'); out.append('|---|---|' + '---|' * len(FIVE))
    for grp, g in (('Aglycones', fl[~fl.glycoside]), ('Glycosides (all rutinosides)', fl[fl.glycoside]), ('All', fl)):
        out.append(f'| {grp} | {len(g)} | ' + ' | '.join(f'{int(g[t].dropna().sum())} / {int(g[t].notna().sum())}' for t in FIVE) + ' |')
    out.append('')

open(f'{OUT}/manuscript_tables_addendum.md', 'w', encoding='utf-8').write('\n'.join(out))
print(f'{len(out)} satir yazildi -> outputs/manuscript_tables_addendum.md')
print('\n'.join(out)[:6000])
