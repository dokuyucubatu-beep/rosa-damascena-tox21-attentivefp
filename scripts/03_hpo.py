# -*- coding: utf-8 -*-
"""Adim 3: dogrulama-tabanli hiperparametre secimi (rastgele arama).
- Aday sayisi: 1 (onceki sabit ayar) + 30 rastgele; her aday iki iskelet-dengeli HPO bolmesinde (tohum 1000, 1001) egitilir.
- Olcut: dogrulama kumesinde 12 gorevin ortalama ROC-AUC'si (en iyi epoch). TEST KUMESINE BAKILMAZ.
- HPO bolmeleri nihai tohumlardan (2026-2032) ayridir.
Kullanim: python 03_hpo.py --worker K --nworkers W   |   python 03_hpo.py --summarize"""
import os, sys, json, argparse
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
from common import *

SPACE = dict(num_layers=[2, 3, 4], num_timesteps=[1, 2, 3], graph_feat_size=[100, 200, 300],
             dropout=[0.0, 0.1, 0.2, 0.3, 0.5], lr=[3e-4, 1e-3, 3e-3], weight_decay=[0.0, 1e-5, 1e-4],
             batch_size=[64, 128, 256], balanced=[True, False])
LEGACY = dict(num_layers=3, num_timesteps=2, graph_feat_size=200, dropout=0.2, lr=1e-3, weight_decay=0.0, batch_size=128, balanced=True)
N_RANDOM = 30
HPO_SPLITS = [1000, 1001]
MAX_EP, PATIENCE = 60, 8


def candidates():
    rs = np.random.RandomState(20261223)
    seen = {json.dumps(LEGACY, sort_keys=True)}
    out = [dict(LEGACY)]
    while len(out) < N_RANDOM + 1:
        c = {k: v[rs.randint(len(v))] for k, v in SPACE.items()}
        c = {k: (bool(x) if k == 'balanced' else (int(x) if isinstance(x, (np.integer,)) else (float(x) if isinstance(x, np.floating) else x))) for k, x in c.items()}
        key = json.dumps(c, sort_keys=True)
        if key in seen:
            continue
        seen.add(key); out.append(c)
    return out


def summarize():
    import pandas as pd, glob
    rows = []
    for f in glob.glob(f'{HPO}/results_*.jsonl'):
        rows += [json.loads(l) for l in open(f)]
    df = pd.DataFrame(rows)
    cands = candidates()
    agg = df.groupby('cfg_id').agg(val_auc=('best_val_auc', 'mean'), val_auc_min=('best_val_auc', 'min'), n=('best_val_auc', 'size'),
                                   best_epoch=('best_epoch', 'mean'), sec=('seconds', 'sum')).reset_index()
    agg = agg[agg.n == len(HPO_SPLITS)].sort_values('val_auc', ascending=False).reset_index(drop=True)
    for k in SPACE:
        agg[k] = [cands[i][k] for i in agg.cfg_id]
    agg.to_csv(f'{HPO}/hpo_summary.csv', index=False)
    best = cands[int(agg.cfg_id.iloc[0])]
    best['max_epochs_final'] = 100; best['patience_final'] = 15
    json.dump(dict(selected_cfg_id=int(agg.cfg_id.iloc[0]), selected=best, legacy_val_auc=float(agg[agg.cfg_id == 0].val_auc.iloc[0]),
                   selected_val_auc=float(agg.val_auc.iloc[0]), n_candidates_done=int(len(agg)), space=SPACE,
                   hpo_splits=HPO_SPLITS, max_epochs=MAX_EP, patience=PATIENCE), open(f'{HPO}/selected_config.json', 'w'), indent=1)
    print(agg.head(10).to_string()); print('legacy:', agg[agg.cfg_id == 0][['val_auc']].to_string())
    print('SELECTED:', best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    comp, Y, graphs, _, _ = load_data()
    store = GraphStore(graphs)
    cands = candidates()
    done = set()
    for f in os.listdir(HPO):
        if f.startswith('results_') and f.endswith('.jsonl'):
            for l in open(f'{HPO}/{f}'):
                r = json.loads(l); done.add((r['cfg_id'], r['split_seed']))
    jobs = [(i, s) for i in range(len(cands)) for s in HPO_SPLITS]
    mine = [j for k, j in enumerate(jobs) if k % a.nworkers == a.worker and j not in done]
    print(f'worker {a.worker}: {len(mine)} is', flush=True)
    for i, s in mine:
        sp = load_split('scaffold', s)
        t = time.time()
        _, info = train_model(cands[i], store, Y, sp['train'], sp['valid'], seed=s, max_epochs=MAX_EP, patience=PATIENCE)
        rec = dict(cfg_id=i, split_seed=s, best_val_auc=info['best_val_auc'], best_epoch=info['best_epoch'], epochs_run=info['epochs_run'],
                   seconds=info['seconds'], cfg=cands[i])
        with open(f'{HPO}/results_{a.worker}.jsonl', 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(f"cfg {i} split {s}: val AUC {info['best_val_auc']:.4f} (ep {info['best_epoch']}/{info['epochs_run']}, {info['seconds']}s)", flush=True)


if __name__ == '__main__':
    main()
