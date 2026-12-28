# -*- coding: utf-8 -*-
"""Adim 4: secilen hiperparametrelerle nihai egitim. Her (tasarim, tohum) icin: yeni bolme + yeni baslangic agirliklari,
dogrulama ROC-AUC ile erken durdurma, en iyi epoch'un geri yuklenmesi. Test kumesine egitim sirasinda BAKILMAZ.
Kullanim: python 04_train_final.py --designs scaffold random cluster --seeds 2026 2027 ... [--worker K --nworkers W]"""
import os, sys, json, argparse
os.environ["DGLBACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(__file__))
from common import *


def run_one(design, seed, cfg, store, sstore, Y, comp, tag=''):
    d = f'{RUNS}/{tag}{design}_s{seed}'
    if os.path.exists(f'{d}/metrics.json'):
        print('atla', design, seed, flush=True); return
    os.makedirs(d, exist_ok=True)
    sp = load_split(design, seed)
    tr, va, te = sp['train'], sp['valid'], sp['test']
    model, info = train_model(cfg, store, Y, tr, va, seed=seed, max_epochs=cfg.get('max_epochs_final', 100), patience=cfg.get('patience_final', 15))
    N = len(Y)
    P, E = predict(model, store, np.arange(N), embeddings=True)
    Pfull = P
    auc_v, pr_v, npos_v, nlab_v = metrics(Y, Pfull, va)
    auc_t, pr_t, npos_t, nlab_t = metrics(Y, Pfull, te)
    sP, sE = predict(model, sstore, np.arange(sstore.n_graphs), embeddings=True)
    torch.save(model.state_dict(), f'{d}/model.pt')
    np.save(f'{d}/prob_all.npy', Pfull.astype(np.float32)); np.save(f'{d}/emb_all.npy', E.astype(np.float32))
    np.savez(f'{d}/study.npz', prob=sP, emb=sE)
    pd_hist = __import__('pandas').DataFrame(info['history']); pd_hist.to_csv(f'{d}/history.csv', index=False)
    res = dict(design=design, seed=seed, tag=tag, cfg={k: cfg[k] for k in ('num_layers', 'num_timesteps', 'graph_feat_size', 'dropout', 'lr', 'weight_decay', 'batch_size', 'balanced')},
               n_train=len(tr), n_valid=len(va), n_test=len(te), best_epoch=info['best_epoch'], epochs_run=info['epochs_run'], seconds=info['seconds'],
               valid_auc=auc_v.tolist(), valid_prauc=pr_v.tolist(), test_auc=auc_t.tolist(), test_prauc=pr_t.tolist(),
               test_npos=npos_t.tolist(), test_nlab=nlab_t.tolist(),
               valid_mean_auc=float(np.nanmean(auc_v)), test_mean_auc=float(np.nanmean(auc_t)), test_mean_prauc=float(np.nanmean(pr_t)))
    json.dump(res, open(f'{d}/metrics.json', 'w'))
    print(f"{tag}{design} s{seed}: valid {res['valid_mean_auc']:.4f}  TEST {res['test_mean_auc']:.4f}  PR {res['test_mean_prauc']:.4f}  "
          f"(ep {info['best_epoch']}/{info['epochs_run']}, {info['seconds']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--designs', nargs='+', default=['scaffold', 'random', 'cluster'])
    ap.add_argument('--seeds', nargs='+', type=int, default=list(range(2026, 2033)))
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--cfg', default=f'{HPO}/selected_config.json')
    ap.add_argument('--tag', default='', help='klasor oneki (ornegin legacycfg_, rerun_); ana sonuc tablolarina girmez')
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))['selected']
    comp, Y, graphs, study, sgraphs = load_data()
    store, sstore = GraphStore(graphs), GraphStore(sgraphs)
    jobs = [(d, s) for d in a.designs for s in a.seeds]
    for k, (d, s) in enumerate(jobs):
        if k % a.nworkers == a.worker:
            run_one(d, s, cfg, store, sstore, Y, comp, a.tag)


if __name__ == '__main__':
    main()
