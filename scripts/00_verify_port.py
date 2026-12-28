# -*- coding: utf-8 -*-
"""PyTorch/GPU AttentiveFP'nin dgllife 0.3.2 AttentiveFPPredictor ile sayisal esdegerligini dogrular
(ayni agirliklar, ayni girdiler: cikti, gomme ve gradyanlar)."""
import os, sys, json
os.environ["DGLBACKEND"] = "pytorch"
import numpy as np, torch, dgl, pickle
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from dgllife.model import AttentiveFPPredictor

graphs = pickle.load(open(f'{DATA}/graphs.pkl', 'rb'))
rng = np.random.RandomState(0)
ids = rng.choice(len(graphs), 96, replace=False)

def to_dgl(g):
    n = g['node_features'].shape[0]; ei = g['edge_index']; e0 = ei.shape[1]
    src = np.concatenate([ei[0], np.arange(n)]); dst = np.concatenate([ei[1], np.arange(n)])
    d = dgl.graph((torch.from_numpy(src).long(), torch.from_numpy(dst).long()), num_nodes=n)
    d.ndata['x'] = torch.from_numpy(g['node_features']).float()
    ef = np.zeros((e0 + n, EDGE_F), dtype=np.float32); ef[:e0] = g['edge_features']
    d.edata['e'] = torch.from_numpy(ef)
    return d

res = {}
for cfg in [dict(num_layers=3, num_timesteps=2, graph_feat_size=200), dict(num_layers=2, num_timesteps=3, graph_feat_size=100), dict(num_layers=4, num_timesteps=1, graph_feat_size=64)]:
    torch.manual_seed(1)
    ref = AttentiveFPPredictor(NODE_F, EDGE_F, cfg['num_layers'], cfg['num_timesteps'], cfg['graph_feat_size'], 12, 0.0).double()
    mine = AttentiveFP(num_layers=cfg['num_layers'], num_timesteps=cfg['num_timesteps'], graph_feat_size=cfg['graph_feat_size'], n_tasks=12, dropout=0.0).double()
    missing = mine.load_state_dict(ref.state_dict(), strict=True)
    bg = dgl.batch([to_dgl(graphs[i]) for i in ids])
    ref.train(); mine.train()
    out_ref = ref(bg, bg.ndata['x'].double(), bg.edata['e'].double())
    gref = ref.readout(bg, ref.gnn(bg, bg.ndata['x'].double(), bg.edata['e'].double()))
    store = GraphStore([graphs[i] for i in ids], device=torch.device('cpu'))
    b = store.batch(torch.arange(len(ids)))
    b['x'] = b['x'].double(); b['ef'] = b['ef'].double()
    out_me, g_me = mine(b, return_embedding=True)
    d_out = (out_ref - out_me).abs().max().item(); d_emb = (gref - g_me).abs().max().item()
    # gradyan karsilastirmasi
    l1 = (out_ref ** 2).sum(); l1.backward()
    l2 = (out_me ** 2).sum(); l2.backward()
    # Not: softmax oncesi dogrusal katmanlarin bias gradyanlari analitik olarak ~0'dir (softmax kayma-degismezligi);
    # bu yuzden fark, TUM parametrelerdeki en buyuk gradyan olcegine gore normalize edilir.
    gscale = max(p.grad.abs().max().item() for p in ref.parameters())
    gd = 0.0
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), mine.named_parameters()):
        assert n1 == n2
        gd = max(gd, ((p1.grad - p2.grad).abs().max() / gscale).item())
    res[str(cfg)] = dict(max_abs_logit_diff=d_out, max_abs_embedding_diff=d_emb, max_rel_grad_diff=gd,
                         logit_scale=float(out_ref.abs().max()))
    print(cfg, res[str(cfg)], flush=True)
json.dump(res, open(f'{OUT}/port_verification.json', 'w'), indent=1)
