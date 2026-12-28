# -*- coding: utf-8 -*-
"""Ortak kod: yollar, veri, AttentiveFP (dgllife ile sayisal olarak dogrulanmis PyTorch/GPU surumu), egitim, metrikler."""
import os, sys, json, time, math, random, pickle
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # cuBLAS'in deterministik calismasi icin (torch.use_deterministic_algorithms ile birlikte)
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
DATA, SPLITS, RUNS, OUT, HPO = (f'{ROOT}/{d}' for d in ('data', 'splits', 'runs', 'outputs', 'hpo'))
TASKS = ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
         'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53']
STUDY_ORDER = ['Heneicosane', 'Nonadecane', 'Citronellol', 'Geraniol', 'Quinic_acid',
               'Isoquercitrin', 'Astragalin', 'Nicotoflorin']
NODE_F, EDGE_F = 30, 11
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


DETERMINISTIC = os.environ.get('TOX21_DETERMINISTIC', '1') == '1'


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if DETERMINISTIC:
        torch.use_deterministic_algorithms(True, warn_only=True)   # scatter/index_add_ CUDA: atomicAdd sirasi yerine deterministik yol


# ----------------------------------------------------------------------------------------
# Graf deposu: tum graflar GPU'da; mini-batch GPU uzerinde indeks aritmetigiyle kurulur
# ----------------------------------------------------------------------------------------
class GraphStore:
    """graphs: list of dict(node_features [n,30], edge_index [2,e], edge_features [e,11]).
    DeepChem GraphData.to_dgl_graph(self_loop=True) ile ayni girdi: yonlu kenarlar + her dugume
    sifir ozellikli oz-dongu (kenar listesinin sonuna eklenir)."""

    def __init__(self, graphs, device=DEV):
        xs, es, ed, ef, nc, ec = [], [], [], [], [], []
        for g in graphs:
            n = g['node_features'].shape[0]
            ei = g['edge_index']
            e0 = ei.shape[1]
            loops = np.arange(n)
            src = np.concatenate([ei[0], loops]); dst = np.concatenate([ei[1], loops])
            feat = np.zeros((e0 + n, EDGE_F), dtype=np.float32)
            if e0:
                feat[:e0] = g['edge_features']
            xs.append(g['node_features'].astype(np.float32)); es.append(src); ed.append(dst); ef.append(feat)
            nc.append(n); ec.append(e0 + n)
        self.device = device
        self.X = torch.from_numpy(np.concatenate(xs)).to(device)
        self.esrc = torch.from_numpy(np.concatenate(es)).long().to(device)   # grafa gore yerel
        self.edst = torch.from_numpy(np.concatenate(ed)).long().to(device)
        self.EF = torch.from_numpy(np.concatenate(ef)).to(device)
        nc = np.array(nc); ec = np.array(ec)
        self.ncnt = torch.from_numpy(nc).long().to(device); self.ecnt = torch.from_numpy(ec).long().to(device)
        self.nstart = torch.from_numpy(np.cumsum(nc) - nc).long().to(device)
        self.estart = torch.from_numpy(np.cumsum(ec) - ec).long().to(device)
        self.n_graphs = len(graphs)

    def batch(self, ids):
        ids = ids.to(self.device)
        nc, ec = self.ncnt[ids], self.ecnt[ids]
        B = len(ids)
        noff = torch.cumsum(nc, 0) - nc
        eoff = torch.cumsum(ec, 0) - ec
        gid_n = torch.repeat_interleave(torch.arange(B, device=self.device), nc)
        gid_e = torch.repeat_interleave(torch.arange(B, device=self.device), ec)
        nidx = torch.arange(int(nc.sum()), device=self.device) - noff[gid_n] + self.nstart[ids][gid_n]
        eidx = torch.arange(int(ec.sum()), device=self.device) - eoff[gid_e] + self.estart[ids][gid_e]
        src = self.esrc[eidx] + noff[gid_e]
        dst = self.edst[eidx] + noff[gid_e]
        return dict(x=self.X[nidx], ef=self.EF[eidx], src=src, dst=dst, batch=gid_n, B=B, N=int(nc.sum()))


# ----------------------------------------------------------------------------------------
# AttentiveFP: dgllife 0.3.2 AttentiveFPPredictor ile ayni parametre adlari ve islemler
# ----------------------------------------------------------------------------------------
def seg_softmax(logits, index, n):
    """index'e gore gruplu softmax (DGL edge_softmax / softmax_nodes karsiligi). logits: (M,1)."""
    mx = torch.full((n, logits.shape[1]), float('-inf'), device=logits.device, dtype=logits.dtype)
    mx = mx.scatter_reduce(0, index[:, None].expand(-1, logits.shape[1]), logits, reduce='amax', include_self=False)
    mx = mx.detach()  # softmax mx'ten bagimsiz; gradyan yolunu kes (sayisal kararlilik icin cikarma yeterli)
    ex = torch.exp(logits - mx[index])
    den = torch.zeros((n, logits.shape[1]), device=logits.device, dtype=logits.dtype).index_add_(0, index, ex)
    return ex / den[index]


def seg_sum(vals, index, n):
    return torch.zeros((n, vals.shape[1]), device=vals.device, dtype=vals.dtype).index_add_(0, index, vals)


class AttentiveGRU1(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, edge_hidden_size, dropout):
        super().__init__()
        self.edge_transform = nn.Sequential(nn.Dropout(dropout), nn.Linear(edge_feat_size, edge_hidden_size))
        self.gru = nn.GRUCell(edge_hidden_size, node_feat_size)

    def forward(self, b, edge_logits, edge_feats, node_feats):
        a = seg_softmax(edge_logits, b['dst'], b['N'])
        e = a * self.edge_transform(edge_feats)
        context = F.elu(seg_sum(e, b['dst'], b['N']))
        return F.relu(self.gru(context, node_feats))


class AttentiveGRU2(nn.Module):
    def __init__(self, node_feat_size, edge_hidden_size, dropout):
        super().__init__()
        self.project_node = nn.Sequential(nn.Dropout(dropout), nn.Linear(node_feat_size, edge_hidden_size))
        self.gru = nn.GRUCell(edge_hidden_size, node_feat_size)

    def forward(self, b, edge_logits, node_feats):
        a = seg_softmax(edge_logits, b['dst'], b['N'])
        hv = self.project_node(node_feats)
        m = hv[b['src']] * a
        context = F.elu(seg_sum(m, b['dst'], b['N']))
        return F.relu(self.gru(context, node_feats))


class GetContext(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, graph_feat_size, dropout):
        super().__init__()
        self.project_node = nn.Sequential(nn.Linear(node_feat_size, graph_feat_size), nn.LeakyReLU())
        self.project_edge1 = nn.Sequential(nn.Linear(node_feat_size + edge_feat_size, graph_feat_size), nn.LeakyReLU())
        self.project_edge2 = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * graph_feat_size, 1), nn.LeakyReLU())
        self.attentive_gru = AttentiveGRU1(graph_feat_size, graph_feat_size, graph_feat_size, dropout)

    def forward(self, b, node_feats, edge_feats):
        hv_new = self.project_node(node_feats)
        he1 = self.project_edge1(torch.cat([node_feats[b['src']], edge_feats], dim=1))
        logits = self.project_edge2(torch.cat([hv_new[b['dst']], he1], dim=1))
        return self.attentive_gru(b, logits, he1, hv_new)


class GNNLayer(nn.Module):
    def __init__(self, node_feat_size, graph_feat_size, dropout):
        super().__init__()
        self.project_edge = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * node_feat_size, 1), nn.LeakyReLU())
        self.attentive_gru = AttentiveGRU2(node_feat_size, graph_feat_size, dropout)

    def forward(self, b, node_feats):
        he = torch.cat([node_feats[b['dst']], node_feats[b['src']]], dim=1)
        return self.attentive_gru(b, self.project_edge(he), node_feats)


class AttentiveFPGNN(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, num_layers=2, graph_feat_size=200, dropout=0.):
        super().__init__()
        self.init_context = GetContext(node_feat_size, edge_feat_size, graph_feat_size, dropout)
        self.gnn_layers = nn.ModuleList([GNNLayer(graph_feat_size, graph_feat_size, dropout) for _ in range(num_layers - 1)])

    def forward(self, b, node_feats, edge_feats):
        h = self.init_context(b, node_feats, edge_feats)
        for layer in self.gnn_layers:
            h = layer(b, h)
        return h


class GlobalPool(nn.Module):
    def __init__(self, feat_size, dropout):
        super().__init__()
        self.compute_logits = nn.Sequential(nn.Linear(2 * feat_size, 1), nn.LeakyReLU())
        self.project_nodes = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_size, feat_size))
        self.gru = nn.GRUCell(feat_size, feat_size)

    def forward(self, b, node_feats, g_feats):
        z = self.compute_logits(torch.cat([F.relu(g_feats)[b['batch']], node_feats], dim=1))
        a = seg_softmax(z, b['batch'], b['B'])
        hv = self.project_nodes(node_feats)
        context = F.elu(seg_sum(hv * a, b['batch'], b['B']))
        return self.gru(context, g_feats)


class AttentiveFPReadout(nn.Module):
    def __init__(self, feat_size, num_timesteps=2, dropout=0.):
        super().__init__()
        self.readouts = nn.ModuleList([GlobalPool(feat_size, dropout) for _ in range(num_timesteps)])

    def forward(self, b, node_feats):
        g_feats = seg_sum(node_feats, b['batch'], b['B'])
        for r in self.readouts:
            g_feats = r(b, node_feats, g_feats)
        return g_feats


class AttentiveFP(nn.Module):
    def __init__(self, node_feat_size=NODE_F, edge_feat_size=EDGE_F, num_layers=3, num_timesteps=2,
                 graph_feat_size=200, n_tasks=12, dropout=0.2):
        super().__init__()
        self.gnn = AttentiveFPGNN(node_feat_size, edge_feat_size, num_layers, graph_feat_size, dropout)
        self.readout = AttentiveFPReadout(graph_feat_size, num_timesteps, dropout)
        self.predict = nn.Sequential(nn.Dropout(dropout), nn.Linear(graph_feat_size, n_tasks))

    def embed(self, b):
        h = self.gnn(b, b['x'], b['ef'])
        return self.readout(b, h)

    def forward(self, b, return_embedding=False):
        g = self.embed(b)
        out = self.predict(g)
        return (out, g) if return_embedding else out


# ----------------------------------------------------------------------------------------
# Egitim / degerlendirme
# ----------------------------------------------------------------------------------------
def class_weights(Y, train_idx, balanced=True):
    """Gorev basina sinif agirligi, YALNIZCA egitim kumesinden: w_c = N_etiketli / n_c
    (DeepChem BalancingTransformer ile ayni formul). Doner: (w_pos[T], w_neg[T])."""
    T = Y.shape[1]
    wp, wn = np.ones(T, dtype=np.float32), np.ones(T, dtype=np.float32)
    if balanced:
        for t in range(T):
            y = Y[train_idx, t]; y = y[~np.isnan(y)]
            n, npos = len(y), int((y == 1).sum()); nneg = n - npos
            wp[t] = n / npos if npos else 0.0
            wn[t] = n / nneg if nneg else 0.0
    return wp, wn


def metrics(Y, P, idx):
    """Gorev basina ROC-AUC ve PR-AUC (eksik etiketler maskelenir). Y ve P tam boyutlu (N x T); idx = degerlendirilecek satirlar. Doner: (auc[T], pr[T], npos[T], nlab[T])."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    T = Y.shape[1]
    auc, pr, npos, nlab = np.full(T, np.nan), np.full(T, np.nan), np.zeros(T, int), np.zeros(T, int)
    for t in range(T):
        y = Y[idx, t]; p = P[idx, t]; m = ~np.isnan(y)
        nlab[t] = m.sum(); npos[t] = int((y[m] == 1).sum())
        if m.sum() and 0 < npos[t] < nlab[t]:
            auc[t] = roc_auc_score(y[m], p[m]); pr[t] = average_precision_score(y[m], p[m])
    return auc, pr, npos, nlab


@torch.no_grad()
def predict(model, store, idx, bs=512, embeddings=False):
    model.eval()
    probs, embs = [], []
    idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
    for i in range(0, len(idx), bs):
        b = store.batch(idx[i:i + bs])
        out, g = model(b, return_embedding=True)
        probs.append(torch.sigmoid(out).cpu()); embs.append(g.cpu())
    P = torch.cat(probs).numpy()
    return (P, torch.cat(embs).numpy()) if embeddings else P


def train_model(cfg, store, Y, train_idx, valid_idx, seed, max_epochs=60, patience=10, log=None, verbose=False):
    """Dogrulama ROC-AUC (gorev ortalamasi) ile erken durdurma + en iyi epoch agirliklarini geri yukleme.
    cfg: num_layers, num_timesteps, graph_feat_size, dropout, lr, weight_decay, batch_size, balanced."""
    seed_everything(seed)
    model = AttentiveFP(num_layers=cfg['num_layers'], num_timesteps=cfg['num_timesteps'],
                        graph_feat_size=cfg['graph_feat_size'], n_tasks=len(TASKS), dropout=cfg['dropout']).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    wp, wn = class_weights(Y, train_idx, cfg['balanced'])
    wp_t, wn_t = torch.tensor(wp, device=DEV), torch.tensor(wn, device=DEV)
    Yt = torch.tensor(np.nan_to_num(Y, nan=0.0), dtype=torch.float32, device=DEV)
    Mt = torch.tensor(~np.isnan(Y), dtype=torch.float32, device=DEV)
    gen = torch.Generator().manual_seed(seed)
    train_idx = np.asarray(train_idx); bs = cfg['batch_size']
    best, best_state, best_ep, bad, hist = -1.0, None, -1, 0, []
    t0 = time.time()
    for ep in range(max_epochs):
        model.train()
        perm = torch.from_numpy(train_idx)[torch.randperm(len(train_idx), generator=gen)]
        tot, cnt = 0.0, 0.0
        for i in range(0, len(perm), bs):
            ids = perm[i:i + bs]
            if len(ids) < 2:
                continue
            b = store.batch(ids)
            ids_d = ids.to(DEV)
            y, m = Yt[ids_d], Mt[ids_d]
            w = (y * wp_t + (1 - y) * wn_t) * m
            loss = (F.binary_cross_entropy_with_logits(model(b), y, reduction='none') * w).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(ids); cnt += len(ids)
        P = predict(model, store, valid_idx)
        auc, pr, _, _ = metrics(Y, _fullP(P, valid_idx, Y.shape), valid_idx)
        vauc = float(np.nanmean(auc))
        hist.append(dict(epoch=ep + 1, train_loss=tot / max(cnt, 1), val_auc=vauc, val_prauc=float(np.nanmean(pr)), sec=round(time.time() - t0, 1)))
        if verbose:
            print(hist[-1], flush=True)
        if vauc > best + 1e-5:
            best, best_ep, bad = vauc, ep + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, dict(best_val_auc=best, best_epoch=best_ep, epochs_run=len(hist), history=hist, seconds=round(time.time() - t0, 1))


def _fullP(P, idx, shape):
    """metrics() Y ile ayni satir indekslerini ister; P'yi tam boyutlu diziye yerlestir."""
    full = np.full(shape, np.nan, dtype=np.float32)
    full[np.asarray(idx)] = P
    return full


def load_data():
    import pandas as pd
    comp = pd.read_csv(f'{DATA}/compounds.csv')
    Y = comp[TASKS].to_numpy(dtype=np.float32)
    graphs = pickle.load(open(f'{DATA}/graphs.pkl', 'rb'))
    study = pd.read_csv(f'{DATA}/study_compounds.csv')
    sgraphs = pickle.load(open(f'{DATA}/study_graphs.pkl', 'rb'))
    return comp, Y, graphs, study, sgraphs


def load_split(design, seed):
    return json.load(open(f'{SPLITS}/{design}_s{seed}.json'))
