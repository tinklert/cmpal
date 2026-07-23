# -*- coding: utf-8 -*-
"""
Models for CMPAL T+1 next-order recommendation.
Unified interface: forward(hist[B,L] long, hlen[B] long) -> logits[B, V+1] (index 0 = PAD, masked by caller).
Item index space: 0 = PAD, 1..V real items.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9

def causal_mask(L, device):
    return torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)

class PositionalEmb(nn.Module):
    def __init__(self, L, d):
        super().__init__()
        self.pe = nn.Embedding(L, d)
    def forward(self, x):
        B, L, _ = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        return x + self.pe(pos)

# ---------------- non-parametric baselines ----------------
class PopModel(nn.Module):
    """Global popularity. Static logits."""
    def __init__(self, V, pop):
        super().__init__()
        lp = torch.zeros(V + 1)
        lp[1:] = torch.log(torch.tensor(pop[1:], dtype=torch.float32) + 1.0)
        self.register_buffer("logpop", lp)
        self.dummy = nn.Parameter(torch.zeros(1))  # so optimizer has something
        self.trainable = False
    def forward(self, hist, hlen):
        B = hist.size(0)
        out = self.logpop.unsqueeze(0).expand(B, -1).clone()
        out[:, 0] = NEG
        return out + 0.0 * self.dummy

class RepeatLast(nn.Module):
    """Recency-weighted repeat over history, popularity fallback. Non-trainable."""
    def __init__(self, V, pop):
        super().__init__()
        self.V = V
        lp = torch.zeros(V + 1); lp[1:] = torch.log(torch.tensor(pop[1:], dtype=torch.float32) + 1.0)
        self.register_buffer("logpop", lp)
        self.dummy = nn.Parameter(torch.zeros(1))
        self.trainable = False
    def forward(self, hist, hlen):
        B, L = hist.shape
        device = hist.device
        out = (self.logpop.unsqueeze(0).expand(B, -1) * 0.01).clone()
        # recency weights: later positions higher
        w = torch.arange(1, L + 1, device=device, dtype=torch.float32).unsqueeze(0).expand(B, L)
        sc = torch.zeros(B, self.V + 1, device=device)
        sc.scatter_add_(1, hist.long(), w)
        out = out + 5.0 * sc
        out[:, 0] = NEG
        return out + 0.0 * self.dummy

# ---------------- trainable baselines ----------------
class GRU4Rec(nn.Module):
    def __init__(self, V, d=128, n_layers=1, dropout=0.2, **kw):
        super().__init__()
        self.item = nn.Embedding(V + 1, d, padding_idx=0)
        self.gru = nn.GRU(d, d, n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.do = nn.Dropout(dropout)
        self.out = nn.Linear(d, V + 1)
        self.trainable = True
    def forward(self, hist, hlen):
        x = self.do(self.item(hist))
        packed = nn.utils.rnn.pack_padded_sequence(x, hlen.cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        s = self.do(h[-1])
        o = self.out(s); o[:, 0] = NEG; return o

class Caser(nn.Module):
    def __init__(self, V, d=128, L=50, nh=16, nv=4, dropout=0.2, **kw):
        super().__init__()
        self.item = nn.Embedding(V + 1, d, padding_idx=0)
        self.L = L
        self.conv_h = nn.ModuleList([nn.Conv2d(1, nh, (h, d)) for h in range(1, 5)])
        self.conv_v = nn.Conv2d(1, nv, (L, 1))
        self.fc = nn.Linear(nh * 4 + nv * d, d)
        self.do = nn.Dropout(dropout)
        self.out = nn.Linear(d, V + 1)
        self.trainable = True
    def forward(self, hist, hlen):
        x = self.item(hist).unsqueeze(1)  # B,1,L,d
        ho = [F.relu(c(x)).squeeze(3).max(2)[0] for c in self.conv_h]
        ho = torch.cat(ho, 1)
        vo = F.relu(self.conv_v(x)).view(x.size(0), -1)
        s = self.do(F.relu(self.fc(torch.cat([ho, vo], 1))))
        o = self.out(s); o[:, 0] = NEG; return o

class NARM(nn.Module):
    def __init__(self, V, d=128, dropout=0.25, **kw):
        super().__init__()
        self.item = nn.Embedding(V + 1, d, padding_idx=0)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.A1 = nn.Linear(d, d, bias=False); self.A2 = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, 1, bias=False)
        self.do = nn.Dropout(dropout)
        self.B = nn.Linear(2 * d, d, bias=False)
        self.emb_out = nn.Linear(d, V + 1)
        self.trainable = True
    def forward(self, hist, hlen):
        mask = (hist > 0).float()
        x = self.do(self.item(hist))
        out, h = self.gru(x)
        ht = h[-1]  # global
        q = self.A1(ht).unsqueeze(1) + self.A2(out)
        alpha = self.v(torch.sigmoid(q)).squeeze(-1)
        alpha = alpha.masked_fill(mask == 0, NEG).softmax(1)
        c_local = (alpha.unsqueeze(-1) * out).sum(1)
        c = self.do(self.B(torch.cat([ht, c_local], 1)))
        o = self.emb_out(c); o[:, 0] = NEG; return o

class STAMP(nn.Module):
    def __init__(self, V, d=128, dropout=0.2, **kw):
        super().__init__()
        self.item = nn.Embedding(V + 1, d, padding_idx=0)
        self.w0 = nn.Linear(d, 1, bias=False)
        self.w1 = nn.Linear(d, d); self.w2 = nn.Linear(d, d); self.w3 = nn.Linear(d, d)
        self.mlp_a = nn.Linear(d, d); self.mlp_b = nn.Linear(d, d)
        self.do = nn.Dropout(dropout)
        self.trainable = True
    def forward(self, hist, hlen):
        mask = (hist > 0).float()
        x = self.item(hist)
        ms = x.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)  # avg memory
        idx = (hlen - 1).clamp(min=0)
        xt = x[torch.arange(x.size(0), device=x.device), idx]  # last item
        a = self.w0(torch.sigmoid(self.w1(x) + self.w2(xt).unsqueeze(1) + self.w3(ms).unsqueeze(1))).squeeze(-1)
        a = a.masked_fill(mask == 0, 0.0)
        ma = (a.unsqueeze(-1) * x).sum(1)
        hs = torch.tanh(self.mlp_a(ma)); ht = torch.tanh(self.mlp_b(xt))
        s = self.do(hs * ht)
        o = s @ self.item.weight.t(); o[:, 0] = NEG; return o

class SASRec(nn.Module):
    def __init__(self, V, d=128, L=50, n_layers=2, n_heads=2, dropout=0.2, **kw):
        super().__init__()
        self.item = nn.Embedding(V + 1, d, padding_idx=0)
        self.pos = PositionalEmb(L, d)
        self.do = nn.Dropout(dropout)
        enc = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(enc, n_layers)
        self.ln = nn.LayerNorm(d)
        self.trainable = True
    def encode(self, hist):
        B, L = hist.shape
        x = self.do(self.pos(self.item(hist)))
        pad = (hist == 0)
        x = self.enc(x, mask=causal_mask(L, hist.device), src_key_padding_mask=pad)
        return self.ln(x)
    def forward(self, hist, hlen):
        x = self.encode(hist)
        idx = (hlen - 1).clamp(min=0)
        s = x[torch.arange(x.size(0), device=x.device), idx]
        o = s @ self.item.weight.t(); o[:, 0] = NEG; return o

class BERT4Rec(nn.Module):
    def __init__(self, V, d=128, L=51, n_layers=2, n_heads=2, dropout=0.2, **kw):
        super().__init__()
        self.V = V
        self.item = nn.Embedding(V + 2, d, padding_idx=0)  # V+1 = [MASK]
        self.mask_id = V + 1
        self.pos = PositionalEmb(L + 1, d)
        self.do = nn.Dropout(dropout)
        enc = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(enc, n_layers)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, V + 1)
        self.trainable = True
    def forward(self, hist, hlen):
        # right-padded input: place [MASK] right after last real item (position hlen), predict it
        B, L = hist.shape; device = hist.device
        mask_col = torch.zeros((B, 1), device=device, dtype=hist.dtype)
        seq = torch.cat([hist, mask_col], 1)
        pos = hlen.clamp(max=L)  # mask goes at index = hlen (after last real item)
        ar = torch.arange(B, device=device)
        seq[ar, pos] = self.mask_id
        x = self.do(self.pos(self.item(seq)))
        pad = (seq == 0)
        x = self.ln(self.enc(x, src_key_padding_mask=pad))
        s = x[ar, pos]  # mask position
        o = self.out(s); o[:, 0] = NEG; return o

class SRGNN(nn.Module):
    """Session-graph GNN (gated). Builds per-sample item graph from history."""
    def __init__(self, V, d=128, steps=1, dropout=0.2, **kw):
        super().__init__()
        self.item = nn.Embedding(V + 1, d, padding_idx=0)
        self.d = d; self.steps = steps
        self.W_in = nn.Linear(d, d); self.W_out = nn.Linear(d, d)
        self.gru = nn.GRUCell(2 * d, d)
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, 1, bias=False)
        self.fc = nn.Linear(2 * d, d, bias=False)
        self.do = nn.Dropout(dropout)
        self.trainable = True
    def forward(self, hist, hlen):
        B, L = hist.shape; device = hist.device
        mask = (hist > 0).float()
        h = self.item(hist)  # B,L,d
        # adjacency from consecutive transitions (normalized)
        A = torch.zeros(B, L, L, device=device)
        prev = hist[:, :-1]; nxt = hist[:, 1:]
        valid = ((prev > 0) & (nxt > 0))
        for b in range(B):  # L small; vectorize over edges
            pass
        # vectorized adjacency: connect position i->i+1 when both valid
        ar = torch.arange(L - 1, device=device)
        for_idx = valid.float()
        A[:, ar, ar + 1] += for_idx
        Ain = A / A.sum(1, keepdim=True).clamp(min=1)
        Aout = A.transpose(1, 2) / A.transpose(1, 2).sum(1, keepdim=True).clamp(min=1)
        for _ in range(self.steps):
            m = torch.cat([Ain @ self.W_in(h), Aout @ self.W_out(h)], -1)
            h = self.gru(m.reshape(B * L, -1), h.reshape(B * L, -1)).view(B, L, -1)
        idx = (hlen - 1).clamp(min=0)
        ht = h[torch.arange(B, device=device), idx]
        q = self.q(ht).unsqueeze(1) + self.k(h)
        alpha = self.v(torch.sigmoid(q)).squeeze(-1).masked_fill(mask == 0, 0.0)
        sg = (alpha.unsqueeze(-1) * h).sum(1)
        s = self.do(self.fc(torch.cat([sg, ht], -1)))
        o = s @ self.item.weight.t(); o[:, 0] = NEG; return o

# ---------------- shared causal encoder for SSM / CMPAL ----------------
class CausalTCN(nn.Module):
    """Dilated causal temporal-conv stack (left-padded, no future leakage). Robustness backbone."""
    def __init__(self, d, n_layers=2, kernel=3, dropout=0.2):
        super().__init__()
        self.layers = nn.ModuleList()
        self.do = nn.Dropout(dropout)
        for i in range(n_layers):
            dil = 2 ** i
            self.layers.append(nn.ModuleDict({
                "conv": nn.Conv1d(d, d, kernel, padding=0, dilation=dil),
                "ln": nn.LayerNorm(d),
            }))
        self.kernel = kernel
    def forward(self, x):  # x: [B,L,d]
        h = x.transpose(1, 2)  # [B,d,L]
        for i, lyr in enumerate(self.layers):
            dil = 2 ** i
            pad = (self.kernel - 1) * dil
            hp = F.pad(h, (pad, 0))  # left pad -> causal
            z = F.relu(lyr["conv"](hp))
            z = self.do(z)
            h = h + z  # residual
            h = lyr["ln"](h.transpose(1, 2)).transpose(1, 2)
        return h.transpose(1, 2)  # [B,L,d]

class CausalEncoder(nn.Module):
    def __init__(self, V, d, L, backbone="transformer", n_layers=2, n_heads=2, dropout=0.2):
        super().__init__()
        self.backbone = backbone
        self.item = nn.Embedding(V + 1, d, padding_idx=0)
        self.do = nn.Dropout(dropout)
        if backbone == "transformer":
            self.pos = PositionalEmb(L, d)
            enc = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, batch_first=True, activation="gelu", norm_first=True)
            self.enc = nn.TransformerEncoder(enc, n_layers)
            self.ln = nn.LayerNorm(d)
        elif backbone == "gru":
            self.gru = nn.GRU(d, d, n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        elif backbone == "lstm":
            self.lstm = nn.LSTM(d, d, n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        elif backbone == "tcn":
            self.pos = PositionalEmb(L, d)
            self.tcn = CausalTCN(d, n_layers=max(n_layers, 3), kernel=3, dropout=dropout)
        else:
            raise ValueError("backbone " + backbone)
    def all_states(self, hist):
        """return states at every position [B,L,d] (causal)."""
        if self.backbone == "transformer":
            B, L = hist.shape
            x = self.do(self.pos(self.item(hist)))
            pad = (hist == 0)
            x = self.enc(x, mask=causal_mask(L, hist.device), src_key_padding_mask=pad)
            return self.ln(x)
        elif self.backbone == "gru":
            x = self.do(self.item(hist))
            out, _ = self.gru(x)
            return out
        elif self.backbone == "lstm":
            x = self.do(self.item(hist))
            out, _ = self.lstm(x)
            return out
        else:  # tcn
            x = self.do(self.pos(self.item(hist)))
            return self.tcn(x)

class BlackBoxSSM(nn.Module):
    """CMPAL minus φ-T decoupling: encoder -> single state vector -> scores. = ablation (a)."""
    def __init__(self, V, d=128, L=50, backbone="transformer", n_layers=2, n_heads=2, dropout=0.2, **kw):
        super().__init__()
        self.enc = CausalEncoder(V, d, L, backbone, n_layers, n_heads, dropout)
        self.trainable = True
    def forward(self, hist, hlen):
        x = self.enc.all_states(hist)
        idx = (hlen - 1).clamp(min=0)
        s = x[torch.arange(x.size(0), device=x.device), idx]
        o = s @ self.enc.item.weight.t(); o[:, 0] = NEG; return o

# ---------------- CMPAL: thermodynamic phi-T SSM ----------------
class CMPAL(nn.Module):
    """
    Potential-temperature decoupling + per-axis Gibbs choice + OU thermostat + GNN-style shrinkage
    + variational uncertainty weighting + behavioral temperature readout.

    score(s) = sum_k omega_k * <phi_k, psi_k(s)> / T_k     (per-axis Gibbs additive energy)
      phi_k : L2-normalized per-axis user preference (cond i)      [decouple ON]
      T_k   : per-axis temperature = exp(logT), OU-regularized      [temperature ON]
      omega_k: precision weight from variational head              [varw ON]
    ablation flags let us turn each component off.
    """
    def __init__(self, V, d=128, L=50, K=4, backbone="transformer", n_layers=2, n_heads=2, dropout=0.2,
                 cate_id=None, price_bucket=None, n_cate=0, n_price=8, n_users=1,
                 decouple=True, temperature=True, per_axis_T=True, ou=True, gnn=True, varw=True, readout=True,
                 exploit=True, lam_phi=1e-4, lam_ou=1e-3, lam_read=1e-2, shrink_bias=0.0,
                 temp_mode="learned", exploit_mode="gated", **kw):
        super().__init__()
        assert d % K == 0
        self.V, self.d, self.K, self.db = V, d, K, d // K
        self.decouple, self.temperature, self.per_axis_T = decouple, temperature, per_axis_T
        self.ou, self.gnn, self.varw, self.readout, self.exploit = ou, gnn, varw, readout, exploit
        # robustness module-replacement knobs (canonical defaults preserve original forward):
        #   temp_mode: learned (per-axis Gibbs temperature, canonical) | fixedT (T=1, plain cosine energy) | mlp (MLP scorer replaces a/T)
        #   exploit_mode: gated (per-axis temperature-gated count, canonical) | fixed (ungated constant weight) | lastitem (only last item boosted)
        self.temp_mode, self.exploit_mode = temp_mode, exploit_mode
        if temp_mode == "mlp":
            self.mlp_score = nn.Sequential(nn.Linear(self.db, self.db), nn.ReLU(), nn.Linear(self.db, 1))
        self.lam_phi, self.lam_ou, self.lam_read = lam_phi, lam_ou, lam_read
        self.enc = CausalEncoder(V, d, L, backbone, n_layers, n_heads, dropout)
        self.do = nn.Dropout(dropout)
        # heads
        self.phi_head = nn.Linear(d, d)             # -> K blocks
        # temperature: shared scalar logT + per-axis residual (residual scale init 0 => starts == global T)
        self.logT_shared = nn.Linear(d, 1)
        self.logT_axis = nn.Linear(d, K)
        self.axis_resid_scale = nn.Parameter(torch.zeros(1))   # init 0: per-axis T is a learned residual on global T
        self.ou_scale = nn.Parameter(torch.zeros(1))           # init 0: context->temp dynamics is a learned residual
        self.varw_scale = nn.Parameter(torch.zeros(1))         # init 0: uncertainty weighting is a learned residual (==uniform at init)
        self.logvar_head = nn.Linear(d, K)
        self.Tbar = nn.Parameter(torch.zeros(1))    # global log baseline temperature
        self.ctx_gamma = nn.Linear(d, 1)            # context->temp (OU gamma term proxy, shared)
        self.user_logT = nn.Embedding(max(int(n_users), 1), 1)   # T̄_u: per-user OU temperature baseline (random effect)
        nn.init.zeros_(self.user_logT.weight)
        self.ctx_time = nn.Linear(5, 1)             # g(c_t): real temporal context (gap/dow/month) -> temperature; NOT seen by encoder
        # axis anchors (auxiliary): predict cate & price from axis-0/1 item blocks
        self.n_cate = max(int(n_cate), 1); self.n_price = max(int(n_price), 1)
        self.register_buffer("cate_id", cate_id if cate_id is not None else torch.zeros(self.V + 1, dtype=torch.long))
        self.register_buffer("price_bucket", price_bucket if price_bucket is not None else torch.zeros(self.V + 1, dtype=torch.long))
        if cate_id is not None and n_cate > 0:
            self.cate_clf = nn.Linear(self.db, n_cate)
        if price_bucket is not None:
            self.price_clf = nn.Linear(self.db, n_price)
        # GNN shrinkage gate
        self.shrink_a = nn.Parameter(torch.tensor(1.0 + shrink_bias))   # higher -> more shrinkage to user history profile (short users)
        self.shrink_b = nn.Parameter(torch.tensor(0.3))
        # per-axis temperature-gated exploit (low-T = 检索/复购): axis k has its own discrete code
        #   axis 0 = category, axis 1 = price bucket, axes 2..K-1 = exact item identity
        self.exploit_gate_k = nn.Linear(d, K)   # per-axis exploit propensity (inverse temperature per axis)
        self.rep_scale = nn.Parameter(torch.tensor(2.0))
        self.div_w = nn.Parameter(torch.zeros(1))  # OU context: recent switch-rate -> temperature
        # semantic axis encodings psi_k(s) (axes coherent with exploit codes): category / price / identity
        self.cate_emb = nn.Embedding(self.n_cate, self.db)
        self.price_emb = nn.Embedding(self.n_price, self.db)
        self.id_emb = nn.Embedding(self.V + 1, (self.K - 2) * self.db, padding_idx=0)
        self.trainable = True

    def item_axis(self):
        # semantic psi_k(s): [V+1,K,db] = [category, price, identity blocks...]
        ce = self.cate_emb(self.cate_id); pe = self.price_emb(self.price_bucket)
        ie = self.id_emb.weight.view(self.V + 1, self.K - 2, self.db)
        return torch.cat([ce.unsqueeze(1), pe.unsqueeze(1), ie], dim=1)

    def forward(self, hist, hlen, uid=None, ctx=None, return_aux=False):
        B, L = hist.shape; device = hist.device
        states = self.enc.all_states(hist)                     # [B,L,d]
        idx = (hlen - 1).clamp(min=0)
        ar = torch.arange(B, device=device)
        h = states[ar, idx]                                    # [B,d] last state
        h = self.do(h)

        psi = self.item_axis()                                 # [V+1,K,db]

        if self.decouple:
            phi = self.phi_head(h).view(B, self.K, self.db)    # [B,K,db]
            phi = F.normalize(phi, dim=-1)                     # cond (i): ||phi_k||=1
            # GNN-style shrinkage (§1.5): cold users fall back to a LEARNED population axis prototype
            # (axis-neighbor aggregate), not their own thin history -> robust for very short sequences.
            if self.gnn:
                hist_psi = psi[hist]                            # [B,L,K,db]
                m = (hist > 0).float().unsqueeze(-1).unsqueeze(-1)
                prof = (hist_psi * m).sum(1) / m.sum(1).clamp(min=1)   # [B,K,db] user history profile
                prof = F.normalize(prof, dim=-1)
                g = torch.sigmoid(self.shrink_a - self.shrink_b * hlen.float()).view(B, 1, 1)
                phi = F.normalize((1 - g) * phi + g * prof, dim=-1)
            # per-axis affinity a_k(s) = <phi_k, psi_k(s)>
            a = torch.einsum("bkd,vkd->bvk", phi, psi)         # [B,V+1,K]
        else:
            # no decoupling: plain dot with full state
            a = (h @ self.enc.item.weight.t()).unsqueeze(-1)   # [B,V+1,1]

        if not (self.temperature and self.decouple):
            # degenerate paths (no temperature or no decoupling): plain additive energy
            if self.temperature and not self.decouple:
                logT = (self.Tbar + self.logT_shared(h)).clamp(-3, 3)
                energy = a.squeeze(-1) / logT.exp()
            else:
                energy = a.sum(-1)
            if self.exploit:
                w = torch.arange(1, L + 1, device=device, dtype=torch.float32).unsqueeze(0) * (hist > 0).float()
                im = torch.zeros(B, self.V + 1, device=device); im.scatter_add_(1, hist, w)
                energy = energy + self.rep_scale * F.softplus(self.exploit_gate_k(h)).mean(1, keepdim=True) * torch.log1p(im)
        else:
            # ---- unified per-axis explore + exploit, weighted by per-axis reliability ----
            # per-axis temperature T_k = exp(shared + OU context + per-axis residual)
            logT = self.Tbar + self.logT_shared(h)                              # [B,1]
            if self.ou:                                                         # OU thermostat -> staticT removes it
                # context->temperature. NB: T̄_u user-baseline and real temporal g(c_t) (days-since-last/dow/month)
                # were both tested and found encoder-redundant for Stage-A accuracy (report §4) -> kept minimal.
                logT = logT + self.ou_scale * self.ctx_gamma(h)
            if self.per_axis_T:
                logT = logT + self.axis_resid_scale * self.logT_axis(h)         # [B,K]
            T = logT.clamp(-3, 3).exp().unsqueeze(1)                            # [B,1,1|K]
            if self.temp_mode == "fixedT":                                      # robustness: drop learned temperature (T=1)
                explore = a
            elif self.temp_mode == "mlp":                                       # robustness: MLP scorer replaces Gibbs a/T
                phi_e = phi.unsqueeze(1)                                        # [B,1,K,db]
                explore = self.mlp_score(phi_e * psi.unsqueeze(0)).squeeze(-1) # [B,V+1,K]
            else:
                explore = a / T                                                # [B,V+1,K]  Gibbs preference field

            exploit = torch.zeros_like(explore)
            if self.exploit:
                w = torch.arange(1, L + 1, device=device, dtype=torch.float32).unsqueeze(0) * (hist > 0).float()
                histc = self.cate_id[hist]; cm = torch.zeros(B, self.n_cate, device=device); cm.scatter_add_(1, histc, w)
                rep0 = cm[:, self.cate_id]
                histp = self.price_bucket[hist]; pm = torch.zeros(B, self.n_price, device=device); pm.scatter_add_(1, histp, w)
                rep1 = pm[:, self.price_bucket]
                im = torch.zeros(B, self.V + 1, device=device); im.scatter_add_(1, hist, w)
                if self.exploit_mode == "lastitem":                            # robustness: only the single last item is boosted
                    im = torch.zeros(B, self.V + 1, device=device)
                    last = hist[ar, (hlen - 1).clamp(min=0)]
                    im[ar, last] = 1.0
                    reps = [torch.zeros_like(im), torch.zeros_like(im)] + [im] * (self.K - 2)
                else:
                    reps = [rep0, rep1] + [im] * (self.K - 2)
                rep_stack = torch.stack([torch.log1p(r) for r in reps], dim=-1)  # [B,V+1,K]
                if self.exploit_mode == "fixed":                               # robustness: ungated constant exploit weight
                    bk = torch.ones(B, self.K, device=device)
                else:
                    bk = F.softplus(self.exploit_gate_k(h))                      # [B,K] per-axis exploit propensity
                    if not self.per_axis_T:
                        bk = bk.mean(1, keepdim=True).expand(-1, self.K)
                exploit = self.rep_scale * bk.unsqueeze(1) * rep_stack          # [B,V+1,K]

            axis_score = explore + exploit                                      # [B,V+1,K]
            if self.varw:                                                       # per-axis reliability weighting (novarw -> uniform)
                logvar = self.logvar_head(h).clamp(-6, 6)
                base = F.softmax(-logvar, dim=-1) * self.K
                omega = (1.0 + self.varw_scale * (base - 1.0)).unsqueeze(1)     # [B,1,K]
            else:
                omega = 1.0
            energy = (omega * axis_score).sum(-1)                               # [B,V+1] decoupled per-axis energy

        energy = energy.clone(); energy[:, 0] = NEG
        if not return_aux:
            return energy
        aux = self._aux_losses(states, hist, hlen, psi)
        return energy, aux

    @torch.no_grad()
    def export_state(self, hist, hlen, uid=None, ctx=None):
        """Stage-B freeze export: per-axis temperature T_k, decoupled value basis phi_k, and per-axis
        affinity a_k(s) over the full SKU set. Mirrors the canonical (decouple+temperature, ou=False) forward.
        Returns dict of CPU tensors: phi [B,K,db], T [B,K], a [B,V+1,K]."""
        self.eval()
        B, L = hist.shape; device = hist.device
        states = self.enc.all_states(hist)
        idx = (hlen - 1).clamp(min=0); ar = torch.arange(B, device=device)
        h = states[ar, idx]                                            # no dropout in eval
        psi = self.item_axis()
        phi = F.normalize(self.phi_head(h).view(B, self.K, self.db), dim=-1)
        if self.gnn:
            hist_psi = psi[hist]; m = (hist > 0).float().unsqueeze(-1).unsqueeze(-1)
            prof = F.normalize((hist_psi * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)
            g = torch.sigmoid(self.shrink_a - self.shrink_b * hlen.float()).view(B, 1, 1)
            phi = F.normalize((1 - g) * phi + g * prof, dim=-1)
        a = torch.einsum("bkd,vkd->bvk", phi, psi)                     # [B,V+1,K] per-axis affinity
        logT = self.Tbar + self.logT_shared(h)
        if self.ou:
            logT = logT + self.ou_scale * self.ctx_gamma(h)
        if self.per_axis_T:
            logT = logT + self.axis_resid_scale * self.logT_axis(h)    # [B,K]
        else:
            logT = logT.expand(-1, self.K)
        T = logT.clamp(-3, 3).exp()                                    # [B,K] per-axis temperature
        return {"phi": phi.cpu(), "T": T.cpu(), "a": a.cpu()}

    @torch.no_grad()
    def explain(self, hist, hlen, uid=None, ctx=None):
        """Interpretability export (canonical decouple+temperature path).
        Returns per-instance: T[B,K] per-axis temperature, omega[B,K] reliability weight,
        axis_score[B,V+1,K] = omega*(explore+exploit) per axis, energy[B,V+1] total.
        Lets us decompose WHY an item is recommended into category/price/identity axes."""
        self.eval()
        B, L = hist.shape; device = hist.device
        states = self.enc.all_states(hist)
        idx = (hlen - 1).clamp(min=0); ar = torch.arange(B, device=device)
        h = states[ar, idx]
        psi = self.item_axis()
        phi = F.normalize(self.phi_head(h).view(B, self.K, self.db), dim=-1)
        if self.gnn:
            hist_psi = psi[hist]; m = (hist > 0).float().unsqueeze(-1).unsqueeze(-1)
            prof = F.normalize((hist_psi * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)
            g = torch.sigmoid(self.shrink_a - self.shrink_b * hlen.float()).view(B, 1, 1)
            phi = F.normalize((1 - g) * phi + g * prof, dim=-1)
        a = torch.einsum("bkd,vkd->bvk", phi, psi)
        logT = self.Tbar + self.logT_shared(h)
        if self.ou: logT = logT + self.ou_scale * self.ctx_gamma(h)
        if self.per_axis_T: logT = logT + self.axis_resid_scale * self.logT_axis(h)
        else: logT = logT.expand(-1, self.K)
        T = logT.clamp(-3, 3).exp()                                # [B,K]
        explore = a / T.unsqueeze(1)
        exploit = torch.zeros_like(explore)
        if self.exploit:
            w = torch.arange(1, L + 1, device=device, dtype=torch.float32).unsqueeze(0) * (hist > 0).float()
            histc = self.cate_id[hist]; cm = torch.zeros(B, self.n_cate, device=device); cm.scatter_add_(1, histc, w); rep0 = cm[:, self.cate_id]
            histp = self.price_bucket[hist]; pm = torch.zeros(B, self.n_price, device=device); pm.scatter_add_(1, histp, w); rep1 = pm[:, self.price_bucket]
            im = torch.zeros(B, self.V + 1, device=device); im.scatter_add_(1, hist, w)
            reps = [rep0, rep1] + [im] * (self.K - 2)
            rep_stack = torch.stack([torch.log1p(r) for r in reps], dim=-1)
            bk = F.softplus(self.exploit_gate_k(h))
            if not self.per_axis_T: bk = bk.mean(1, keepdim=True).expand(-1, self.K)
            exploit = self.rep_scale * bk.unsqueeze(1) * rep_stack
        axis_raw = explore + exploit
        if self.varw:
            logvar = self.logvar_head(h).clamp(-6, 6)
            base = F.softmax(-logvar, dim=-1) * self.K
            omega = (1.0 + self.varw_scale * (base - 1.0))             # [B,K]
        else:
            omega = torch.ones(B, self.K, device=device)
        axis_score = omega.unsqueeze(1) * axis_raw                     # [B,V+1,K]
        energy = axis_score.sum(-1); energy = energy.clone(); energy[:, 0] = NEG
        gate = F.softplus(self.exploit_gate_k(h)) if self.exploit else torch.zeros(B, self.K, device=device)
        return {"T": T, "omega": omega, "axis_score": axis_score, "energy": energy, "gate": gate}

    def _aux_losses(self, states, hist, hlen, psi):
        """L_state priors: phi slow-drift, OU on logT, readout moment-match, axis anchors."""
        B, L = hist.shape; device = hist.device
        loss = states.new_zeros(())
        valid = (hist > 0).float()                              # [B,L]
        if self.decouple and (self.lam_phi > 0 or (self.ou and self.lam_ou > 0)):
            phi_all = F.normalize(self.phi_head(states).view(B, L, self.K, self.db), dim=-1)
            # slow drift: ||phi_t - phi_{t-1}||^2
            dphi = (phi_all[:, 1:] - phi_all[:, :-1]).pow(2).sum(-1)   # [B,L-1,K]
            vp = (valid[:, 1:] * valid[:, :-1]).unsqueeze(-1)
            loss = loss + self.lam_phi * (dphi * vp).sum() / vp.sum().clamp(min=1)
            if self.temperature and self.ou:
                logT_all = self.logT_shared(states)                    # [B,L,1]
                if self.per_axis_T:
                    logT_all = logT_all + self.axis_resid_scale * self.logT_axis(states)  # [B,L,K]
                # OU residual: logT_t - rho*logT_{t-1} - (1-rho)*Tbar  (rho fixed 0.5)
                rho = 0.5
                res = (logT_all[:, 1:] - rho * logT_all[:, :-1] - (1 - rho) * self.Tbar)
                loss = loss + self.lam_ou * (res.pow(2) * vp).sum() / vp.sum().clamp(min=1)
        # axis anchors: axis-0 block -> cate, axis-1 block -> price (interpretability of learned axes)
        if self.cate_id is not None and hasattr(self, "cate_clf"):
            psi0 = psi[1:, 0, :]
            cl = F.cross_entropy(self.cate_clf(psi0), self.cate_id[1:].to(device))
            loss = loss + 0.05 * cl
        if self.price_bucket is not None and hasattr(self, "price_clf") and self.K > 1:
            psi1 = psi[1:, 1, :]
            pl = F.cross_entropy(self.price_clf(psi1), self.price_bucket[1:].to(device))
            loss = loss + 0.05 * pl
        return loss

def build_model(name, cfg, items):
    V = cfg["V"]; d = cfg["d"]; L = cfg["maxlen"]
    pop = items["pop"]
    if name == "POP": return PopModel(V, pop)
    if name == "RepeatLast": return RepeatLast(V, pop)
    if name == "GRU4Rec": return GRU4Rec(V, d, dropout=cfg["dropout"])
    if name == "Caser": return Caser(V, d, L, dropout=cfg["dropout"])
    if name == "NARM": return NARM(V, d, dropout=cfg["dropout"])
    if name == "STAMP": return STAMP(V, d, dropout=cfg["dropout"])
    if name == "SASRec": return SASRec(V, d, L, dropout=cfg["dropout"])
    if name == "BERT4Rec": return BERT4Rec(V, d, L, dropout=cfg["dropout"])
    if name == "SRGNN": return SRGNN(V, d, dropout=cfg["dropout"])
    if name == "BlackBoxSSM": return BlackBoxSSM(V, d, L, backbone=cfg.get("backbone", "transformer"), dropout=cfg["dropout"])
    if name.startswith("CMPAL"):
        cate = torch.tensor(items["cate_id"], dtype=torch.long)
        price = torch.tensor(items["price_bucket"], dtype=torch.long)
        flags = cfg.get("flags", {})
        return CMPAL(V, d, L, K=cfg.get("K", 4), backbone=cfg.get("backbone", "transformer"),
                     dropout=cfg["dropout"], cate_id=cate, price_bucket=price,
                     n_cate=int(items["n_cate"]), n_price=int(items["n_price"]),
                     n_users=int(cfg.get("n_users", 1)), **flags)
    raise ValueError(name)
