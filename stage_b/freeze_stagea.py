# -*- coding: utf-8 -*-
"""Stage-B step 2: train CANONICAL Stage-A (CMPAL_full, ou=False static-temp) on 217930,
freeze it, and export per-context state for Stage-B reward + 命题2:
  - P[V+1]        Stage-A next-SKU distribution  (P_accept = P[recommended])
  - T[K]          per-axis temperature           (axis0=category, axis1=price)
  - Pcat[n_cate]  per-axis(category) Gibbs choice dist  ∝ exp(<phi0,cate_emb>/T0)
  - Pprice[n_price]
  - target, uid, hlen, hist (recent item ids)
Exports BOTH train(<=t*) contexts (sampled, for preference pairs) and test contexts (for eval).
All fitting is on <=t* only; test export is for evaluation, never for pair construction."""
import os, json, argparse, numpy as np, torch, torch.nn.functional as F
import sys; sys.path.insert(0, "/root/autodl-tmp/cmpal_run")
from models import build_model
NEG = -1e9

def load_split(d, name):
    z = np.load(os.path.join(d, name + ".npz"))
    return (z["hist"], z["hlen"], z["target"],
            z["uid"] if "uid" in z.files else np.zeros(len(z["target"]), np.int32),
            z["ctx"] if "ctx" in z.files else np.zeros((len(z["target"]),5), np.float32))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/autodl-tmp/cmpal_run/data_217930")
    ap.add_argument("--out", default="/root/autodl-tmp/cmpal_run/stage_b")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_train_ctx", type=int, default=4000)  # sampled <=t* contexts for prefs
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = "cuda"
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    items = {k: np.load(os.path.join(args.data,"items.npz"),allow_pickle=True)[k]
             for k in np.load(os.path.join(args.data,"items.npz"),allow_pickle=True).files}
    cfg = dict(V=meta["V"], d=128, maxlen=meta["maxlen"], dropout=0.2, K=4,
               flags=dict(decouple=True, temperature=True, per_axis_T=True, ou=False, gnn=True,
                          varw=True, readout=True, exploit=True, lam_ou=1e-3, lam_phi=1e-4),
               backbone="transformer", n_users=int(meta.get("n_users",1)))
    model = build_model("CMPAL", cfg, items).to(dev)

    tr = load_split(args.data,"train"); va = load_split(args.data,"val"); te = load_split(args.data,"test")
    H,Hl,T,U,C = [torch.tensor(x).to(dev) for x in tr]
    H=H.long(); Hl=Hl.long(); T=T.long(); U=U.long(); C=C.float()
    N=H.size(0)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
    # quick val ndcg for early stop
    vh,vhl,vt,vu,vc=[torch.tensor(x).to(dev) for x in va]
    vh=vh.long(); vhl=vhl.long(); vt=vt.long(); vu=vu.long(); vc=vc.float()
    best=-1; bad=0; best_state=None
    for ep in range(args.epochs):
        model.train(); perm=torch.randperm(N,device=dev); tot=0;nb=0
        for i in range(0,N,args.bs):
            b=perm[i:i+args.bs]
            logits,aux=model(H[b],Hl[b],uid=U[b],ctx=C[b],return_aux=True)
            loss=F.cross_entropy(logits,T[b])+aux
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); opt.zero_grad()
            tot+=loss.item(); nb+=1
        sched.step()
        model.eval()
        with torch.no_grad():
            vl=[]
            for i in range(0,vh.size(0),4096):
                lg=model(vh[i:i+4096],vhl[i:i+4096],uid=vu[i:i+4096],ctx=vc[i:i+4096])
                lg=torch.nan_to_num(lg,nan=NEG)
                ts=lg.gather(1,vt[i:i+4096].unsqueeze(1)); rank=(lg>ts).sum(1).float()+1
                vl.append((rank<=10).float()/torch.log2(rank+1))
            nd=torch.cat(vl).mean().item()
        print(f"ep{ep+1} loss={tot/nb:.4f} val_ndcg10={nd:.4f}",flush=True)
        if nd>best: best=nd; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=4: print("early stop",flush=True); break
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(args.out,"stagea_217930.pt"))
    print("STAGEA_SAVED best_val_ndcg10=%.4f"%best,flush=True)

    # ---- export per-context frozen state ----
    cate_emb = model.cate_emb.weight.detach()    # [n_cate, db]
    price_emb = model.price_emb.weight.detach()  # [n_price, db]
    n_cate=cate_emb.size(0); n_price=price_emb.size(0)

    @torch.no_grad()
    def export(split, idx):
        h=torch.tensor(split[0][idx]).long().to(dev); hl=torch.tensor(split[1][idx]).long().to(dev)
        tg=torch.tensor(split[2][idx]).long(); u=torch.tensor(split[3][idx]).long().to(dev)
        c=torch.tensor(split[4][idx]).float().to(dev)
        Ps=[]; Ts=[]; Pcats=[]; Pprices=[]
        for i in range(0,h.size(0),2048):
            sl=slice(i,i+2048)
            lg=model(h[sl],hl[sl],uid=u[sl],ctx=c[sl]); lg=torch.nan_to_num(lg,nan=NEG)
            Ps.append(F.softmax(lg,dim=-1).cpu())
            st=model.export_state(h[sl],hl[sl],uid=u[sl],ctx=c[sl])
            phi=st["phi"].to(dev); Tk=st["T"].to(dev)             # [b,K,db],[b,K]
            # per-axis(category) Gibbs: a0_c=<phi0,cate_emb_c>; Pcat=softmax(a0/T0)
            a0=torch.einsum("bd,cd->bc",phi[:,0,:],cate_emb)       # [b,n_cate]
            a1=torch.einsum("bd,pd->bp",phi[:,1,:],price_emb)      # [b,n_price]
            Pcats.append(F.softmax(a0/Tk[:,0:1].clamp(min=1e-3),dim=-1).cpu())
            Pprices.append(F.softmax(a1/Tk[:,1:2].clamp(min=1e-3),dim=-1).cpu())
            Ts.append(Tk.cpu())
        return (torch.cat(Ps).numpy(), torch.cat(Ts).numpy(), torch.cat(Pcats).numpy(),
                torch.cat(Pprices).numpy(), tg.numpy(),
                split[1][idx].astype(np.int32), split[3][idx].astype(np.int64),
                split[0][idx].astype(np.int32))

    ntr=min(args.n_train_ctx, len(tr[2])); tr_idx=np.random.choice(len(tr[2]),ntr,replace=False)
    te_idx=np.arange(len(te[2]))
    for tag,split,idx in (("train",tr,tr_idx),("test",te,te_idx)):
        P,Tk,Pc,Pp,tg,hl,uid,hist=export(split,idx)
        np.savez(os.path.join(args.out,f"sa_ctx_{tag}_217930.npz"),
                 P=P,T=Tk,Pcat=Pc,Pprice=Pp,target=tg,hlen=hl,uid=uid,hist=hist,idx=idx)
        print(f"exported {tag}: n={len(tg)} P{P.shape} T{Tk.shape}",flush=True)
    np.savez(os.path.join(args.out,"sa_meta_217930.npz"),
             cate_id=items["cate_id"],price_bucket=items["price_bucket"],
             item_name=items["item_name"],pop=items["pop"],n_cate=n_cate,n_price=n_price,V=meta["V"])
    print("EXPORT_DONE",flush=True)

if __name__=="__main__":
    main()
