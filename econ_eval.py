# -*- coding: utf-8 -*-
"""Task 4: economic-benefit analysis.
Trains each model (seed 0) and computes GMV-weighted next-order capture:
  captured_GMV@k = sum_{i: target in topk_i} price_median(target_i) / N   (expected RMB per recommendation)
A better next-order predictor anticipates more (and higher-value) purchases -> captures more GMV.
Reports per-model captured GMV@{1,5,10}, avg recommended-item price, and lift vs best baseline.
"""
import os, json, time, argparse, math, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from models import build_model
NEG=-1e9

def load_split(d,name):
    z=np.load(os.path.join(d,name+".npz"))
    n=len(z["target"]); uid=z["uid"] if "uid" in z.files else np.zeros(n,np.int32)
    ctx=z["ctx"] if "ctx" in z.files else np.zeros((n,5),np.float32)
    return (torch.tensor(z["hist"],dtype=torch.long),torch.tensor(z["hlen"],dtype=torch.long),
            torch.tensor(z["target"],dtype=torch.long),torch.tensor(uid,dtype=torch.long),
            torch.tensor(ctx,dtype=torch.float32))
def load_items(d):
    z=np.load(os.path.join(d,"items.npz"),allow_pickle=True); return {k:z[k] for k in z.files}

def price_vector(items, axis_path):
    names=items["item_name"]; V=len(names)
    name2p={}
    for l in open(axis_path):
        try:
            o=json.loads(l); name2p[o["item_name"]]=float(o.get("price_median") or 0)
        except Exception:
            pass
    vals=[name2p.get(str(n),0.0) for n in names]
    arr=np.array(vals,dtype=np.float64)
    med=np.median(arr[arr>0]) if (arr>0).any() else 1.0
    arr[arr<=0]=med  # fallback for unmatched/zero
    arr[0]=0.0       # PAD
    return arr, med

@torch.no_grad()
def econ_eval(model, te, price, device, is_cmpal, bs=4096, Ks=(1,5,10)):
    model.eval(); hist,hlen,tgt,uid,ctx=te; N=hist.size(0)
    pr=torch.tensor(price,dtype=torch.float64,device=device)
    cap={k:0.0 for k in Ks}; hits={k:0 for k in Ks}; rec_price_sum=0.0
    for i in range(0,N,bs):
        h=hist[i:i+bs].to(device); hl=hlen[i:i+bs].to(device); t=tgt[i:i+bs].to(device)
        u=uid[i:i+bs].to(device); c=ctx[i:i+bs].to(device)
        logits=model(h,hl,uid=u,ctx=c) if is_cmpal else model(h,hl)
        logits=torch.nan_to_num(logits,nan=NEG,posinf=1e9,neginf=NEG)
        topk=torch.topk(logits,max(Ks),dim=1).indices  # [B,maxK]
        tgt_p=pr[t]
        rec_price_sum += pr[topk[:,0]].sum().item()  # avg price of the top-1 recommended item
        for k in Ks:
            ink=(topk[:,:k]==t.unsqueeze(1)).any(1)
            hits[k]+=int(ink.sum().item())
            cap[k]+=(tgt_p*ink.double()).sum().item()
    return {f"captured_gmv@{k}":cap[k]/N for k in Ks} | {f"hit@{k}":hits[k]/N for k in Ks} | {"avg_rec_price":rec_price_sum/N,"N":N}

def train_one(name, data, items, seed, device, epochs=30, patience=4, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    meta=json.load(open(os.path.join(data,"meta.json")))
    cfg=dict(V=meta["V"],d=128,maxlen=meta["maxlen"],dropout=0.2,K=4)
    base_flags=dict(decouple=True,temperature=True,per_axis_T=True,ou=False,gnn=True,varw=True,readout=True,exploit=True,
                    lam_ou=1e-3,lam_phi=1e-4,shrink_bias=0.0,temp_mode="learned",exploit_mode="gated")
    backbone="transformer"; mn="CMPAL"
    if name=="CMPAL_full": pass
    elif name.startswith("CMPAL"): pass
    else: mn=name
    cfg["flags"]=base_flags; cfg["backbone"]=backbone; cfg["n_users"]=int(meta.get("n_users",1))
    model=build_model(mn,cfg,items).to(device); is_cmpal=(mn=="CMPAL")
    tr=load_split(data,"train"); va=load_split(data,"val"); te=load_split(data,"test")
    if not getattr(model,"trainable",True):
        return model,te,is_cmpal
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    H,Hl,T,U,C=tr; Nn=H.size(0)
    res=device!="cpu" and Nn*H.size(1)<250_000_000
    if res: H=H.to(device);Hl=Hl.to(device);T=T.to(device);U=U.to(device);C=C.to(device)
    best=-1; bs_state=None; bad=0
    for ep in range(epochs):
        model.train(); perm=torch.randperm(Nn,device=H.device)
        for i in range(0,Nn,2048):
            b=perm[i:i+2048]; h=H[b].to(device); hl=Hl[b].to(device); t=T[b].to(device)
            opt.zero_grad()
            if is_cmpal:
                lg,aux=model(h,hl,uid=U[b].to(device),ctx=C[b].to(device),return_aux=True); loss=F.cross_entropy(lg,t)+aux
            else:
                lg=model(h,hl); loss=F.cross_entropy(lg,t)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
        sched.step()
        vh,vl,vt,vu,vc=va
        with torch.no_grad():
            sc=0.0; n=0
            for i in range(0,vh.size(0),4096):
                h=vh[i:i+4096].to(device); hl=vl[i:i+4096].to(device); t=vt[i:i+4096].to(device)
                lg=model(h,hl,uid=vu[i:i+4096].to(device),ctx=vc[i:i+4096].to(device)) if is_cmpal else model(h,hl)
                lg=torch.nan_to_num(lg,nan=NEG)
                rank=(lg>lg.gather(1,t.unsqueeze(1))).sum(1).float()+1
                sc+=(1/torch.log2(rank+1)*(rank<=10)).sum().item(); n+=t.size(0)
            score=sc/n
        if score>best: best=score; bs_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=patience: break
    if bs_state: model.load_state_dict(bs_state)
    return model,te,is_cmpal

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True); ap.add_argument("--axis",required=True)
    ap.add_argument("--out",required=True); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--models",default="POP,RepeatLast,GRU4Rec,Caser,NARM,STAMP,SASRec,BERT4Rec,SRGNN,BlackBoxSSM,CMPAL_full")
    args=ap.parse_args()
    device="cuda" if torch.cuda.is_available() else "cpu"
    items=load_items(args.data); price,med=price_vector(items,args.axis)
    print(f"[econ] price vector: V={len(price)} median={med:.2f} mean={price[1:].mean():.2f}",flush=True)
    out={}
    for name in args.models.split(","):
        t0=time.time(); model,te,is_cmpal=train_one(name,args.data,items,args.seed,device)
        e=econ_eval(model,te,price,device,is_cmpal); out[name]=e
        print(f"[{name}] cap@1={e['captured_gmv@1']:.3f} cap@5={e['captured_gmv@5']:.3f} hit@1={e['hit@1']:.4f} recPrice={e['avg_rec_price']:.2f} ({time.time()-t0:.0f}s)",flush=True)
        json.dump(out,open(args.out,"w"),ensure_ascii=False,indent=2)
    json.dump(out,open(args.out,"w"),ensure_ascii=False,indent=2); print("ECON_DONE "+args.out,flush=True)
if __name__=="__main__": main()
