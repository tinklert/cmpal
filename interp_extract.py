# -*- coding: utf-8 -*-
"""Task 5 (interpretability): load a saved CMPAL_full checkpoint and extract:
  (a) design<->result match: axis-anchor grounding (cate/price decodable from learned axes),
      temperature<->behavior (hot axis => more exploration), gate<->repeat.
  (b) what consumer factors drive recs: per-axis temperature, reliability omega, energy attribution
      (category / price / identity), by user segment.
  (c) case studies for qualitative explanation.
Dumps interp_<seller>.json (scalars+cases) and interp_arrays_<seller>.npz (for plotting)."""
import os, json, argparse, math
import numpy as np, torch, torch.nn.functional as F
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

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True); ap.add_argument("--ckpt",required=True)
    ap.add_argument("--axis",default=""); ap.add_argument("--out",required=True); ap.add_argument("--arr",required=True)
    ap.add_argument("--seller",default="")
    args=ap.parse_args()
    device="cuda" if torch.cuda.is_available() else "cpu"
    items=load_items(args.data); ck=torch.load(args.ckpt,map_location=device,weights_only=False)
    cfg=ck["cfg"]; meta=json.load(open(os.path.join(args.data,"meta.json")))
    model=build_model("CMPAL",cfg,items).to(device); model.load_state_dict(ck["state_dict"]); model.eval()
    K=model.K; V=model.V
    names=[str(x) for x in items["item_name"]]; cate=items["cate_id"].astype(int); price=items["price_bucket"].astype(int)
    AXN=["品类(category)","价位(price)"]+[f"身份{i}(identity)" for i in range(K-2)]

    te=load_split(args.data,"test"); hist,hlen,tgt,uid,ctx=te; N=hist.size(0)
    cate_t=torch.tensor(cate,device=device); price_t=torch.tensor(price,device=device)

    # accumulators
    T_sum=np.zeros(K); T_sq=np.zeros(K); gate_sum=np.zeros(K); om_sum=np.zeros(K)
    attr_top1=np.zeros(K); attr_tgt=np.zeros(K)
    meanT_list=[]; T0_list=[]; T1_list=[]; cat_nov=[]; price_nov=[]; explore_flag=[]; repeat_flag=[]; hlen_list=[]
    dom_axis_top1=np.zeros(K, dtype=np.int64)
    bs=4096
    for i in range(0,N,bs):
        h=hist[i:i+bs].to(device); hl=hlen[i:i+bs].to(device); t=tgt[i:i+bs].to(device)
        u=uid[i:i+bs].to(device); c=ctx[i:i+bs].to(device)
        ex=model.explain(h,hl,uid=u,ctx=c)
        T=ex["T"]; om=ex["omega"]; gate=ex["gate"]; asc=ex["axis_score"]; energy=ex["energy"]
        B=h.size(0)
        T_sum+=T.sum(0).double().cpu().numpy(); T_sq+=(T**2).sum(0).double().cpu().numpy()
        gate_sum+=gate.sum(0).double().cpu().numpy(); om_sum+=om.sum(0).double().cpu().numpy()
        top1=energy.argmax(1)                                            # [B]
        ar=torch.arange(B,device=device)
        a_top1=asc[ar,top1]                                              # [B,K] axis contribution to recommended item
        a_tgt=asc[ar,t]                                                  # [B,K] axis contribution to true next item
        # attribution fraction by |contribution|
        f1=a_top1.abs()/a_top1.abs().sum(1,keepdim=True).clamp(min=1e-9)
        ft=a_tgt.abs()/a_tgt.abs().sum(1,keepdim=True).clamp(min=1e-9)
        attr_top1+=f1.sum(0).double().cpu().numpy(); attr_tgt+=ft.sum(0).double().cpu().numpy()
        dom=f1.argmax(1)
        for k in range(K): dom_axis_top1[k]+=int((dom==k).sum().item())
        # behavior signals
        in_hist=(h==t.unsqueeze(1)).any(1)                              # repeat
        hcat=cate_t[h]; tcat=cate_t[t]; catnew=~((hcat==tcat.unsqueeze(1))&(h>0)).any(1)
        hpr=price_t[h]; tpr=price_t[t]; prnew=~((hpr==tpr.unsqueeze(1))&(h>0)).any(1)
        meanT_list.append(T.mean(1).cpu().numpy()); T0_list.append(T[:,0].cpu().numpy()); T1_list.append(T[:,1].cpu().numpy())
        explore_flag.append((~in_hist).cpu().numpy().astype(np.float32)); repeat_flag.append(in_hist.cpu().numpy().astype(np.float32))
        cat_nov.append(catnew.cpu().numpy().astype(np.float32)); price_nov.append(prnew.cpu().numpy().astype(np.float32))
        hlen_list.append(hl.cpu().numpy())
    meanT=np.concatenate(meanT_list); T0=np.concatenate(T0_list); T1=np.concatenate(T1_list)
    explore_flag=np.concatenate(explore_flag); repeat_flag=np.concatenate(repeat_flag)
    cat_nov=np.concatenate(cat_nov); price_nov=np.concatenate(price_nov); hlens=np.concatenate(hlen_list)
    def corr(a,b):
        a=np.asarray(a,float); b=np.asarray(b,float)
        if a.std()<1e-9 or b.std()<1e-9: return 0.0
        return float(np.corrcoef(a,b)[0,1])
    T_mean=(T_sum/N).tolist(); T_std=np.sqrt(np.maximum(T_sq/N-(T_sum/N)**2,0)).tolist()

    # (a) anchor grounding: can learned axis embeddings decode true category / price?
    with torch.no_grad():
        psi=model.item_axis()  # [V+1,K,db]
        ground={}
        if hasattr(model,"cate_clf"):
            pred=model.cate_clf(psi[1:,0,:]).argmax(1).cpu().numpy(); ground["axis0_cate_acc"]=float((pred==cate[1:]).mean())
        if hasattr(model,"price_clf"):
            pred=model.price_clf(psi[1:,1,:]).argmax(1).cpu().numpy(); ground["axis1_price_acc"]=float((pred==price[1:]).mean())
        # control: can category be decoded from the PRICE axis (should be lower) -> shows axis specialization
        if hasattr(model,"cate_clf"):
            try: ground["axis1_to_cate_acc"]=float((model.cate_clf(psi[1:,1,:]).argmax(1).cpu().numpy()==cate[1:]).mean())
            except Exception: pass

    # by history-length bucket: mean per-axis T
    buckets=[(2,4),(5,9),(10,10**9)]; bT={}
    # recompute per-axis T by bucket needs per-instance T; store T0,T1,meanT already; for all axes store meanT only by bucket + T0,T1
    for lo,hi in buckets:
        sel=(hlens>=lo)&(hlens<=hi); key=f"{lo}-{hi if hi<10**9 else 'inf'}"
        if sel.any():
            bT[key]={"n":int(sel.sum()),"T_cat":float(T0[sel].mean()),"T_price":float(T1[sel].mean()),
                     "meanT":float(meanT[sel].mean()),"explore_rate":float(explore_flag[sel].mean())}

    out={
      "seller":args.seller,"N":int(N),"K":int(K),"axis_names":AXN,
      "T_mean_per_axis":T_mean,"T_std_per_axis":T_std,
      "omega_mean_per_axis":(om_sum/N).tolist(),"gate_mean_per_axis":(gate_sum/N).tolist(),
      "attr_top1_per_axis":(attr_top1/N).tolist(),"attr_tgt_per_axis":(attr_tgt/N).tolist(),
      "dom_axis_top1_frac":(dom_axis_top1/N).tolist(),
      "anchor_grounding":ground,
      "design_match":{
        "corr_meanT_explore":corr(meanT,explore_flag),
        "corr_Tcat_categoryNovelty":corr(T0,cat_nov),
        "corr_Tprice_priceNovelty":corr(T1,price_nov),
        "corr_gate_repeat":corr((gate_sum*0+0),repeat_flag) if False else None,
        "explore_rate_overall":float(explore_flag.mean()),
        "Tcat_explorers_vs_repeaters":[float(T0[explore_flag==1].mean()),float(T0[explore_flag==0].mean())],
        "meanT_explorers_vs_repeaters":[float(meanT[explore_flag==1].mean()),float(meanT[explore_flag==0].mean())],
      },
      "by_hlen_bucket":bT,
    }
    # case studies: pick varied instances
    cases=[]
    order=np.argsort(hlens)
    picks=[order[int(0.15*N)],order[int(0.5*N)],order[int(0.85*N)],order[int(0.97*N)]]
    # also one explorer and one repeater among medium-history
    med=np.where((hlens>=5)&(hlens<=9))[0]
    if len(med):
        e=med[np.argmax(explore_flag[med])] if explore_flag[med].any() else med[0]
        r=med[np.argmax(repeat_flag[med])] if repeat_flag[med].any() else med[0]
        picks+= [e,r]
    seen=set()
    with torch.no_grad():
        for pi in picks:
            pi=int(pi)
            if pi in seen: continue
            seen.add(pi)
            h=hist[pi:pi+1].to(device); hl=hlen[pi:pi+1].to(device); t=int(tgt[pi].item())
            ex=model.explain(h,hl,uid=uid[pi:pi+1].to(device),ctx=ctx[pi:pi+1].to(device))
            energy=ex["energy"][0]; top5=torch.topk(energy,5).indices.cpu().numpy().tolist()
            Tk=ex["T"][0].cpu().numpy().tolist(); asc=ex["axis_score"][0]
            histn=[names[int(x)] for x in hist[pi].cpu().numpy() if int(x)>0][-8:]
            attr=asc[top5[0]].abs(); attr=(attr/attr.sum().clamp(min=1e-9)).cpu().numpy().tolist()
            cases.append({"idx":pi,"hlen":int(hlen[pi].item()),"history":histn,
                          "true_next":names[t],"top5_rec":[names[i] for i in top5],
                          "hit@5":t in top5,"T_per_axis":[round(x,3) for x in Tk],
                          "rec_axis_attribution":[round(x,3) for x in attr],
                          "dominant_axis":AXN[int(np.argmax(attr))]})
    out["cases"]=cases
    json.dump(out,open(args.out,"w"),ensure_ascii=False,indent=2)
    np.savez(args.arr,T0=T0,T1=T1,meanT=meanT,explore_flag=explore_flag,repeat_flag=repeat_flag,
             cat_nov=cat_nov,price_nov=price_nov,hlens=hlens,
             T_mean=np.array(T_mean),omega=np.array(out["omega_mean_per_axis"]),
             gate=np.array(out["gate_mean_per_axis"]),attr_top1=np.array(out["attr_top1_per_axis"]))
    print("INTERP_DONE "+args.out,flush=True)
    print(json.dumps({k:out[k] for k in ["T_mean_per_axis","omega_mean_per_axis","gate_mean_per_axis","attr_top1_per_axis","anchor_grounding","design_match"]},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
