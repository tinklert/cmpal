# -*- coding: utf-8 -*-
"""Stage-B step 5: evaluate an aligned policy (framework §6).
  命题2: per-context fit policy-induced category choice dist to Gibbs -> T_pi; correlate T_pi vs Stage-A T_cat + GoF.
  next-order hit@1: greedy rec == real s_{t+1}.
  win-rate: game-reward(this policy greedy) vs reward(ref=SFT greedy).
  temperature-conditioned behavior: rec novelty vs Stage-A T_cat correlation.
Outputs JSON. Run with --adapter <sft|dpo|...> --tag <name>."""
import os, json, argparse, re, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from scipy.stats import pearsonr

SYS = "你是连锁茶饮/快餐门店的点单推荐助手。根据顾客需求和候选商品，推荐合适的商品并简要说明理由（口味/糖度/价位）。"

def fit_T(qcat, a_cat):
    """fit scalar T>0 minimizing KL(q || softmax(a/T)); return T, KL(GoF)."""
    best=(None,1e9)
    for T in np.geomspace(0.05, 20, 60):
        p = a_cat/T; p = p - p.max(); p = np.exp(p); p/=p.sum()
        kl = float((qcat*(np.log(qcat+1e-9)-np.log(p+1e-9))).sum())
        if kl<best[1]: best=(float(T),kl)
    return best

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base", default="/root/autodl-tmp/qwen15b")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--ref", default="/root/autodl-tmp/cmpal_run/stage_b/sft_adapter")
    ap.add_argument("--sb", default="/root/autodl-tmp/cmpal_run/stage_b")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n_eval", type=int, default=300)
    ap.add_argument("--M", type=int, default=12)
    ap.add_argument("--n_cand", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    args=ap.parse_args()
    rng=np.random.default_rng(args.seed); torch.manual_seed(args.seed); dev="cuda"

    ctx=np.load(os.path.join(args.sb,"sa_ctx_test_217930.npz"))
    meta=np.load(os.path.join(args.sb,"sa_meta_217930.npz"),allow_pickle=True)
    name=meta["item_name"]; cate=meta["cate_id"]; price=meta["price_bucket"]; pop=meta["pop"]
    V=int(meta["V"]); n_cate=int(meta["n_cate"]); logpop=np.log1p(pop); vmax=max(logpop[1:].max(),1.0)
    pop_order=np.argsort(-pop[1:])+1
    P=ctx["P"]; T=ctx["T"]; Pcat=ctx["Pcat"]; target=ctx["target"]; hlen=ctx["hlen"]; hist=ctx["hist"]
    n=min(args.n_eval,len(target)); sel=rng.choice(len(target),n,replace=False)

    tok=AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    tok.padding_side="left"
    def load(adapter):
        b=AutoModelForCausalLM.from_pretrained(args.base,dtype=torch.bfloat16).to(dev)
        m=PeftModel.from_pretrained(b,adapter).to(dev); m.eval(); return m
    pol=load(args.adapter); ref=load(args.ref)

    def verbalize(hi,cand):
        hitems=[name[i] for i in hi if i>0][-6:]; hs="、".join(hitems) if hitems else "新客（无历史）"
        lines=[f"{name[c]}（{['','一','二','三','四','五','六','七','八'][min(int(price[c]),8)]}档价位）" for c in cand]
        return f"顾客历史点过：{hs}。\n现在要再点一杯，候选商品：\n- "+"\n- ".join(lines)+"\n请从候选里推荐1款最合适的，并简要说明理由。"
    def prompt_of(text): return tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":text}],add_generation_prompt=True,tokenize=False)
    def parse_rec(reply,cand):
        for c in sorted(cand,key=lambda c:-len(name[c])):
            if name[c] in reply: return c
        return -1
    def reward(rec,ci,nuj):
        if rec<0: return -9.9
        pacc=float(np.log(max(P[ci][rec],1e-6)))
        nov=0.0 if rec in set(int(x) for x in hist[ci] if x>0) else 1.0
        val=float(logpop[rec]/vmax); incon=0.0 if rec>0 else 1.0
        return 1.0*pacc -1.0*abs(nov-nuj) +0.3*val -0.5*incon

    meanT=T[sel].mean(1); tlo,thi=np.percentile(meanT,5),np.percentile(meanT,95)
    def nu(tv): return float(np.clip((tv-tlo)/(thi-tlo+1e-6),0,1))

    cand_of={}
    for ci in sel:
        hs=set(int(x) for x in hist[ci] if x>0)
        cand=list(dict.fromkeys(list(hs)[:6]+list(pop_order[:args.n_cand])))[:args.n_cand]
        cand=[c for c in cand if 0<c<=V] or [int(pop_order[0])]; cand_of[ci]=cand

    @torch.no_grad()
    def gen(cis, do_sample, K=1):
        prompts=[prompt_of(verbalize(hist[ci],cand_of[ci])) for ci in cis]
        enc=tok(prompts,return_tensors="pt",padding=True).to(dev)
        reps=[[] for _ in cis]
        for k in range(K):
            out=pol.generate(**enc,do_sample=do_sample,temperature=(1.0 if do_sample else None),
                             top_p=(0.95 if do_sample else None),max_new_tokens=110,pad_token_id=tok.pad_token_id)
            for j,g in enumerate(out[:,enc["input_ids"].shape[1]:]): reps[j].append(tok.decode(g,skip_special_tokens=True))
        return reps
    @torch.no_grad()
    def gen_ref(cis):
        prompts=[prompt_of(verbalize(hist[ci],cand_of[ci])) for ci in cis]
        enc=tok(prompts,return_tensors="pt",padding=True).to(dev)
        out=ref.generate(**enc,do_sample=False,max_new_tokens=110,pad_token_id=tok.pad_token_id)
        return [tok.decode(g,skip_special_tokens=True) for g in out[:,enc["input_ids"].shape[1]:]]

    # greedy pass: hit@1, win-rate, novelty
    hit=0; win=0; nwin=0; novs=[]; Tcats=[]
    BS=24
    for i in range(0,n,BS):
        cis=sel[i:i+BS]
        g_pol=[r[0] for r in gen(cis,False,1)]; g_ref=gen_ref(cis)
        for j,ci in enumerate(cis):
            rp=parse_rec(g_pol[j],cand_of[ci]); rr=parse_rec(g_ref[j],cand_of[ci])
            if rp==int(target[ci]) and rp>0: hit+=1
            nuj=nu(float(T[ci].mean()))
            if rp>=0 and rr>=0:
                if reward(rp,ci,nuj)>reward(rr,ci,nuj): win+=1
                nwin+=1
            if rp>0:
                novs.append(0.0 if rp in set(int(x) for x in hist[ci] if x>0) else 1.0); Tcats.append(float(T[ci,0]))
        if i%(BS*8)==0: print(f"greedy {i}/{n} hit={hit} win={win}/{nwin}",flush=True)

    # 命题2: per-context sampled category dist -> fit T_pi
    Tpi=[]; Tsa=[]; gofs=[]; agree=[]
    for i in range(0,n,BS):
        cis=sel[i:i+BS]; reps=gen(cis,True,args.M)
        for j,ci in enumerate(cis):
            cats=[]
            for rep in reps[j]:
                rc=parse_rec(rep,cand_of[ci])
                if rc>0: cats.append(int(cate[rc]))
            if len(cats)<max(4,args.M//2): continue
            q=np.bincount(cats,minlength=n_cate).astype(float); q=(q+0.5); q/=q.sum()  # smoothed
            Tc=float(T[ci,0]); a_cat=Tc*np.log(Pcat[ci]+1e-9)                  # recover category affinity
            Tp,kl=fit_T(q,a_cat)
            Tpi.append(Tp); Tsa.append(Tc); gofs.append(kl)
            # agreement of policy choices with Stage-A Gibbs Pcat (JS-ish): 1 - 0.5*L1
            agree.append(1.0-0.5*float(np.abs(q-Pcat[ci]).sum()))
        if i%(BS*8)==0: print(f"prop2 {i}/{n} got={len(Tpi)}",flush=True)

    res={"tag":args.tag,"n_eval":n,"M":args.M,
         "hit@1":hit/n,"win_rate_vs_sft":(win/max(nwin,1)),"n_win":nwin,
         "novelty_T_corr":(float(pearsonr(Tcats,novs)[0]) if len(set(novs))>1 and len(novs)>5 else None),
         "prop2_n":len(Tpi),
         "prop2_Tpi_Tsa_pearson":(float(pearsonr(Tsa,Tpi)[0]) if len(Tpi)>5 else None),
         "prop2_Tpi_mean":float(np.mean(Tpi)) if Tpi else None,
         "prop2_Tsa_mean":float(np.mean(Tsa)) if Tsa else None,
         "prop2_gibbs_gof_meanKL":float(np.mean(gofs)) if gofs else None,
         "prop2_policy_SA_agreement":float(np.mean(agree)) if agree else None}
    os.makedirs(os.path.join(args.sb,"eval"),exist_ok=True)
    json.dump(res,open(os.path.join(args.sb,"eval",f"eval_{args.tag}.json"),"w"),ensure_ascii=False,indent=2)
    print("EVAL_DONE",json.dumps(res,ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
