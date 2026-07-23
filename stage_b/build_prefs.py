# -*- coding: utf-8 -*-
"""Stage-B step 3: offline preference-pair construction (framework §5), strictly <=t*.
For each frozen context: verbalize -> sample K replies from pi_ref -> parse rec SKU ->
game reward r = w1 logP_accept + w2 ExploreMatch + w3 Value - w4 ReasonIncon -> best>worst pair.
Also emits the real s_{t+1} as a grounded anchor positive (chosen) vs pi_ref's worst (rejected)."""
import os, json, argparse, re, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

SYS = "你是连锁茶饮/快餐门店的点单推荐助手。根据顾客需求和候选商品，推荐合适的商品并简要说明理由（口味/糖度/价位）。"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/root/autodl-tmp/qwen15b")
    ap.add_argument("--adapter", default="/root/autodl-tmp/cmpal_run/stage_b/sft_adapter")
    ap.add_argument("--sb", default="/root/autodl-tmp/cmpal_run/stage_b")
    ap.add_argument("--n_ctx", type=int, default=1500)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--n_cand", type=int, default=18)
    ap.add_argument("--w", default="1.0,1.0,0.3,0.5")  # w1 P_accept, w2 ExploreMatch, w3 Value, w4 ReasonIncon
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/root/autodl-tmp/cmpal_run/stage_b/prefs_217930.jsonl")
    args = ap.parse_args()
    w1,w2,w3,w4 = [float(x) for x in args.w.split(",")]
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    dev="cuda"

    ctx = np.load(os.path.join(args.sb,"sa_ctx_train_217930.npz"))
    meta = np.load(os.path.join(args.sb,"sa_meta_217930.npz"),allow_pickle=True)
    name = meta["item_name"]; cate = meta["cate_id"]; price = meta["price_bucket"]; pop = meta["pop"]
    V = int(meta["V"]); n_cate=int(meta["n_cate"])
    logpop = np.log1p(pop); vmax = logpop[1:].max() if logpop[1:].max()>0 else 1.0
    # popular set for candidate pool
    pop_order = np.argsort(-pop[1:])+1

    P=ctx["P"]; T=ctx["T"]; target=ctx["target"]; hlen=ctx["hlen"]; hist=ctx["hist"]
    n=min(args.n_ctx, len(target)); sel=rng.choice(len(target), n, replace=False)
    # nu(T): monotone in mean per-axis temperature, normalized across selected contexts
    meanT = T[sel].mean(1); tlo,thi = np.percentile(meanT,5), np.percentile(meanT,95)
    def nu(tv): return float(np.clip((tv-tlo)/(thi-tlo+1e-6),0,1))

    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    tok.padding_side="left"
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).to(dev)
    model = PeftModel.from_pretrained(base, args.adapter).to(dev); model.eval()

    def verbalize(hi, cand_ids):
        hitems=[name[i] for i in hi if i>0][-6:]
        hist_s = "、".join(hitems) if hitems else "新客（无历史）"
        lines=[f"{name[c]}（{['','一','二','三','四','五','六','七','八'][min(int(price[c]),8)]}档价位）" for c in cand_ids]
        return (f"顾客历史点过：{hist_s}。\n现在要再点一杯，候选商品：\n- " + "\n- ".join(lines) +
                "\n请从候选里推荐1款最合适的，并简要说明理由。")

    def build_prompt(text):
        return tok.apply_chat_template([{"role":"system","content":SYS},{"role":"user","content":text}],
                                       add_generation_prompt=True, tokenize=False)

    # match recommended sku id from a reply (first candidate name appearing)
    def parse_rec(reply, cand_ids):
        for c in sorted(cand_ids, key=lambda c:-len(name[c])):
            if name[c] in reply: return c
        return -1

    fout=open(args.out,"w"); npairs=0
    BS=24
    for bs in range(0, n, BS):
        idxs=sel[bs:bs+BS]
        prompts=[]; cand_lists=[]; metas=[]
        for ci in idxs:
            hi=hist[ci]
            histset=set(int(x) for x in hi if x>0)
            cand=list(dict.fromkeys(list(histset)[:6] + list(pop_order[:args.n_cand])))[:args.n_cand]
            if int(target[ci]) not in cand and len(cand)>0: cand[-1]=int(target[ci])  # ensure real s_{t+1} in pool
            cand=[c for c in cand if 0<c<=V] or [int(pop_order[0])]
            prompts.append(build_prompt(verbalize(hi,cand))); cand_lists.append(cand); metas.append(ci)
        # K samples each
        enc=tok(prompts, return_tensors="pt", padding=True).to(dev)
        all_reps=[[] for _ in prompts]
        with torch.no_grad():
            for k in range(args.K):
                out=model.generate(**enc, do_sample=True, temperature=1.0, top_p=0.95,
                                   max_new_tokens=120, pad_token_id=tok.pad_token_id)
                gen=out[:,enc["input_ids"].shape[1]:]
                for j,g in enumerate(gen):
                    all_reps[j].append(tok.decode(g, skip_special_tokens=True))
        for j,ci in enumerate(metas):
            cand=cand_lists[j]; Pj=P[ci]; Tj=float(T[ci].mean()); nuj=nu(Tj)
            scored=[]
            for rep in all_reps[j]:
                rec=parse_rec(rep,cand)
                if rec<0:
                    scored.append((-9.9, rep, -1)); continue
                pacc=float(np.log(max(Pj[rec],1e-6)))
                novelty=0.0 if rec in set(int(x) for x in hist[ci] if x>0) else 1.0
                explore=-abs(novelty-nuj)
                value=float(logpop[rec]/vmax)
                incon=0.0 if rec in cand else 1.0
                r=w1*pacc + w2*explore + w3*value - w4*incon
                scored.append((r,rep,rec))
            scored.sort(key=lambda x:-x[0])
            best,worst=scored[0],scored[-1]
            promptj=verbalize(hist[ci],cand)
            chat=[{"role":"system","content":SYS},{"role":"user","content":promptj}]
            if best[0]-worst[0] > 0.05 and best[2]>=0:
                fout.write(json.dumps({"prompt_messages":chat,"chosen":best[1],"rejected":worst[1],
                                       "r_chosen":best[0],"r_rejected":worst[0],"meanT":Tj},ensure_ascii=False)+"\n")
                npairs+=1
            # grounded anchor: real s_{t+1} as a synthesized chosen vs pi_ref worst
            tgt=int(target[ci])
            if 0<tgt<=V and worst[2]>=0 and tgt!=worst[2]:
                anchor=f"推荐你试试「{name[tgt]}」，符合你的口味习惯。"
                fout.write(json.dumps({"prompt_messages":chat,"chosen":anchor,"rejected":worst[1],
                                       "r_chosen":99.0,"r_rejected":worst[0],"meanT":Tj,"anchor":True},ensure_ascii=False)+"\n")
                npairs+=1
        if bs % (BS*10)==0: print(f"ctx {bs}/{n} pairs={npairs}",flush=True)
    fout.close(); print(f"PREFS_DONE n_pairs={npairs} -> {args.out}",flush=True)

if __name__=="__main__":
    main()
