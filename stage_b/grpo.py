# -*- coding: utf-8 -*-
"""Stage-B ablation (framework §8e): online GRPO with the same game reward, to show that
online sampling drifts off the <=t* distribution (vs offline DPO). init/KL anchor = pi_sft."""
import os, json, argparse, numpy as np, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig
from trl import GRPOConfig, GRPOTrainer

SYS = "你是连锁茶饮/快餐门店的点单推荐助手。根据顾客需求和候选商品，推荐合适的商品并简要说明理由（口味/糖度/价位）。"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base", default="/root/autodl-tmp/qwen15b")
    ap.add_argument("--sft", default="/root/autodl-tmp/cmpal_run/stage_b/sft_adapter")
    ap.add_argument("--sb", default="/root/autodl-tmp/cmpal_run/stage_b")
    ap.add_argument("--out", default="/root/autodl-tmp/cmpal_run/stage_b/grpo_adapter")
    ap.add_argument("--n_ctx", type=int, default=800)
    ap.add_argument("--n_cand", type=int, default=18)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args=ap.parse_args()
    rng=np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    ctx=np.load(os.path.join(args.sb,"sa_ctx_train_217930.npz"))
    meta=np.load(os.path.join(args.sb,"sa_meta_217930.npz"),allow_pickle=True)
    name=meta["item_name"]; price=meta["price_bucket"]; pop=meta["pop"]; V=int(meta["V"])
    logpop=np.log1p(pop); vmax=max(logpop[1:].max(),1.0); pop_order=np.argsort(-pop[1:])+1
    P=ctx["P"]; T=ctx["T"]; hist=ctx["hist"]
    n=min(args.n_ctx,len(T)); sel=rng.choice(len(T),n,replace=False)
    meanT=T[sel].mean(1); tlo,thi=np.percentile(meanT,5),np.percentile(meanT,95)
    nu=lambda tv: float(np.clip((tv-tlo)/(thi-tlo+1e-6),0,1))
    cand_of={}; promptmsg={}
    def verbalize(hi,cand):
        hitems=[name[i] for i in hi if i>0][-6:]; hs="、".join(hitems) if hitems else "新客（无历史）"
        lines=[f"{name[c]}（{['','一','二','三','四','五','六','七','八'][min(int(price[c]),8)]}档价位）" for c in cand]
        return f"顾客历史点过：{hs}。\n现在要再点一杯，候选商品：\n- "+"\n- ".join(lines)+"\n请从候选里推荐1款最合适的，并简要说明理由。"
    rows=[]
    for ci in sel:
        hs=set(int(x) for x in hist[ci] if x>0)
        cand=list(dict.fromkeys(list(hs)[:6]+list(pop_order[:args.n_cand])))[:args.n_cand]
        cand=[c for c in cand if 0<c<=V] or [int(pop_order[0])]; cand_of[int(ci)]=cand
        msgs=[{"role":"system","content":SYS},{"role":"user","content":verbalize(hist[ci],cand)}]
        rows.append({"prompt":msgs,"ctx_idx":int(ci)})
    ds=Dataset.from_list(rows)

    def parse_rec(reply,cand):
        for c in sorted(cand,key=lambda c:-len(name[c])):
            if name[c] in reply: return c
        return -1
    def reward_fn(completions, ctx_idx, **kw):
        out=[]
        for comp,ci in zip(completions,ctx_idx):
            text=comp[-1]["content"] if isinstance(comp,list) else comp
            cand=cand_of[int(ci)]; rec=parse_rec(text,cand)
            if rec<0: out.append(-9.9); continue
            pacc=float(np.log(max(P[ci][rec],1e-6)))
            nov=0.0 if rec in set(int(x) for x in hist[ci] if x>0) else 1.0
            r=1.0*pacc -1.0*abs(nov-nu(float(T[ci].mean()))) +0.3*float(logpop[rec]/vmax)
            out.append(float(r))
        return out

    tok=AutoTokenizer.from_pretrained(args.sft)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    base=AutoModelForCausalLM.from_pretrained(args.base,dtype=torch.bfloat16)
    pi_sft=PeftModel.from_pretrained(base,args.sft).merge_and_unload()
    lcfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,bias="none",task_type="CAUSAL_LM",
                    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    cfg=GRPOConfig(output_dir=args.out, learning_rate=5e-5, num_generations=4,
                   per_device_train_batch_size=4, gradient_accumulation_steps=2,
                   max_completion_length=110, temperature=1.0,
                   beta=0.04, max_steps=args.steps, logging_steps=20, save_strategy="no",
                   bf16=True, seed=args.seed, gradient_checkpointing=True, report_to=[])
    tr=GRPOTrainer(model=pi_sft,args=cfg,train_dataset=ds,reward_funcs=reward_fn,
                   processing_class=tok,peft_config=lcfg)
    tr.train(); tr.save_model(args.out); tok.save_pretrained(args.out)
    print("GRPO_SAVED",args.out,flush=True)

if __name__=="__main__":
    main()
