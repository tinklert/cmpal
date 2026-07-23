# -*- coding: utf-8 -*-
"""Stage-B step 1: LoRA-SFT qwen15b on recommendation+reasoning dialogs -> pi_ref.
pi_ref is both the DPO init and the KL anchor (framework §5)."""
import os, json, argparse, random, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

SYS = "你是连锁茶饮/快餐门店的点单推荐助手。根据顾客需求和候选商品，推荐合适的商品并简要说明理由（口味/糖度/价位）。"

def build_examples(path, sellers):
    recs = [json.loads(l) for l in open(path)]
    ex = []
    for r in recs:
        if sellers and r["seller_id"] not in sellers: continue
        fa = [t for t in r["dialog"] if t.get("role") == "assistant" and t.get("content")]
        if not fa: continue
        target = fa[-1]["content"]
        persona = r.get("user_persona", "")
        # first user utterance as the explicit request
        firstu = next((t["content"] for t in r["dialog"] if t.get("role") == "user" and t.get("content")), "")
        cands = "、".join(r.get("candidate_skus", []))
        user = f"顾客画像：{persona}\n顾客说：{firstu}\n候选商品：{cands}\n请推荐并说明理由。"
        ex.append((user, target))
    return ex

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/root/autodl-tmp/qwen15b")
    ap.add_argument("--data", default="/root/autodl-tmp/ConvGenRec/data_v6/dialog_sft.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/cmpal_run/stage_b/sft_adapter")
    ap.add_argument("--sellers", default="217930,211302")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16).to(dev)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    sellers = set(args.sellers.split(",")) if args.sellers else None
    ex = build_examples(args.data, sellers)
    print(f"SFT examples: {len(ex)}", flush=True)

    def encode(user, target):
        msgs = [{"role":"system","content":SYS},{"role":"user","content":user}]
        prompt_text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        full_text = tok.apply_chat_template(msgs+[{"role":"assistant","content":target}], add_generation_prompt=False, tokenize=False)
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
        labels = [-100]*len(prompt_ids) + full_ids[len(prompt_ids):]
        return full_ids, labels

    data = [encode(u,t) for u,t in ex]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    for epoch in range(args.epochs):
        random.shuffle(data); tot=0.0; nb=0
        for i in range(0, len(data), args.bs):
            batch = data[i:i+args.bs]
            maxlen = max(len(x[0]) for x in batch)
            input_ids = torch.full((len(batch),maxlen), tok.pad_token_id, dtype=torch.long)
            labels = torch.full((len(batch),maxlen), -100, dtype=torch.long)
            attn = torch.zeros((len(batch),maxlen), dtype=torch.long)
            for j,(ids,lab) in enumerate(batch):
                input_ids[j,:len(ids)]=torch.tensor(ids); labels[j,:len(lab)]=torch.tensor(lab); attn[j,:len(ids)]=1
            out = model(input_ids=input_ids.to(dev), attention_mask=attn.to(dev), labels=labels.to(dev))
            out.loss.backward(); opt.step(); opt.zero_grad()
            tot+=out.loss.item(); nb+=1
        print(f"epoch {epoch+1} loss={tot/nb:.4f}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out); tok.save_pretrained(args.out)
    print("SFT_SAVED", args.out, flush=True)

if __name__ == "__main__":
    main()
