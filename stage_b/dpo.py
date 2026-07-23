# -*- coding: utf-8 -*-
"""Stage-B step 4: DPO on frozen offline preference pairs (framework §5).
init = pi_sft (merged), KL anchor = pi_sft, fixed pairs (no online sampling) -> offline-safe."""
import os, json, argparse, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig
from trl import DPOConfig, DPOTrainer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/root/autodl-tmp/qwen15b")
    ap.add_argument("--sft", default="/root/autodl-tmp/cmpal_run/stage_b/sft_adapter")
    ap.add_argument("--prefs", default="/root/autodl-tmp/cmpal_run/stage_b/prefs_217930.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/cmpal_run/stage_b/dpo_adapter")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev="cuda"
    tok = AutoTokenizer.from_pretrained(args.sft)
    if tok.pad_token is None: tok.pad_token=tok.eos_token

    # merge SFT into base -> pi_sft (init + KL anchor)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    pi_sft = PeftModel.from_pretrained(base, args.sft).merge_and_unload()

    rows=[json.loads(l) for l in open(args.prefs)]
    def to_conv(r):
        return {"prompt": r["prompt_messages"],
                "chosen": [{"role":"assistant","content":r["chosen"]}],
                "rejected": [{"role":"assistant","content":r["rejected"]}]}
    ds = Dataset.from_list([to_conv(r) for r in rows])
    print(f"DPO pairs: {len(ds)}", flush=True)

    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    cfg = DPOConfig(output_dir=args.out, beta=args.beta, learning_rate=args.lr,
                    num_train_epochs=args.epochs, per_device_train_batch_size=args.bs,
                    gradient_accumulation_steps=4, max_length=768,
                    logging_steps=20, save_strategy="no", bf16=True, seed=args.seed,
                    gradient_checkpointing=True, report_to=[])
    trainer = DPOTrainer(model=pi_sft, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lcfg)
    trainer.train()
    trainer.save_model(args.out); tok.save_pretrained(args.out)
    print("DPO_SAVED", args.out, flush=True)

if __name__=="__main__":
    main()
