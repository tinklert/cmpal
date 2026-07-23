import json, torch, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
BASE="/root/autodl-tmp/qwen15b"; ADP="/root/autodl-tmp/m1/sft_adapter"
tok=AutoTokenizer.from_pretrained(ADP, trust_remote_code=True)  # adapter dir has tokenizer w/ special tokens
m=AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, trust_remote_code=True)
m.resize_token_embeddings(len(tok))
m=PeftModel.from_pretrained(m, ADP).cuda().eval()
print("loaded piref; vocab=",len(tok))
prompts=[json.loads(l)["prompt"] for l in open("/root/autodl-tmp/m1/sft_data/test.jsonl")][:2]
for i,p in enumerate(prompts):
    ids=tok(p, return_tensors="pt").to("cuda")
    t0=time.time()
    with torch.no_grad():
        out=m.generate(**ids, max_new_tokens=120, do_sample=True, temperature=0.8, top_p=0.9, pad_token_id=tok.pad_token_id)
    gen=tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=False)
    print(f"\n===== sample {i} ({time.time()-t0:.1f}s) =====\nPROMPT_TAIL:", p[-160:])
    print("GEN:", gen[:400])
