"""
profile_models.py — Per-model size, token counts and FLOPs (analytical); no GPU needed.
  params      : exact count from the model config (weights are not downloaded)
  inference   : FLOPs per story ~= 2 * N * (prompt tokens + generated tokens)        [forward pass]
  training    : FLOPs ~= 6 * N * training tokens * epochs  (forward + activation backward + gradient-checkpoint recompute)
Token counts use each model's own tokenizer and chat template, the exact prompts of prompts/templates.py and the
saved outputs in outputs/.

Usage example:
    python analysis/profile_models.py      -> results/model_profile.csv"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import glob, json, pandas as pd, numpy as np
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from accelerate import init_empty_weights
from models.llm import MODELS
from prompts.templates import build_prompt, chat
D = "data"
gold = pd.read_csv(f"{D}/gold_test_set.csv"); tr = pd.read_csv(f"{D}/train.csv")
tr = tr[tr.user_story.str.split().str.len() <= 200]
fewshot = json.load(open(f"{D}/fewshot_examples.json")); ret = json.load(open(f"{D}/retrieved_examples.json"))
trn = pd.read_csv(f"{D}/train.csv").set_index("id")
costs = [json.loads(l) for f in glob.glob("outputs/**/costs.jsonl", recursive=True) for l in open(f)]
costs = pd.DataFrame(costs).drop_duplicates(["model", "strategy"], keep="last")
rows = []
for name, mid in MODELS.items():
    try:
        cfg = AutoConfig.from_pretrained(mid)
        with init_empty_weights():
            mdl = AutoModelForCausalLM.from_config(cfg)
        N = sum(p.numel() for p in mdl.parameters()); del mdl
        tok = AutoTokenizer.from_pretrained(mid)
    except Exception as e:
        print("skip", name, e); continue
    ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
    inp = {}
    for st in ["z0", "f5", "r5", "z1"]:
        ps = []
        for sid, u in zip(gold.id, gold.user_story):
            ex = [{"user_story": trn.at[j, "user_story"], "system_requirement": trn.at[j, "system_requirement"]} for j in ret[str(sid)][:5]] if st == "r5" else fewshot
            ps.append(ntok(chat(tok, build_prompt(u, st, ex))))
        inp[st] = float(np.mean(ps))
    preds = pd.concat([pd.read_csv(f) for f in glob.glob(f"outputs/**/preds_{name}_*_gold.csv", recursive=True)], ignore_index=True)
    out_tok = preds.groupby("strategy").raw_output.apply(lambda s: float(np.mean([ntok(str(x)) for x in s])))
    train_tok = int(sum(ntok(chat(tok, build_prompt(u, "qlora"), r)) for u, r in zip(tr.user_story, tr.system_requirement)))
    c = costs[costs.model == name].set_index("strategy")
    for st, tag in [("z0", "Z0"), ("f5", "F5"), ("r5", "R5"), ("z1", "Z1-full")]:
        o = out_tok.get(tag, np.nan)
        rows.append(dict(model=name, params_B=round(N / 1e9, 3), strategy=tag, prompt_tokens=round(inp[st], 1), output_tokens=round(o, 1),
                         GFLOPs_per_story=round(2 * N * (inp[st] + o) / 1e9, 1),
                         latency_s=c.at[tag, "latency_s_per_story_gold"] if tag in c.index else np.nan))
    for size, frac in [("500", 500 / 1736), ("1000", 1000 / 1736), ("full", 1.0)]:
        tag = f"N1-{size}"; ep = c.at[tag, "epochs_run"] if tag in c.index and "epochs_run" in c else np.nan
        o = out_tok.get(tag, np.nan); T = train_tok * frac
        rows.append(dict(model=name, params_B=round(N / 1e9, 3), strategy=tag, prompt_tokens=round(inp["z0"], 1), output_tokens=round(o, 1),
                         GFLOPs_per_story=round(2 * N * (inp["z0"] + o) / 1e9, 1), train_tokens_per_epoch=int(T), epochs=ep,
                         train_PFLOPs=round(6 * N * T * (ep if ep == ep else 3) / 1e15, 2),
                         train_min=c.at[tag, "train_minutes"] if tag in c.index else np.nan,
                         latency_s=c.at[tag, "latency_s_per_story_gold"] if tag in c.index else np.nan))
    print(name, "done", flush=True)
os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv("results/model_profile.csv", index=False)
print(pd.DataFrame(rows).to_string())
