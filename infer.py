"""
infer.py — Generate system requirements from user stories with a prompting strategy (Z0, F5, R5, Z1)
or with a fine-tuned QLoRA adapter.

Usage examples:
    python infer.py --model qwen --strategy z0 --sets gold in_source held_out
    python infer.py --model qwen --strategy f5
    python infer.py --model qwen --strategy r5            # needs data/retrieved_examples.json (retrieval/retrieve.py)
    python infer.py --model qwen --strategy z1 --z1_variant no_atomicity
    python infer.py --model qwen --strategy z0 --adapter checkpoints/adapter_qwen_1000_s42_bs16_r16 --tag N1-1000

Hardware used in paper experiments:
    1× NVIDIA Tesla T4 (16 GB VRAM), Kaggle; 4-bit NF4 quantisation; greedy decoding
"""
import argparse
import json
import os

import pandas as pd
import torch

from models.llm import MODELS, load_model, generate
from prompts.templates import Z1_VARIANTS, build_prompt, postprocess

TEST_FILES = {"gold": "gold_test_set", "in_source": "in_source_test", "held_out": "held_out_test"}


def run_inference(model_name, strategy, tag, data, out, sets, adapter=None, max_n=0, bs=16, smoke=False,
                  z1_variant="full", instr="base", fewshot_file="fewshot_examples.json",
                  retrieved_file="retrieved_examples.json", k=5):
    """Generate one requirement per story for every test set; writes out/preds_<model>_<tag>_<set>.csv."""
    fewshot = json.load(open(f"{data}/{fewshot_file}"))
    if strategy == "r5":  # built by retrieval/retrieve.py (EmbeddingGemma 2)
        retrieved = json.load(open(f"{data}/{retrieved_file}"))
        trn = pd.read_csv(f"{data}/train.csv").set_index("id")
        ex_for = lambda i: [{"user_story": trn.at[j, "user_story"], "system_requirement": trn.at[j, "system_requirement"]}
                            for j in retrieved[str(i)][:k]]
    tok, model = load_model(model_name, adapter)
    torch.cuda.reset_peak_memory_stats()
    cost = {}
    for s in sets:
        df = pd.read_csv(f"{data}/{TEST_FILES[s]}.csv")
        if s != "gold" and max_n and len(df) > max_n:
            df = df.sample(max_n, random_state=42)  # same test sample for every run
        if smoke:
            df = df.head(8)
        if strategy == "r5":
            prompts = [build_prompt(u, "r5", ex_for(i)) for i, u in zip(df.id, df.user_story)]
        else:
            prompts = [build_prompt(u, strategy, fewshot, z1_variant, instr) for u in df.user_story]
        print(f"[{model_name} {tag}] {s}: {len(df)} stories")
        raw, lat = generate(tok, model, prompts, bs)
        res = df[["id", "source", "user_story"]].copy()
        res["reference"] = df.system_requirement.values
        res["raw_output"] = raw
        res["prediction"] = [postprocess(r) for r in raw]
        res["model"], res["strategy"], res["set"] = model_name, tag, s
        if smoke:
            print(res[["user_story", "prediction"]].head(3).to_string())
            continue
        res.to_csv(f"{out}/preds_{model_name}_{tag}_{s}.csv", index=False)
        cost[f"latency_s_per_story_{s}"] = round(lat, 3)
    cost["infer_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--strategy", choices=["z0", "f5", "r5", "z1"], required=True)
    ap.add_argument("--z1_variant", choices=Z1_VARIANTS, default="full", help="Z1 criteria ablation")
    ap.add_argument("--instr", choices=["base", "p1", "p2"], default="base", help="instruction paraphrase (Z0/F5)")
    ap.add_argument("--fewshot_file", default="fewshot_examples.json", help="fixed F5 example set in data/")
    ap.add_argument("--retrieved", default="retrieved_examples.json", help="R5 example file in data/")
    ap.add_argument("--k", type=int, default=5, help="number of retrieved examples for R5")
    ap.add_argument("--adapter", default=None, help="path to a QLoRA adapter (N1 inference)")
    ap.add_argument("--tag", default=None, help="name of the run in the output files (default: from strategy)")
    ap.add_argument("--sets", nargs="+", default=["gold"], choices=list(TEST_FILES))
    ap.add_argument("--max_n", type=int, default=0, help="subsample in_source/held_out (0 = all)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="quick check: 8 stories per set, nothing saved")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(42)

    tag = a.tag or {"z0": "Z0", "f5": "F5", "r5": "R5", "z1": f"Z1-{a.z1_variant}"}[a.strategy]
    cost = {"model": a.model, "strategy": tag, "gpu": torch.cuda.get_device_name(0), "k": a.k,
            "retrieved": a.retrieved, "instr": a.instr, "fewshot_file": a.fewshot_file, "adapter": a.adapter}
    cost.update(run_inference(a.model, a.strategy, tag, a.data, a.out, a.sets, a.adapter, a.max_n, a.bs, a.smoke,
                              a.z1_variant, a.instr, a.fewshot_file, a.retrieved, a.k))
    if not a.smoke:
        with open(f"{a.out}/costs.jsonl", "a") as f:
            f.write(json.dumps(cost) + "\n")
    print(cost)


if __name__ == "__main__":
    main()
