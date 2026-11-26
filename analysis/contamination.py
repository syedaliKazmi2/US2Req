"""
contamination.py — Pretraining-contamination probe. For each base model (4-bit, no adapter):

1. Min-K% Prob (Shi et al., ICLR 2024): mean log-probability of the 20% least likely tokens of a text. Texts a model has
   seen in pretraining tend to have a higher (less negative) Min-K% score. We also store the mean token log-probability.
2. Verbatim completion: the model sees the first half of a user story (raw text, no chat template) and continues it
   greedily; we record whether the next 5 words match the original exactly and the ROUGE-L of the continuation.

Groups: in-source sample (300), held-out sample (300), gold (100) and 60 fresh stories written in November 2026
(after all five models were released, so they cannot be in any pretraining corpus).
Usage example:
    python analysis/contamination.py --model granite      -> results/contam_<model>.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import argparse, time
import numpy as np, pandas as pd, torch
from models.llm import MODELS, load_model

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--data", default="data")
ap.add_argument("--k", type=float, default=0.2); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
os.makedirs("results", exist_ok=True)
D = a.data
sets = [("in_source", pd.read_csv(f"{D}/in_source_test.csv").sample(300, random_state=42)),
        ("held_out", pd.read_csv(f"{D}/held_out_test.csv").sample(300, random_state=42)),
        ("gold", pd.read_csv(f"{D}/gold_test_set.csv")),
        ("fresh", pd.read_csv(f"{D}/fresh_stories.csv"))]
tok, model = load_model(a.model)
tok.padding_side = "right"
bos = [tok.bos_token_id] if tok.bos_token_id is not None else []


@torch.no_grad()
def token_logprobs(text):
    ids = bos + tok(text, add_special_tokens=False).input_ids
    x = torch.tensor([ids], device=model.device)
    logits = model(x).logits[0, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(1, x[0, 1:, None])[:, 0]
    return lp.cpu().numpy()


@torch.no_grad()
def complete(story):
    w = story.split()
    if len(w) < 8:
        return np.nan, np.nan
    cut = len(w) // 2
    prefix, rest = " ".join(w[:cut]), w[cut:]
    enc = tok(prefix, return_tensors="pt", add_special_tokens=False).to(model.device)
    if bos:
        enc["input_ids"] = torch.cat([torch.tensor([bos], device=model.device), enc.input_ids], 1)
        enc["attention_mask"] = torch.ones_like(enc.input_ids)
    out = model.generate(**enc, max_new_tokens=int(len(rest) * 2.2) + 4, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).split()
    norm = lambda xs: [t.lower().strip(".,;:!?\"'") for t in xs]
    g, r = norm(gen[:len(rest)]), norm(rest)
    exact5 = float(g[:5] == r[:5]) if len(r) >= 5 else float(g == r)
    # LCS-based ROUGE-L F1 on words
    m, n = len(g), len(r); L = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            L[i + 1][j + 1] = L[i][j] + 1 if g[i] == r[j] else max(L[i][j + 1], L[i + 1][j])
    lcs = L[m][n]; rl = 0 if lcs == 0 else 2 * lcs / (m + n)
    return exact5, rl


rows, t0 = [], time.time()
for name, df in sets:
    if a.smoke:
        df = df.head(4)
    for _, r in df.iterrows():
        rec = {"model": a.model, "set": name, "id": r.id, "source": r.get("source", "")}
        for field in ["user_story", "system_requirement"]:
            if field not in r or pd.isna(r[field]):
                continue
            lp = token_logprobs(str(r[field]))
            k = max(1, int(len(lp) * a.k))
            rec[f"{field}_mean_lp"] = float(lp.mean()); rec[f"{field}_minkpct"] = float(np.sort(lp)[:k].mean())
            rec[f"{field}_ntok"] = len(lp)
        rec["complete_exact5"], rec["complete_rougeL"] = complete(str(r.user_story))
        rows.append(rec)
    print(f"[{a.model}] {name}: {len(df)} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
out = pd.DataFrame(rows)
if not a.smoke:
    out.to_csv(f"results/contam_{a.model}.csv", index=False)
print(out.groupby("set")[[c for c in out.columns if c.endswith(("minkpct", "exact5", "complete_rougeL"))]].mean().round(3))
