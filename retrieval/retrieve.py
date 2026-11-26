"""
retrieve.py — Example retrieval for the R5 strategy with EmbeddingGemma 2 (text encoder, ~270M parameters).

For every test story, the five training pairs whose user stories are most similar (cosine similarity of
normalised embeddings, task prompt "SentenceSimilarity") are stored in data/retrieved_examples.json.

Usage example:
    python retrieval/retrieve.py --data data --k 5
Output:
    data/retrieved_examples.json        {test_id: [train_id_1, ..., train_id_k]}
    results/r5_retrieval_similarity.csv  top-1 and mean top-k similarity per test story
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

MODEL_ID = "google/embeddinggemma-2"


def load():
    from sentence_transformers import SentenceTransformer
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    return SentenceTransformer(MODEL_ID, model_kwargs={"torch_dtype": dtype},
                               config_kwargs={"vision_config": None, "audio_config": None})  # text encoder only


def enc(m, texts, bs=64):
    return m.encode(list(texts), prompt_name="SentenceSimilarity", batch_size=bs,
                    normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)


def retrieve(data="data", k=5):
    m = load()
    tr = pd.read_csv(f"{data}/train.csv")
    tr = tr[tr.user_story.str.split().str.len() <= 200]  # same overlong-row filter as QLoRA training
    E_tr = enc(m, tr.user_story)
    out, top_sims = {}, []
    for f in ["gold_test_set", "in_source_test", "held_out_test"]:
        te = pd.read_csv(f"{data}/{f}.csv")
        S = enc(m, te.user_story) @ E_tr.T
        idx = np.argsort(-S, axis=1)[:, :k]
        for i, row in enumerate(te.itertuples()):
            out[str(row.id)] = [str(tr.id.iloc[j]) for j in idx[i]]
            top_sims.append({"set": f, "id": row.id, "top1_sim": float(S[i, idx[i, 0]]),
                             "mean_top5_sim": float(S[i, idx[i]].mean())})
    json.dump(out, open(f"{data}/retrieved_examples.json", "w"))
    sims = pd.DataFrame(top_sims)
    os.makedirs("results", exist_ok=True)
    sims.to_csv("results/r5_retrieval_similarity.csv", index=False)
    print(sims.groupby("set")[["top1_sim", "mean_top5_sim"]].describe().round(3).T.to_string())
    print(f"wrote {data}/retrieved_examples.json for {len(out)} test stories")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    retrieve(a.data, a.k)
