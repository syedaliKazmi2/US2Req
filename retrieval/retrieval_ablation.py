"""
retrieval_ablation.py — Retriever ablation for R5: embedder choice and embedding dimension.
For every configuration it writes data/retrieved_<tag>.json (top-10 training ids per test story) and adds a row to
results/retrieval_ablation.csv with model-free quality measures:
  top1_sim / top5_sim   - cosine of the nearest / five nearest training stories
  ex_rougeL_top5        - mean ROUGE-L between the 5 retrieved requirements and the test story's reference
  ex_rougeL_best5       - best of those 5 (how useful the most similar example is)
  encode_s              - time to embed all stories

Usage example:
    python retrieval/retrieval_ablation.py

Then run infer.py --strategy r5 --retrieved retrieved_<tag>.json --tag R5-<tag> for each configuration.
"""
import json, os, time, numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer
DATA = "data"; K = 10
EMB = [  # tag, model id, query prefix / prompt, dims
    ("minilm", "sentence-transformers/all-MiniLM-L6-v2", None, [384]),
    ("mpnet", "sentence-transformers/all-mpnet-base-v2", None, [768]),
    ("bge", "BAAI/bge-base-en-v1.5", None, [768]),
    ("e5", "intfloat/e5-base-v2", "query: ", [768]),
    ("eg2", "google/embeddinggemma-2", "SentenceSimilarity", [768, 512, 256, 128]),
]
tr = pd.read_csv(f"{DATA}/train.csv"); tr = tr[tr.user_story.str.split().str.len() <= 200].reset_index(drop=True)
gold_ref = pd.read_csv(f"{DATA}/gold_test_set_final.csv").set_index("id").system_requirement
tests = {f: pd.read_csv(f"{DATA}/{f}.csv") for f in ["gold_test_set", "in_source_test", "held_out_test"]}
sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
rows = []
for tag, mid, pre, dims in EMB:
    kw = {}
    if tag == "eg2":
        kw = dict(model_kwargs={"torch_dtype": torch.float32}, config_kwargs={"vision_config": None, "audio_config": None})
    m = SentenceTransformer(mid, device="cuda" if torch.cuda.is_available() else "cpu", **kw)
    nparams = sum(p.numel() for p in m.parameters())
    def enc(texts):
        texts = list(texts)
        if pre == "SentenceSimilarity":
            return m.encode(texts, prompt_name=pre, batch_size=64, normalize_embeddings=False, convert_to_numpy=True)
        if pre: texts = [pre + t for t in texts]
        return m.encode(texts, batch_size=64, normalize_embeddings=False, convert_to_numpy=True)
    t0 = time.time(); E_tr_full = enc(tr.user_story); E_te_full = {f: enc(d.user_story) for f, d in tests.items()}
    enc_s = time.time() - t0
    for dim in dims:
        nrm = lambda X: X[:, :dim] / np.linalg.norm(X[:, :dim], axis=1, keepdims=True)  # Matryoshka truncation for EG2
        E_tr = nrm(E_tr_full); out = {}
        name = f"{tag}{'' if dim == dims[0] and tag != 'eg2' else '-' + str(dim)}"
        for f, d in tests.items():
            S = nrm(E_te_full[f]) @ E_tr.T
            idx = np.argsort(-S, axis=1)[:, :K]
            refs = d.id.map(gold_ref).fillna(d.system_requirement) if f == "gold_test_set" else d.system_requirement
            u5, b5 = [], []
            for i, (sid, ref) in enumerate(zip(d.id, refs)):
                out[str(sid)] = [str(tr.id.iloc[j]) for j in idx[i]]
                r = [sc.score(ref, tr.system_requirement.iloc[j])["rougeL"].fmeasure * 100 for j in idx[i, :5]]
                u5.append(np.mean(r)); b5.append(max(r))
            rows.append(dict(embedder=tag, model_id=mid, params_M=round(nparams / 1e6, 1), dim=dim, set=f,
                             top1_sim=float(np.mean(S[np.arange(len(d)), idx[:, 0]])),
                             top5_sim=float(np.mean(np.take_along_axis(S, idx[:, :5], 1))),
                             ex_rougeL_top5=float(np.mean(u5)), ex_rougeL_best5=float(np.mean(b5)), encode_s=round(enc_s, 1)))
        json.dump(out, open(f"{DATA}/retrieved_{name}.json", "w"))
        print("wrote", f"{DATA}/retrieved_{name}.json", flush=True)
    del m; torch.cuda.empty_cache()
os.makedirs("results", exist_ok=True)
df = pd.DataFrame(rows); df.to_csv("results/retrieval_ablation.csv", index=False)
print(df.round(3).to_string())
