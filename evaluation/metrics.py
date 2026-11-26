"""
metrics.py — Per-output evaluation of generated requirements.

Reference-based : ROUGE-1/2/L (F1, stemmed), sentence BLEU-4 and BLEU-1 (sacreBLEU)
Semantic        : BERTScore F1 (roberta-large, rescaled), all-MiniLM-L6-v2 cosine, EmbeddingGemma 2 cosine  [--semantic, GPU]
Reference-free  : story coverage      share of the story's content words (stemmed, no stop words) found in the output
                  unsupported proxy   output has >= 3 content words that do not occur in the story (flag x 100)
                  form_ok             output starts with "The system shall/must"
                  atomic              one modal verb, one sentence, no semicolon
                  actor               the story's role (from "As a ...") appears in the output

For the gold set the adjudicated references in data/gold_test_set_final.csv are used when that file exists.

Usage example:
    python evaluation/metrics.py --preds outputs                      # CPU metrics only
    python evaluation/metrics.py --preds outputs --semantic           # + BERTScore / embedding similarities
Output: results/per_sample_scores.csv and results/metrics_summary.csv
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import sacrebleu
from nltk.stem import PorterStemmer
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SK

ps = PorterStemmer()
REQ = {ps.stem(w) for w in ["system", "shall", "allow", "provide", "user", "feature", "ensure"]}  # requirement boilerplate
MOD = re.compile(r"\b(shall|must|should|will)\b", re.I)


def toks(s):
    return re.findall(r"[a-z]+", str(s).lower())


def novel(pred, story):
    """Unsupported-content proxy: content words of the output that are not in the story."""
    st = {ps.stem(w) for w in toks(story)}
    cs = [c for c in (ps.stem(w) for w in toks(pred) if w not in SK) if c not in REQ]
    n = sum(c not in st for c in cs)
    return n, n / len(cs) if cs else 0


def content(s):
    return {ps.stem(w) for w in toks(s) if w not in SK and len(w) > 2}


def role(story):
    m = re.search(r"\bas an? ([a-z /\-]+?)(,| i want| i would| i need| i can|$)", str(story).lower())
    return m.group(1).strip() if m else ""


def reference_free(story, pred):
    cs, cp = content(story), content(pred)
    cov = len(cs & cp) / max(1, len(cs))
    nmod = len(MOD.findall(pred))
    nsent = len([x for x in re.split(r"(?<=[.!?])\s+", pred.strip()) if x])
    rl = role(story)
    rhead = rl.split()[-1] if rl else ""
    actor = (ps.stem(rhead) in {ps.stem(w) for w in toks(pred)}) if rhead and rhead not in {"user"} else np.nan
    return dict(coverage=100 * cov,
                form_ok=100 * bool(re.match(r"^\s*the system (shall|must)\b", pred.lower())),
                atomic=100 * (nmod <= 1 and nsent <= 1 and ";" not in pred),
                actor=np.nan if pd.isna(actor) else 100 * actor)


def semantic(df):
    import torch
    from bert_score import score
    from sentence_transformers import SentenceTransformer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, f = score(df.prediction.tolist(), df.reference.tolist(), lang="en", model_type="roberta-large",
                    batch_size=64, rescale_with_baseline=True)
    df["bertscore"] = f.numpy() * 100
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
    P = m.encode(df.prediction.tolist(), batch_size=128, normalize_embeddings=True, convert_to_tensor=True)
    R = m.encode(df.reference.tolist(), batch_size=128, normalize_embeddings=True, convert_to_tensor=True)
    df["semsim"] = ((P * R).sum(1) * 100).cpu().numpy()
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "retrieval"))
    from retrieve import load, enc  # EmbeddingGemma 2
    eg = load()
    df["sim_eg2"] = (enc(eg, df.prediction) * enc(eg, df.reference)).sum(1) * 100
    return df


def evaluate(files, gold_ref="data/gold_test_set_final.csv", with_semantic=False):
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["prediction"] = df.prediction.fillna("").astype(str)
    if os.path.exists(gold_ref):  # adjudicated gold references
        ref = pd.read_csv(gold_ref).set_index("id").system_requirement
        m = df.set == "gold"
        df.loc[m, "reference"] = df.loc[m, "id"].map(ref)
    df["reference"] = df.reference.astype(str)
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r = [sc.score(rf, p) for p, rf in zip(df.prediction, df.reference)]
    for k in ["rouge1", "rouge2", "rougeL"]:
        df[k] = [x[k].fmeasure * 100 for x in r]
    df["bleu"] = [sacrebleu.sentence_bleu(p, [rf]).score for p, rf in zip(df.prediction, df.reference)]
    b1 = BLEU(max_ngram_order=1, effective_order=True)
    df["bleu1"] = [b1.sentence_score(p, [rf]).score for p, rf in zip(df.prediction, df.reference)]
    df["len_words"] = df.prediction.str.split().str.len()
    nv = [novel(p, s) for p, s in zip(df.prediction, df.user_story)]
    df["novel_words"] = [x[0] for x in nv]
    df["novel_ratio"] = [x[1] for x in nv]
    df["unsup"] = (df.novel_words >= 3) * 100
    rf = pd.DataFrame([reference_free(s, p) for s, p in zip(df.user_story, df.prediction)], index=df.index)
    df = pd.concat([df, rf], axis=1)
    if with_semantic:
        df = semantic(df)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", default=["outputs"], help="folders with preds_*.csv files")
    ap.add_argument("--gold_ref", default="data/gold_test_set_final.csv")
    ap.add_argument("--semantic", action="store_true", help="also compute BERTScore and embedding similarities (GPU)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    files = [f for d in a.preds for f in glob.glob(f"{d}/**/preds_*.csv", recursive=True)]
    assert files, "no preds_*.csv files found"
    df = evaluate(files, a.gold_ref, a.semantic)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(f"{a.out}/per_sample_scores.csv", index=False)
    cols = [c for c in ["rougeL", "bleu", "bertscore", "semsim", "sim_eg2", "coverage", "unsup", "len_words"] if c in df]
    summ = df.groupby(["set", "model", "strategy"])[cols].mean().round(2)
    summ.to_csv(f"{a.out}/metrics_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
