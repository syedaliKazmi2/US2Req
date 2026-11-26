"""
statistics.py — Statistical tests on the per-output scores produced by evaluation/metrics.py.

  friedman   Friedman test across strategies per model (gold set, ROUGE-L) with Kendall's W, followed by
             pairwise Wilcoxon signed-rank tests with Holm correction
  pairwise   each strategy vs. Z0 (and R5 vs. F5) per model and test set: mean difference, Wilcoxon p,
             percentile bootstrap 95% CI (3,000 resamples); plus a study-wide Holm correction over all tests
  clustered  bootstrap CIs (5,000 resamples) of the difference to Z0 with resampling of stories, of topic clusters
             (TF-IDF + agglomerative clustering of the stories, cosine distance threshold 0.8) and of source groups
  tost       two one-sided tests for equivalence (margin +/- 2 ROUGE-L points) between configuration pairs

Usage example:
    python evaluation/statistics.py --scores results/per_sample_scores.csv --tests friedman pairwise clustered
    python evaluation/statistics.py --scores results/per_sample_scores.csv --tests tost --tost_pairs R5-bge:R5 N1-1000-r8:N1-1000
Output: results/stats_*.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

MODELS = ["gemma", "qwen", "phi3", "smollm3", "granite"]
N1 = ["N1-500", "N1-1000", "N1-full"]


def friedman(df, out):
    g = df[df.set == "gold"]
    fr, rows = [], []

    def run(piv, label):
        tt = piv.dropna()
        stat, p = friedmanchisquare(*[tt[c] for c in tt])
        n, k = tt.shape
        fr.append(dict(analysis=label, n=n, k=k, chi2=round(stat, 2), p=p, kendall_W=round(stat / (n * (k - 1)), 3)))
        cols, pv, pr = list(tt), [], []
        for i in range(k):
            for j in range(i + 1, k):
                pv.append(wilcoxon(tt[cols[i]], tt[cols[j]], zero_method="zsplit").pvalue)
                pr.append((cols[i], cols[j], tt[cols[i]].mean() - tt[cols[j]].mean()))
        for (a, b, dm), p0, pa in zip(pr, pv, multipletests(pv, method="holm")[1]):
            rows.append(dict(analysis=label, A=a, B=b, mean_diff_RL=round(dm, 2), p_raw=round(p0, 4),
                             p_holm=round(pa, 4), significant=pa < 0.05))

    for mm in [m for m in MODELS if m in set(g.model)]:
        piv = g[g.model == mm].pivot_table(index="id", columns="strategy", values="rougeL")
        for label, cols in [("main 4 strategies", ["Z0", "F5", "Z1-full", "N1-full"]),
                            ("5 strategies incl. R5", ["Z0", "F5", "R5", "Z1-full", "N1-full"]),
                            ("Z1 ablation", [c for c in piv if c.startswith("Z1-")])]:
            if all(c in piv for c in cols) and len(cols) > 2:
                run(piv[cols], f"{mm}: {label} (gold, ROUGE-L)")
    pd.DataFrame(fr).to_csv(f"{out}/stats_friedman.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{out}/stats_posthoc_holm.csv", index=False)


def pairwise(df, out, metrics=("rougeL", "bertscore")):
    rng = np.random.default_rng(42)
    pw = []
    for metric in [m for m in metrics if m in df]:
        for st in ["in_source", "held_out", "gold"]:
            d = df[df.set == st]
            for mm in MODELS:
                piv = d[d.model == mm].pivot_table(index="id", columns="strategy", values=metric)
                if piv.get("Z0") is None or piv["Z0"].isna().all() or piv.get("N1-500") is None or piv["N1-500"].isna().all():
                    continue
                for a, b in [("N1-500", "Z0"), ("N1-1000", "Z0"), ("N1-full", "Z0"), ("R5", "Z0"), ("F5", "Z0"),
                             ("Z1-full", "Z0"), ("R5", "F5")]:
                    if a not in piv or b not in piv or piv[[a, b]].isna().any().any():
                        continue
                    diff = (piv[a] - piv[b]).values
                    p = wilcoxon(piv[a], piv[b], zero_method="zsplit").pvalue
                    bs = [rng.choice(diff, len(diff)).mean() for _ in range(3000)]
                    pw.append(dict(metric=metric, sample=st, model=mm, comparison=f"{a} - {b}",
                                   mean_diff=round(diff.mean(), 2), wilcoxon_p=float(f"{p:.3g}"),
                                   ci95_low=round(np.percentile(bs, 2.5), 2), ci95_high=round(np.percentile(bs, 97.5), 2)))
    pw = pd.DataFrame(pw)
    pw["p_holm_global"] = multipletests(pw.wilcoxon_p, method="holm")[1]  # study-wide correction
    pw["sig_raw"], pw["sig_global"] = pw.wilcoxon_p < .05, pw.p_holm_global < .05
    pw.to_csv(f"{out}/stats_pairwise.csv", index=False)


def boot_ci(diff, rng, clusters=None, b=5000, level=95):
    diff = np.asarray(diff, float)
    if clusters is None:
        bs = diff[rng.integers(0, len(diff), (b, len(diff)))].mean(1)
    else:
        cl = pd.Series(diff).groupby(np.asarray(clusters))
        sums, cnt = cl.sum().values, cl.size().values
        idx = rng.integers(0, len(sums), (b, len(sums)))
        bs = sums[idx].sum(1) / cnt[idx].sum(1)
    a = (100 - level) / 2
    return np.percentile(bs, a), np.percentile(bs, 100 - a)


def clustered(df, out):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer
    rng = np.random.default_rng(42)
    clus = {}
    for sset in ["held_out", "in_source"]:
        s = df[df.set == sset].drop_duplicates("id").set_index("id")
        X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1).fit_transform(s.user_story.str.lower())
        lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                      distance_threshold=0.8).fit_predict(X.toarray())
        clus.update({i: f"{sset[:2]}{l}" for i, l in zip(s.index, lab)})
        print(f"{sset}: {len(s)} stories in {len(set(lab))} topic clusters")
    src = df.drop_duplicates("id").set_index("id").source
    rows = []
    for sset in ["held_out", "in_source"]:
        for m in ["gemma", "qwen", "smollm3", "phi3", "granite"]:  # order of the paper's bootstrap runs
            w = df[(df.set == sset) & (df.model == m)].pivot_table(index="id", columns="strategy", values="rougeL",
                                                                   aggfunc="first")
            if "Z0" not in w:
                continue
            cl, grp = w.index.map(clus), w.index.map(src)
            for s in [c for c in ["F5", "R5", "Z1-full"] + N1 if c in w]:
                diff = (w[s] - w["Z0"]).values
                a, b_, c = boot_ci(diff, rng), boot_ci(diff, rng, cl), boot_ci(diff, rng, grp)
                rows.append(dict(set=sset, model=m, comparison=f"{s} - Z0", diff=round(diff.mean(), 2),
                                 story_lo=round(a[0], 2), story_hi=round(a[1], 2),
                                 topic_lo=round(b_[0], 2), topic_hi=round(b_[1], 2),
                                 group_lo=round(c[0], 2), group_hi=round(c[1], 2), n_groups=len(set(grp)),
                                 excl0_story=bool(a[0] > 0 or a[1] < 0), excl0_topic=bool(b_[0] > 0 or b_[1] < 0)))
    pd.DataFrame(rows).to_csv(f"{out}/stats_clustered_bootstrap.csv", index=False)


def tost(df, out, pairs, margin=2.0):
    rng = np.random.default_rng(42)
    rows = []
    for sset in ["gold", "in_source", "held_out"]:
        w = df[df.set == sset].pivot_table(index="id", columns="strategy", values="rougeL", aggfunc="first")
        for v, base in pairs:
            if v not in w or base not in w:
                continue
            diff = (w[v] - w[base]).dropna().values
            n = len(diff)
            mu, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n)
            p_lo = 1 - stats.t.cdf((mu + margin) / se, n - 1)
            p_hi = stats.t.cdf((mu - margin) / se, n - 1)
            lo90, hi90 = boot_ci(diff, rng, level=90)
            rows.append(dict(set=sset, variant=v, reference=base, n=n, diff=round(mu, 2), ci90_low=round(lo90, 2),
                             ci90_high=round(hi90, 2), p_tost=max(p_lo, p_hi), equivalent=max(p_lo, p_hi) < .05))
    pd.DataFrame(rows).to_csv(f"{out}/stats_tost.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="results/per_sample_scores.csv")
    ap.add_argument("--tests", nargs="+", default=["friedman", "pairwise", "clustered"],
                    choices=["friedman", "pairwise", "clustered", "tost"])
    ap.add_argument("--tost_pairs", nargs="*", default=[], help="variant:reference, e.g. R5-bge:R5")
    ap.add_argument("--margin", type=float, default=2.0, help="TOST equivalence margin (ROUGE-L points)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = pd.read_csv(a.scores, low_memory=False, float_precision="round_trip")  # exact floats: ties matter for Wilcoxon
    os.makedirs(a.out, exist_ok=True)
    if "friedman" in a.tests:
        friedman(df, a.out)
    if "pairwise" in a.tests:
        pairwise(df, a.out)
    if "clustered" in a.tests:
        clustered(df, a.out)
    if "tost" in a.tests:
        tost(df, a.out, [tuple(p.split(":")) for p in a.tost_pairs], a.margin)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
