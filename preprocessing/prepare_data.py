"""
prepare_data.py — Clean the aggregated user-story data, build the source-disjoint split and the gold set,
add stable ids, and create the nested training subsets and the fixed few-shot (F5) examples.

Usage example:
    python preprocessing/prepare_data.py --raw data/raw --out data

Input (data/raw/): train.csv, val.csv, in_source_test.csv, held_out_test.csv, gold_test_set.csv
                   (columns: user_story, system_requirement, source) and source_pairs.csv (all pairs of the
                   training-source collection, used to remove overlapping stories from the held-out set)
Output (data/):    the same splits with ids, gold_ids.csv, train_subsets.json, fewshot_examples.json, prep_log.json
"""
import argparse
import json, os, re
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--out", default="data")
a = ap.parse_args()
RAW, OUT = a.raw, a.out
SEED = 42
os.makedirs(OUT, exist_ok=True)
CJK = r"[　-〿一-鿿＀-￯]"
IN_SRC = ["camp_operations", "admin_reporting", "parent_guardian", "communication_emergency"]
HO_SRC = ["system_technical", "mixed_other"]


def key(s):
    return re.sub(r"[^a-z0-9 ]", "", str(s).lower()).strip()


def clean(df):
    bad = df.user_story.str.contains(CJK, regex=True) | df.system_requirement.str.contains(CJK, regex=True)
    return df[~bad].reset_index(drop=True), int(bad.sum())


log = {}
train = pd.read_csv(f"{RAW}/train.csv")
val = pd.read_csv(f"{RAW}/val.csv")
ins = pd.read_csv(f"{RAW}/in_source_test.csv")
ho = pd.read_csv(f"{RAW}/held_out_test.csv")
gold = pd.read_csv(f"{RAW}/gold_test_set.csv")
src_pairs = set(pd.read_csv(f"{RAW}/source_pairs.csv").user_story.map(key))

# 1. corrupted (machine-translated / truncated) rows
for name in ["train", "val", "ins", "ho"]:
    df, n = clean(locals()[name])
    globals()[name] = df
    log[f"cjk_removed_{name}"] = n

# 2. held-out must be an UNSEEN source: drop rows that also occur in the training-source collection
contaminated = ho.user_story.map(key).isin(src_pairs)
log["heldout_rows_overlapping_training_source_removed"] = int(contaminated.sum())
ho = ho[~contaminated].reset_index(drop=True)

# 3. rebuild gold: keep 70 in-source; keep held-out items that are truly unseen; refill to 30
gk = gold.user_story.map(key)
g_in = gold[gold.source.isin(IN_SRC)]
g_ho = gold[gold.source.isin(HO_SRC) & ~gk.isin(src_pairs)]
need = 30 - len(g_ho)
pool = ho[~ho.user_story.map(key).isin(set(gk))]
# stratify refill so held-out keeps a system_technical / mixed_other mix
per = {s: need * c // len(pool) for s, c in pool.source.value_counts().items()}
per[pool.source.value_counts().idxmax()] += need - sum(per.values())
refill = pd.concat([pool[pool.source == s].sample(n, random_state=SEED) for s, n in per.items() if n])
gold = pd.concat([g_in, g_ho, refill]).reset_index(drop=True)
gold["split"] = ["in_source"] * len(g_in) + ["held_out"] * (len(g_ho) + len(refill))
log["gold_heldout_replaced"] = need

# 4. stable IDs; gold IDs reuse their test-set ID
train.insert(0, "id", [f"TR{i:04d}" for i in range(len(train))])
val.insert(0, "id", [f"VA{i:04d}" for i in range(len(val))])
ins.insert(0, "id", [f"IS{i:04d}" for i in range(len(ins))])
ho.insert(0, "id", [f"HO{i:04d}" for i in range(len(ho))])
idmap = {key(s): i for s, i in zip(pd.concat([ins.user_story, ho.user_story]), pd.concat([ins.id, ho.id]))}
gold.insert(0, "id", gold.user_story.map(key).map(idmap))
assert gold.id.notna().all() and len(gold) == 100

# 5. leakage assertions
tv = set(pd.concat([train.user_story, val.user_story]).map(key))
for name, df in [("in_source", ins), ("held_out", ho), ("gold", gold)]:
    assert not df.user_story.map(key).isin(tv).any(), name
assert not ho.user_story.map(key).isin(src_pairs).any()

# 6. nested, source-stratified size-curve subsets (500 ⊂ 1000 ⊂ 1500 ⊂ full)
shuf = train.sample(frac=1, random_state=SEED).reset_index(drop=True)
order = shuf.assign(r=shuf.groupby("source").cumcount() / shuf.groupby("source").id.transform("count")) \
            .sort_values(["r", "source"]).id.tolist()
sizes = {"500": order[:500], "1000": order[:1000], "1500": order[:1500], "full": order}
json.dump(sizes, open(f"{OUT}/train_subsets.json", "w"))

# 7. five fixed few-shot examples from train (one per in-source category + one extra), short ones
fs = []
for s in IN_SRC + ["camp_operations"]:
    c = train[(train.source == s) & ~train.id.isin([e["id"] for e in fs])]
    c = c[c.system_requirement.str.len().between(90, 200)].sample(1, random_state=SEED)
    fs.append(c.iloc[0][["id", "user_story", "system_requirement"]].to_dict())
json.dump(fs, open(f"{OUT}/fewshot_examples.json", "w"), indent=2)

for name, df in [("train", train), ("val", val), ("in_source_test", ins), ("held_out_test", ho), ("gold_test_set", gold)]:
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    log[f"n_{name}"] = len(df)
gold[["id", "split", "source"]].to_csv(f"{OUT}/gold_ids.csv", index=False)
json.dump(log, open(f"{OUT}/prep_log.json", "w"), indent=2)
print(json.dumps(log, indent=2))
print(gold.groupby(["split", "source"]).size())
