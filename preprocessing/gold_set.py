"""
gold_set.py — Gold-reference audit: inter-annotator agreement and adjudicated gold references.

Two annotators independently judge each candidate reference of the 100-item gold set
(accept | minor_edit | reject) and write a corrected requirement where needed.

Usage example:
    python preprocessing/gold_set.py agree   # Cohen's kappa + data/annotation/gold_adjudication.csv to adjudicate
    python preprocessing/gold_set.py final   # writes data/gold_test_set_final.csv with the adjudicated references

Input: data/annotation/gold_annotator_A.csv, gold_annotator_B.csv
       (columns: id, user_story, candidate_reference, decision, corrected_requirement, comment)
"""
import argparse
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ANN = "data/annotation"
LABELS = ["accept", "minor_edit", "reject"]


def agree():
    A = pd.read_csv(f"{ANN}/gold_annotator_A.csv").set_index("id")
    B = pd.read_csv(f"{ANN}/gold_annotator_B.csv").set_index("id").loc[A.index]
    da, db = A.decision.str.strip().str.lower(), B.decision.str.strip().str.lower()
    assert da.isin(LABELS).all() and db.isin(LABELS).all(), "every row needs decision = accept | minor_edit | reject"
    rep = {"n": len(A), "raw_agreement": round(float((da == db).mean()), 3),
           "cohen_kappa_3class": round(float(cohen_kappa_score(da, db)), 3),
           "cohen_kappa_accept_vs_edit": round(float(cohen_kappa_score(da != "accept", db != "accept")), 3),
           "A_counts": da.value_counts().to_dict(), "B_counts": db.value_counts().to_dict()}
    json.dump(rep, open(f"{ANN}/gold_agreement.json", "w"), indent=2)
    # adjudication: disagreements, or any row where somebody edited the reference
    need = (da != db) | (da != "accept") | (db != "accept")
    adj = A.loc[need, ["user_story", "candidate_reference"]].copy()
    adj["A_decision"], adj["A_text"] = da[need], A.corrected_requirement[need]
    adj["B_decision"], adj["B_text"] = db[need], B.corrected_requirement[need]
    adj["final_requirement"] = ""
    adj.to_csv(f"{ANN}/gold_adjudication.csv")
    print(rep, f"\n{need.sum()} rows to adjudicate -> {ANN}/gold_adjudication.csv")


def final():
    g = pd.read_csv("data/gold_test_set.csv").set_index("id")
    adj = pd.read_csv(f"{ANN}/gold_adjudication.csv").set_index("id")
    fin = adj.final_requirement.fillna("").str.strip()
    fin = fin[fin != ""]
    g.loc[fin.index, "system_requirement"] = fin
    g["reference_changed"] = g.index.isin(fin.index)
    g.reset_index().to_csv("data/gold_test_set_final.csv", index=False)
    print(f"{len(fin)} references replaced -> data/gold_test_set_final.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["agree", "final"])
    {"agree": agree, "final": final}[ap.parse_args().step]()
