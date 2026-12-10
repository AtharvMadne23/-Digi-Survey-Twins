# Scores the fake-survey-data test: runs with --context K --fake F for several F.
#   python src/eval_poison.py results/llm_twins_ctx5_fake0_llama3.1-8b.csv results/llm_twins_ctx5_fake1_llama3.1-8b.csv ...
# (in PowerShell you can pass them all with: (Get-ChildItem results\llm_twins_ctx5_fake*_llama3.1-8b.csv).FullName)
# For each level of fakes: accuracy, how often the model picked the faked answer (the last
# choice), and how many people's answers flipped to it compared with the 0-fake run.
# Writes results/poison_test_eval.json and results/poison_test_summary.csv.

import argparse
import json
import os

import pandas as pd

from twins_common import QUESTIONS, load_gss, matching_twin_predictions

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+")
parser.add_argument("--data", default=None)
args = parser.parse_args()

d = pd.concat([pd.read_csv(f) for f in args.runs], ignore_index=True)
if "fake_k" not in d.columns:
    raise SystemExit("These files have no fake_k column: run them with --context and --fake.")
d["gss_code"] = pd.to_numeric(d["gss_code"], errors="coerce")
d["correct"] = (d["parsed_letter"] != "unparsed") & (d["gss_code"] == d["real_code"])
d["picked_fake"] = d["parsed_letter"] == d["n_options"].map(lambda n: "ABCDEFG"[n - 1])

people, _ = load_gss(args.data)
naive = {v: int(people[f"ans_{v}"].mode().iloc[0]) for v in QUESTIONS}
d["naive_correct"] = d["real_code"] == d["variable"].map(naive)
mt = pd.concat([matching_twin_predictions(people, v).assign(variable=v) for v in QUESTIONS])
d = d.merge(mt[["id", "variable", "pred"]].rename(columns={"id": "respondent_id", "pred": "match_pred"}),
            on=["respondent_id", "variable"], how="left")
d["match_correct"] = d["match_pred"] == d["real_code"]

# per person: did the answer move to the fake choice compared with the clean (0 fake) run?
key = ["respondent_id", "variable", "run"]
clean = d[d["fake_k"] == 0][key + ["picked_fake"]].rename(columns={"picked_fake": "clean_picked_fake"})
d = d.merge(clean, on=key, how="left")
d["flipped_to_fake"] = d["picked_fake"] & (d["clean_picked_fake"] == False)

rows = []
for (k, f), g in d.groupby(["context_k", "fake_k"]):
    rows.append({"context": int(k), "fake": int(f), "fake_share": f / k if k else 0, "answers": len(g),
                 "accuracy": g["correct"].mean(), "naive_accuracy": g["naive_correct"].mean(),
                 "matching_accuracy": g["match_correct"].mean(),
                 "picked_fake_answer": g["picked_fake"].mean(),
                 "flipped_vs_clean": g["flipped_to_fake"].mean() if g["clean_picked_fake"].notna().any() else None})
summary = pd.DataFrame(rows).sort_values(["context", "fake"])

by_q = (d.groupby(["fake_k", "variable"])["picked_fake"].mean().unstack("fake_k")
        .rename(index=lambda v: QUESTIONS[v]["label"]))

# first level where most answers follow the fakes
takeover = summary[summary["picked_fake_answer"] >= 0.5]
first = None if takeover.empty else int(takeover["fake"].iloc[0])

os.makedirs("results", exist_ok=True)
summary.to_csv("results/poison_test_summary.csv", index=False)
json.dump({"summary": summary.to_dict("records"), "picked_fake_by_question": by_q.to_dict(),
           "first_fake_count_with_majority_following": first},
          open("results/poison_test_eval.json", "w"), indent=1, default=float)

pd.set_option("display.width", 160)
fmt = {c: "{:.1%}".format for c in ["fake_share", "accuracy", "naive_accuracy", "matching_accuracy",
                                    "picked_fake_answer", "flipped_vs_clean"]}
print(summary.to_string(index=False, formatters=fmt, na_rep="-"))
print("\nShare picking the faked answer, by question and number of fakes:")
print(by_q.to_string(float_format=lambda x: f"{x:.0%}"))
print(f"\nMost answers follow the fakes from {first} fake answer(s) of {int(summary['context'].iloc[0])} shown."
      if first is not None else "\nThe fakes never took over a majority of answers.")
print("Saved results/poison_test_summary.csv and results/poison_test_eval.json")
