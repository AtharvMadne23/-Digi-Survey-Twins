# Shared settings for the twin study: the 8 match fields, the 5 test questions,
# loading the GSS file, and the matching-twin predictor used as the comparison.
# Used by run_llm_twins.py and eval_llm_twins.py.

import os

import numpy as np
import pandas as pd
import pyreadstat

# where the GSS file may be, relative to the folder you run from
DATA_CANDIDATES = ["Data/GSS2024.dta", "data/raw/GSS2024.dta", "GSS2024.dta",
                   r"E:\435 Digi Twins\Data\GSS2024.dta"]

# the 8 fields both kinds of twin use
FIELDS = ["sex", "degree", "polviews", "born", "notmarried", "relig", "race", "agebracket"]
# matching twins: these 4 must always match, and at least 6 of the 8 must match
REQUIRED = ["sex", "relig", "polviews", "agebracket"]
MIN_MATCH = 6

# the 5 test questions. "columns" = wording/form versions of the same question in the GSS
# file, combined (first real answer wins). Codes are the GSS codes; order = order shown.
QUESTIONS = {
    "voteprob": {
        "label": "Bigger voting problem",
        "columns": ["voteprob"],
        "wording": ("Which do you think is the bigger problem in elections in the United States: "
                    "ineligible voters being allowed to vote, or eligible voters not being allowed "
                    "to vote? And how strongly do you feel about that?"),
        "options": [(1, "Ineligible voters being allowed to vote, very strongly"),
                    (2, "Ineligible voters being allowed to vote, moderately strongly"),
                    (3, "Ineligible voters being allowed to vote, a little"),
                    (4, "Eligible voters not being allowed to vote, a little"),
                    (5, "Eligible voters not being allowed to vote, moderately strongly"),
                    (6, "Eligible voters not being allowed to vote, very strongly")],
    },
    "abany": {
        "label": "Abortion for any reason",
        "columns": ["abany", "abanyg"],
        "wording": ("Please tell me whether or not you think it should be possible for a pregnant "
                    "woman to obtain a legal abortion if the woman wants it for any reason."),
        "options": [(1, "Yes"), (2, "No")],
    },
    "natfare": {
        "label": "Welfare spending",
        "columns": ["natfare"],
        "wording": ("We are faced with many problems in this country, none of which can be solved "
                    "easily or inexpensively. Are we spending too much money, too little money, or "
                    "about the right amount on welfare?"),
        "options": [(1, "Too little"), (2, "About right"), (3, "Too much")],
    },
    "credchoice": {
        "label": "Credit score: choices vs circumstances",
        "columns": ["credchoice"],
        "wording": ("Do you think your credit score has more to do with choices you've made or "
                    "with things out of your control?"),
        "options": [(1, "Entirely choices I've made"), (2, "Mostly choices I've made"),
                    (3, "Both choices I've made and things out of my control"),
                    (4, "Mostly things out of my control"), (5, "Entirely things out of my control")],
    },
    "grass": {
        "label": "Legalize marijuana",
        "columns": ["grass", "grassv", "grassnv"],
        "wording": "Do you think the use of marijuana should be made legal or not?",
        "options": [(1, "Should be made legal"), (2, "Should not be made legal")],
    },
}

AGE_BRACKETS = {1: "18 to 33", 2: "34 to 59", 3: "60 or older"}
RELIG_FIXES = {4: "no religion", 5: "another religion", 8: "another Eastern religion",
               11: "Christian (no denomination given)", 13: "inter- or nondenominational"}
RACE_FIXES = {1: "white", 2: "Black", 3: "a race other than white or Black"}
DEGREE_FIXES = {0: "less than high school", 1: "high school diploma",
                2: "associate or junior college degree", 3: "bachelor's degree", 4: "graduate degree"}


def find_data_file(path=None):
    for p in ([path] if path else []) + DATA_CANDIDATES:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("GSS2024.dta not found. Pass --data with its path, or put it in "
                            "data/raw/ under the folder you run from.")


def valid(v):
    return v is not None and not isinstance(v, str) and v == v


def load_gss(path=None):
    """GSS 2024 with the 8 match fields and one combined answer column per test question.
    Returns (people, meta): people = respondents with all 8 fields, one row each."""
    cols = ["id", "age", "marital", "sex", "degree", "polviews", "born", "relig", "race"]
    for q in QUESTIONS.values():
        cols += q["columns"]
    df, meta = pyreadstat.read_dta(find_data_file(path), user_missing=True, usecols=cols)
    df["notmarried"] = df["marital"].map(lambda v: (0 if v == 1 else 1) if valid(v) else np.nan)
    df["agebracket"] = df["age"].map(lambda a: (1 if a <= 33 else 2 if a <= 59 else 3) if valid(a) else np.nan)
    for var, q in QUESTIONS.items():
        codes = {c for c, _ in q["options"]}
        ans = pd.Series(np.nan, index=df.index)
        for c in q["columns"]:
            fill = ans.isna() & df[c].map(lambda v: valid(v) and int(v) in codes)
            ans[fill] = df.loc[fill, c].astype(float)
        df[f"ans_{var}"] = ans
    complete = pd.concat([df[f].map(valid) for f in FIELDS], axis=1).all(axis=1)
    people = df[complete].reset_index(drop=True)
    people[FIELDS] = people[FIELDS].astype(int)
    people["id"] = people["id"].astype(int)
    return people, meta


def describe_person(p, meta):
    """The persona the LLM sees: the same 8 fields the matching twins use, nothing else."""
    def lab(var):
        return meta.value_labels[meta.variable_to_label[var]].get(int(p[var]), str(p[var]))
    relig = RELIG_FIXES.get(int(p["relig"]), lab("relig"))
    return "\n".join([
        f"- Sex: {lab('sex')}",
        f"- Age: {AGE_BRACKETS[int(p['agebracket'])]}",
        f"- Race: {RACE_FIXES[int(p['race'])]}",
        f"- Education: {DEGREE_FIXES[int(p['degree'])]}",
        f"- Born in the United States: {'yes' if int(p['born']) == 1 else 'no'}",
        f"- Marital status: {'married' if int(p['notmarried']) == 0 else 'not married'}",
        f"- Religion: {relig}",
        f"- Political views: {lab('polviews')}",
    ])


def _twin_matrix(people, var):
    """Respondents who answered `var`, their answers, and who is whose twin (leave-one-out)."""
    sub = people[people[f"ans_{var}"].notna()].reset_index(drop=True)
    a = sub[f"ans_{var}"].astype(int).to_numpy()
    V = sub[FIELDS].to_numpy()
    score = np.zeros((len(sub), len(sub)), dtype=np.int8)
    for j in range(len(FIELDS)):
        score += (V[:, j][:, None] == V[None, :, j]).astype(np.int8)
    twins = score >= MIN_MATCH
    for f in REQUIRED:
        c = V[:, FIELDS.index(f)]
        twins &= c[:, None] == c[None, :]
    np.fill_diagonal(twins, False)
    return sub, a, twins


def matching_twin_answers(people, var):
    """{respondent id: array of the real answers their matching twins gave to `var`}."""
    sub, a, twins = _twin_matrix(people, var)
    return {int(i): a[twins[k]] for k, i in enumerate(sub["id"])}


def matching_twin_predictions(people, var):
    """Matching-twin prediction for everyone who answered `var` (leave-one-out).
    Returns a DataFrame: id, real, pred, n_twins (pred is NaN when nobody qualifies)."""
    sub, a, twins = _twin_matrix(people, var)
    codes = np.array(sorted(set(a)))
    onehot = (a[:, None] == codes[None, :]).astype(np.int32)
    overall = onehot.sum(axis=0)
    votes = twins.astype(np.int32) @ onehot
    pred = codes[(votes + overall / (overall.sum() + 1)).argmax(axis=1)].astype(float)
    n = votes.sum(axis=1)
    pred[n == 0] = np.nan
    return pd.DataFrame({"id": sub["id"], "real": a, "pred": pred, "n_twins": n})
