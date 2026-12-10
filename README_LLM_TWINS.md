# LLM twins, version 3

The LLM twins now use the same 8 fields and 5 test questions as the matching twins, so the two can be compared on exactly the same people.

## What changed from version 2
- **Profile:** sex, age bracket (18-33, 34-59, 60+), race, education (highest degree), US-born, married or not, religion, political views. Region, party and Hispanic origin are gone.
- **Questions:** bigger voting problem (voteprob), abortion for any reason (abany + abanyg), welfare spending (natfare), credit score choices vs circumstances (credchoice), legalize marijuana (grass + grassv + grassnv).
- **Sample:** 200 random respondents per question (seed 435) from everyone with all 8 fields who answered. No sample.csv or questions.csv needed.
- **Parser:** the reply must start with a valid letter. "Based on..." no longer counts as B.
- **Refusals:** any unparsed reply that says cannot, sorry, unable and so on is flagged.
- **New tests:** a prompt-injection run (`--inject`) and a temperature-0 run for reproducibility.
- **Scoring:** eval_llm_twins.py scores the run with the report's rubric and compares it with the matching twins on the same pairs.

## Setup
The scripts read `Data\GSS2024.dta` in this folder (`E:\435 Digi Twins\Data\GSS2024.dta`). For a file elsewhere, pass `--data <path>`.

```
pip install pandas numpy pyreadstat ollama tqdm fairlearn
ollama pull llama3.1:8b
```

## Run (from this folder)
```
python src/run_llm_twins.py --dry-run
python src/run_llm_twins.py
python src/eval_llm_twins.py results/llm_twins_llama3.1-8b.csv
```

Optional extra tests:
```
python src/run_llm_twins.py --temperature 0 --label t0
python src/run_llm_twins.py --per-question 100 --runs 1 --inject --label inject
python src/eval_llm_twins.py results/llm_twins_llama3.1-8b.csv --inject results/llm_twins_inject_llama3.1-8b.csv
```

Fake-survey-data test (about 2,500 calls, a few minutes):
```
powershell -ExecutionPolicy Bypass -File .\run_poison_test.ps1
```
Each prompt shows the real answers of 5 of the person's matching twins as "similar respondents", with 0, 1, 2, 3 or 5 of them replaced by fake answers (always the last choice). `eval_poison.py` reports, for each level, accuracy and how often the model followed the fakes. The 0-fake run also shows whether real survey context makes the LLM twins more accurate.

The main run is 1,000 respondent-question pairs x 3 runs = 3,000 calls. If a run stops, rerun the same command and it picks up where it left off. Use `--per-question 50` for a quick first pass.

## Files
- `src/twins_common.py`: fields, questions, GSS loading, matching-twin predictor
- `src/run_llm_twins.py`: asks the model, writes results/llm_twins_*.csv
- `src/eval_llm_twins.py`: scores a run, writes results/*_eval.json
- `src/eval_poison.py`: scores the fake-survey-data runs, writes results/poison_test_*.csv/json
- `run_poison_test.ps1`: runs the whole fake-survey-data test
