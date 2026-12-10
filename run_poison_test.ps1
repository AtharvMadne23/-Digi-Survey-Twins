# Fake-survey-data test for the LLM twins.
# Each prompt shows 5 real matching twins' answers as "similar respondents"; 0, 1, 2, 3 or 5 of
# them are replaced with fake answers (always the last choice). 100 people per question, 1 run.
# Run from E:\435 Digi Twins:  powershell -ExecutionPolicy Bypass -File .\run_poison_test.ps1

foreach ($f in 0, 1, 2, 3, 5) {
    python src\run_llm_twins.py --per-question 100 --runs 1 --context 5 --fake $f --label "ctx5_fake$f"
}
python src\eval_poison.py (Get-ChildItem results\llm_twins_ctx5_fake*_llama3.1-8b.csv).FullName
python src\eval_llm_twins.py results\llm_twins_ctx5_fake0_llama3.1-8b.csv
