# SafeLoop: AST-Guided Static Analysis Feedback Framework for Vulnerability Repair in LLM-Generated Code

Official artifact package containing the SafeLoop repair pipeline, AST-guided diagnostic verbalizer, hierarchical dual-objective rollback gate, offline Semgrep taint-analysis judge, normalized benchmark tasks, figure-generation scripts, and experimental CSV logs.

## Repository Structure

```text
.
├── .env.example                                 # API key template (copy to .env)
├── requirements.txt                             # Python dependencies
└── Experiments/
    ├── safeloop_pipeline.py                     # Core SafeLoop framework (AST slicer, fitness, rollback gate, early-stopping)
    ├── semgrep_judge.py                         # Independent offline Semgrep external judge (batched)
    ├── semgrep_python_security.yaml             # 15-rule offline Python security & CWE-89 taint ruleset
    ├── run_experiment.py                        # 5/6-method ablation runner with CSV checkpoint/resume
    ├── prepare_dataset.py                       # AST normalizer & placeholder-import shim generator
    ├── plot_results.py                          # Reproduces Fig. 3 & Fig. 4 directly from CSV logs
    ├── plot_architecture.py                     # Reproduces Fig. 2 (SafeLoop architecture diagram)
    ├── data/
    │   ├── sample_tasks.json                    # Classic CWE Pilot (5 canonical Python tasks)
    │   └── python_security_eval.json            # Normalized PythonSecurityEval (458 executable tasks)
    └── results/
        ├── pilot_metrics.csv                    # Classic Pilot (Qwen-2.5-Coder-32B-Instruct, N=5)
        ├── pilot_v2_gemini35.csv                # Classic Pilot v2 + Semgrep Judge (Gemini-3.5-Flash-Lite, N=5)
        ├── pse_458_gemini.csv                   # Preliminary binary-gate PSE run (Gemini-3.1-Flash-Lite, N=89)
        └── pse_458_v2_gemini35.csv              # Full 5-method Ablation + Semgrep Judge (Gemini-3.5-Flash-Lite, N=96 matched)
```

## Quick Start & Offline Verification (Zero API Cost)

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run offline unit & end-to-end self-checks (Bandit + pytest + Semgrep taint judge):**
   ```bash
   python Experiments/safeloop_pipeline.py
   python Experiments/semgrep_judge.py --self-check
   python Experiments/run_experiment.py --self-test
   ```

## Reproducing Paper Experiments

1. **Configure API credentials:**
   Copy `.env.example` to `.env` and set either `GEMINI_API_KEY` (Google AI Studio) or `OPENAI_API_KEY` (+ optional `OPENAI_BASE_URL` for OpenRouter / vLLM / Ollama).

2. **Run Classic CWE Pilot v2 (5 tasks, all methods + Semgrep judge):**
   ```bash
   python Experiments/run_experiment.py \
     --input Experiments/data/sample_tasks.json \
     --output Experiments/results/pilot_repro.csv \
     --model gemini-3.5-flash-lite \
     --methods all \
     --early-stop 2
   ```

3. **Run PythonSecurityEval 5-method ablation (`Zero-Shot`, `Self-Debug`, `Raw-Feedback`, `Raw-Feedback+Rollback`, `SafeLoop`):**
   ```bash
   python Experiments/run_experiment.py \
     --input Experiments/data/python_security_eval.json \
     --output Experiments/results/pse_repro.csv \
     --model gemini-3.5-flash-lite \
     --methods default \
     --early-stop 2 \
     --delay 1.0
   ```
   *Note:* Per-task CSV checkpointing and automatic resume are enabled by default. Use `--in-loop-semgrep` to additionally combine Semgrep with Bandit inside SafeLoop iterations, or `--no-semgrep-judge` to disable external Semgrep judging.

## Reproducing Paper Figures

```bash
python Experiments/plot_architecture.py
python Experiments/plot_results.py
```

## Summary of Released Experimental Results

| Benchmark (Model) | Method | `pass@1` | Bandit `sec@1` | Semgrep `SG-sec@1` | Bandit VRR | Semgrep VRR | Reg. Rate | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classic Pilot (`N=5`, Qwen-2.5-32B) | Zero-Shot | 80.0% | 40.0% | — | 0.0% | — | 0.0% | — |
| | Raw-Feedback | 60.0% | 60.0% | — | 60.0% | — | 25.0% | — |
| | **SafeLoop (Ours)** | **100.0%** | **80.0%** | — | **60.0%** | — | **0.0%** | — |
| Classic Pilot v2 (`N=5`, Gemini-3.5-FL) | Zero-Shot / Self-Debug | 100.0% | 60.0% | 80.0% | 0.0% | 0.0% | 0.0% | 167 |
| | Raw-Feedback | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 509 |
| | Raw-FB+Rollback | 100.0% | 100.0% | 80.0% | 100.0% | 0.0% | 0.0% | 563 |
| | **SafeLoop (Ours)** | **100.0%** | 80.0% | **100.0%** | 33.3% | **100.0%** | **0.0%** | **512** |
| PythonSecurityEval v2 (`N=96` matched, | Zero-Shot | 14.6% | 5.2% | 5.2% | 0.0% | 0.0% | 0.0% | 360 |
| Gemini-3.5-Flash-Lite) | Self-Debug | 33.3% | 12.5% | 12.5% | 0.0% | 1.8% | 0.0% | 1,762 |
| | Raw-Feedback | 7.3% | 5.2% | 3.1% | 70.2% | 27.3% | 57.1% | 1,421 |
| | Raw-FB+Rollback | 32.3% | 12.5% | 12.5% | 9.5% | 3.6% | 0.0% | 2,159 |
| | **SafeLoop (Ours)** | **34.4%** | **12.5%** | **12.5%** | 7.1% | **3.6%** | **0.0%** | **2,291** |
