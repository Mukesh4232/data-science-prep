# LLM Commonsense Reasoning Benchmark

Can a language model tell when an everyday plan stops making sense after the goal or circumstances change? This MSc project at the University of Liverpool evaluates four model configurations on 40 families of related scenarios. Each family has a baseline, a changed goal and a changed context. Each model answered all 120 variants three times.

![Power BI report showing overall accuracy, triplet adaptation and a model comparison](images/benchmark-overview.png)

## What the benchmark found

| Model configuration | Individual labels correct | Complete triplets correct |
| --- | ---: | ---: |
| Claude Sonnet 5.5 | 95.28% | 85.83% |
| GPT-5 Mini | 94.17% | 83.33% |
| Grok 4.3 | 87.50% | 70.83% |
| Gemini 3.6 Flash | 83.06% | 60.00% |

Across the experiment, 1,296 of 1,440 labels matched the reference (90%). Only 360 of 480 triplets had all three labels correct (75%). These are descriptive results on researcher-authored scenarios. The paired comparison did not establish a clear ordering between Claude and GPT-5 Mini.

For example, one family asks whether connecting two devices with a USB cable is sufficient to transfer a file. Confirming that the cable supports data transfer changes the reference answer. A model can still reasonably ask who initiates the transfer. Inspecting cases like this exposes ambiguity in the benchmark itself.

## Run the offline demo

From this directory, use Python 3.11 or 3.12 and an activated virtual environment. The demo generates simulated responses, scores them and builds a local HTML dashboard. It runs without API keys.

```sh
python -m pip install -r requirements.txt
python data/prepare_benchmark.py
python main.py validate
python -m pytest -q tests
python main.py run --mode mock --families 5 --runs 1 --output outputs/demo.jsonl
python main.py analyze --input outputs/demo.jsonl --allow-mock --out-dir outputs/demo-analysis
python tools/generate_dashboard.py --raw outputs/demo.jsonl --output outputs/demo.html
```

Open `outputs/demo.html` to inspect the simulated responses. The Power BI image above shows the original experiment. The historical response logs are held separately.

## Source

- `data/` rebuilds the 40-family benchmark and verifies its SHA-256 fingerprint.
- `src/commonsense_lab/` contains prompting, parsing, scoring and family-level analysis.
- `tests/` checks scenario controls, prompt construction, label parsing and scoring.
- The four provider scripts record the collection settings. Live calls require your own credentials and may incur charges.
