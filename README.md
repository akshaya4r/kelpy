# Kelpy

Modality-agnostic drift detection, agent-first.

Kelpy answers one question: **is this system behaving differently than it did
before?** It works on any stream that can be turned into features: agent traces
today, image embeddings in the vision bench, and sensor streams later. Only the
adapter changes. The engine stays the same.

## How it works

```
raw data ──adapter──▶ FeatureFrame ──▶ DriftDetector ──▶ StreamMonitor ──▶ alarm + explanation
(traces, images, ...)  numeric | embedding | categorical groups
```

| group kind | example | test | attribution |
|---|---|---|---|
| `numeric` | steps per run, tokens; latency (report-only) | per-feature KS, Bonferroni | which metric moved |
| `embedding` | image / text embeddings | MMD (RBF, PCA fitted on held-out reference half, permutation p-value) | which principal directions moved |
| `categorical` | tool-call bigrams, error markers | chi-square on token totals plus the largest per-token change in counts per run (2 × the smaller p); p-values by shuffling whole runs | which transitions changed, unseen ones named |

Group p-values are Bonferroni-combined. A group built with `alarm=False` is
tested and shown in every report but left out of that decision. `StreamMonitor` slides a window over the
stream and alarms only after `patience` consecutive positive checks, which keeps
false alarms from repeated testing in check.

Kelpy is **label-free**: it never uses success rates or ground truth.

## Benchmarks

Both benches compare Kelpy with a **dashboard baseline**: z-test alerts on the
scalar metrics a team would chart in a tracing tool today. The baseline is
deliberately generous because it gets labels (success rate, accuracy).

### Agent bench (`kelpy.bench.agent`)

A tool-using smolagents `ToolCallingAgent` in a deterministic mock shop (7 tools,
5 task types with automatically scored answers). There is no LLM user simulator,
so all compute goes to the agent under test. Six conditions, each with drift
switched on at a known episode:

| condition | real-world cause it mimics |
|---|---|
| `none` | control: measures false alarms |
| `model_swap` | provider swaps or updates the model behind the same endpoint |
| `prompt_edit` | someone edits the system instructions |
| `tool_schema` | API change: renamed parameter, vaguer description |
| `tool_failure` | a downstream service starts failing intermittently (503s) |
| `input_shift` | users ask different things, in German |

### Vision bench (`kelpy.bench.vision`)

CIFAR-10-C (19 corruptions × 5 severities) embedded with a frozen ImageNet
ResNet-18. The engine and monitor settings are **the same as in the agent bench**.
The baseline is a linear probe's accuracy and confidence.

## Quick start (Apple Silicon, 16 GB)

```bash
git clone <this repo> && cd kelpy
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[agent,vision,dev]"
pytest -q                       # ~10 s; needs no model, GPU or downloads
python -m kelpy.bench.vision.digits_smoke   # 3 s vision sanity check
```

**Agent bench**, local LLMs via [Ollama](https://ollama.com):

```bash
ollama pull qwen2.5:7b && ollama pull qwen2.5:3b
# The agent's prompt plus tool schemas outgrow Ollama's default context window:
OLLAMA_CONTEXT_LENGTH=8192 ollama serve   # keep this running in its own terminal
# Pilot first: is the 7B model good enough at tool calling?
python -m kelpy.bench.agent.run --drift none --n 20 --out runs/pilot.jsonl
python -c "import json; e=[json.loads(l) for l in open('runs/pilot.jsonl')]; print(sum(x['success'] for x in e)/len(e))"
# If the pilot success rate is decent (say > 50%), run everything overnight:
bash scripts/run_agent_bench.sh
```

Optional extras:
- `--text-embeddings` in `kelpy.bench.agent.evaluate` adds an answer-text embedding group (`pip install -e ".[text]"`).
- `--phoenix-project kelpy` in `kelpy.bench.agent.run` also sends OpenInference traces to Phoenix (`pip install -e ".[phoenix]"`). Kelpy itself doesn't need Phoenix: it reads its own JSONL, or spans via `kelpy.adapters.openinference`.

**Vision bench:**

```bash
python -m kelpy.bench.vision.cifar10c prepare --data data/   # ~3 GB download, a few minutes of embedding on MPS
python -m kelpy.bench.vision.cifar10c evaluate --data data/ --out results/vision
```

Results are written to `results/*/summary.md` and `scores.csv`.

## Status so far

- **Engine:** 17 tests pass, including a false-alarm check on no-drift streams.
- **Vision smoke test** (8×8 digits, raw pixels, no backbone): Kelpy caught 87% of
  corruption conditions with 0% false alarms on clean streams. The labelled
  dashboard baseline caught 67%, with 10% false alarms.
- **Agent bench:** the pipeline is verified end to end with a scripted stand-in
  model. **Real results need the Ollama runs.** Scripted-model numbers say nothing
  about real agents.

## Known limitations (next steps)

- **The tests are classical** (KS, MMD, chi-square). They make a strong baseline
  engine but no moat yet. The research bet is a learned, shift-aware detector on
  top of this interface.
- **Embedding attribution** only names principal components. Mapping them back to
  something human-readable (example images or texts per direction) is open work.
- **Latency** reacts to infrastructure noise as well as agent behaviour, so for
  agents it is a report-only group (`latency`): a change shows up in the
  explanation as "also changed (report only)" but never raises an alarm, so a
  real backend slowdown alone will not page anyone. Shuffled-run checks cannot see this kind of
  slowdown; only runs recorded in order show it. In the 7 Dec `input_shift`
  run the model ran ~3x slower for episodes 70-109, inside the reference.
- **Ollama is reached through its OpenAI-compatible endpoint** (`/v1`) so tool calls are native.
  LiteLLM's `ollama_chat` route fell back to prompt-based JSON that 7B models garble.
- **Small local models** (7B) are weaker tool users than production API models.
  Validate the final results on a small API-model run.
