# VisionPsy2-EvalKit

Benchmark evaluation code for the **VisionPsy2** vision-language models: a trimmed copy of
[VLMEvalKit](https://github.com/open-compass/VLMEvalKit) (Apache-2.0) that keeps only the 26
benchmarks of the VisionPsy2 model cards, plus a launcher (`vp2eval/`) that runs a model, the LLM
judge and the scoring.

**To evaluate VisionPsy2, use the `eval/` folder of the inference repo,
[qvac-visionpsy2](https://github.com/tether-ai-research/qvac-visionpsy2).** It installs this
package at a pinned commit (`pip install ".[eval]"`), holds the model configs and the model-card
scores, and documents setup, usage and the evaluation protocol. This repository is the library
behind it.

## What is here

| Path | Content |
|---|---|
| `vlmeval/` | VLMEvalKit, reduced to the model-card benchmarks, their scorers and an OpenAI-compatible client; changes listed in [NOTICE](NOTICE) |
| `vlmeval/vlm/visionpsy2_hf.py` | in-process transformers backend (runs the inference repo's `hf-inference/usage_inference.py`) |
| `vp2eval/run.py` | launcher, installed as `visionpsy2-eval`: prepare data, run the model, score, summarize |
| `vp2eval/servers.py` | model servers (the inference repo's `serve.sh`), the judge server, a watchdog |
| `vp2eval/catalog.py` | benchmark list, backends, sharding of large benchmarks |
| `vp2eval/summary.py` | headline score of every benchmark -> `scores.csv` |
| `vp2eval/judge/` | judge chat template (thinking disabled) |

The model is never run by this package itself: vLLM and llama.cpp are started with the inference
repo's `serve.sh` scripts and transformers through its `hf-inference/usage_inference.py`.

## Development

```bash
pip install -e .            # into the inference repo's vllm-inference/.venv
visionpsy2-eval --config <models.json> --inference-repo <qvac-visionpsy2> \
    --model VisionPsy2-490M --backend vllm --benchmarks MMStar POPE
```

`--config` is a JSON file with a `models` entry (Hugging Face repo and revision, GGUF repo,
revision and quantizations per model); the inference repo's `eval/models.json` is the one used for
the model cards. `visionpsy2-eval --help` lists all options.

After a change here, update the pinned commit in the inference repo's `pyproject.toml`.

## License

Apache-2.0, see [LICENSE](LICENSE). Derived from
[VLMEvalKit](https://github.com/open-compass/VLMEvalKit) (Copyright 2023 VLMEvalKit Authors); see
[NOTICE](NOTICE) for what was changed.
