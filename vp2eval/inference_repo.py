"""The VisionPsy2 inference repo (github.com/tether-ai-research/qvac-visionpsy2) that runs the model.

The evaluated model is always served or loaded by that repo's own code: vllm-inference/scripts/serve.sh,
llama-cpp-inference/scripts/serve.sh and hf-inference/usage_inference.py. This kit adds the benchmarks,
the request client, the judge and the scoring. The repo's eval/run_eval.sh passes its own location;
otherwise it is taken from --inference-repo or $VP2_INFERENCE_REPO.
"""
import importlib.util
import os
import os.path as osp
import shutil


def is_inference_repo(path):
    return all(osp.isdir(osp.join(path, d)) for d in ('vllm-inference', 'llama-cpp-inference', 'hf-inference'))


def find(explicit=None):
    path = explicit or os.environ.get('VP2_INFERENCE_REPO')
    if not path or not is_inference_repo(path):
        raise SystemExit(f'VisionPsy2 inference repo not found ({path!r}): run eval/run_eval.sh of qvac-visionpsy2, '
                         'or pass --inference-repo')
    return osp.abspath(path)


def vllm_serve(repo):
    return osp.join(repo, 'vllm-inference', 'scripts', 'serve.sh')


def llama_serve(repo):
    return osp.join(repo, 'llama-cpp-inference', 'scripts', 'serve.sh')


def vllm_bin(repo):
    """vllm of the venv that vllm-inference/scripts/setup.sh creates, else the one on PATH."""
    venv = osp.join(repo, 'vllm-inference', '.venv', 'bin', 'vllm')
    return venv if osp.exists(venv) else shutil.which('vllm')


def llama_server_bin(repo):
    """llama-server built by llama-cpp-inference/scripts/build.sh (CUDA build)."""
    return osp.join(repo, 'llama-cpp-inference', 'llama.cpp', 'build_cuda', 'bin', 'llama-server')


def hf_module(repo):
    """hf-inference/usage_inference.py as a module (load_model, generate)."""
    path = osp.join(repo, 'hf-inference', 'usage_inference.py')
    spec = importlib.util.spec_from_file_location('vp2_usage_inference', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
