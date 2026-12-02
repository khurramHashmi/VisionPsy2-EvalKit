"""Evaluate a VisionPsy2 model on the 26 benchmarks of the model cards.

Normally started by eval/run_eval.sh of the inference repo (qvac-visionpsy2), which passes the
model config, the reference scores and the repo itself:

    visionpsy2-eval --config models.json --inference-repo /path/to/qvac-visionpsy2 \
        --model VisionPsy2-850M --backend vllm [--reference model_card=model_card_scores.json]

Stages (all run by default): prepare (download data) -> infer (model servers or in-process model)
-> score (LLM judge) -> summary (<work-dir>/<run>/scores.csv). Every stage resumes from what is
already on disk, so an interrupted run can simply be started again.
"""
import argparse
import json
import os
import os.path as osp
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from vp2eval import inference_repo
from vp2eval import servers as srv
from vp2eval.catalog import BACKENDS, BENCHMARKS, HEAVY_FIRST, MULTI_IMAGE, load_models, n_shards, run_name
from vp2eval.summary import summarize

FAIL_MSG = 'Failed to obtain answer via API.'


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='JSON file with the models (Hugging Face repos, revisions, GGUF quants)')
    p.add_argument('--model', required=True)
    p.add_argument('--backend', required=True, choices=BACKENDS)
    p.add_argument('--quant', help='GGUF file for --backend llama.cpp, e.g. q4_k_m-imat')
    p.add_argument('--benchmarks', nargs='+', default=list(BENCHMARKS), choices=list(BENCHMARKS),
                   metavar='BENCH', help='default: all (MME gives MME Perception and Cognition)')
    p.add_argument('--stages', nargs='+', default=['prepare', 'infer', 'score', 'summary'],
                   choices=['prepare', 'infer', 'score', 'summary'])
    p.add_argument('--work-dir', default='results')
    p.add_argument('--data-dir', default=os.environ.get('LMUData', osp.expanduser('~/LMUData')),
                   help='where benchmark data is downloaded (default: $LMUData or ~/LMUData)')
    p.add_argument('--gpus', help='comma-separated GPU ids (default: all visible GPUs)')
    p.add_argument('--model-path', help='local checkpoint folder / GGUF file instead of the Hugging Face repo')
    p.add_argument('--reference', action='append', default=[], metavar='NAME=FILE',
                   help='scores to compare with in scores.csv (JSON: model -> vllm / transformers / hf / gguf.<quant>)')
    p.add_argument('--inference-repo', default=None,
                   help='qvac-visionpsy2 checkout that runs the model (default: $VP2_INFERENCE_REPO)')
    p.add_argument('--llama-server', help='llama-server binary (default: the build_cuda build of the inference repo)')
    p.add_argument('--judge-url', help='use running judge server(s) instead of starting one: comma-separated '
                                       'http://host:port/v1/chat/completions URLs serving Qwen/Qwen3.6-27B-FP8')
    p.add_argument('--judge-tp', type=int, default=1, help='GPUs per judge server (default 1, needs >= 48 GB)')
    p.add_argument('--judge-vllm', default=os.environ.get('VP2_JUDGE_VLLM'),
                   help='vllm executable for the judge (default: $VP2_JUDGE_VLLM, else the model servers\' vllm)')
    p.add_argument('--model-vllm', default=os.environ.get('VP2_MODEL_VLLM'),
                   help='vllm executable for the model servers (default: vllm-inference/.venv of the inference repo)')
    p.add_argument('--server-args', default='', help='extra arguments for every model server, e.g. "--image-max-tokens 4096"')
    p.add_argument('--max-parallel', type=int, default=16, help='client processes running at the same time')
    p.add_argument('--api-nproc', type=int, help='requests in flight per client process '
                   '(default: 64 for vllm, 4 for llama.cpp, whose servers run 4 sequences each)')
    p.add_argument('--port-base', type=int, default=23300)
    args = p.parse_args(argv)
    args.models = load_models(args.config)
    if args.model not in args.models:
        p.error(f'--model must be one of {list(args.models)}')
    if args.backend == 'llama.cpp':
        quants = args.models[args.model]['quants']
        if args.quant not in quants:
            p.error(f'--backend llama.cpp needs --quant, one of {quants}')
    elif args.quant:
        p.error('--quant is only used with --backend llama.cpp')
    args.inference_repo = inference_repo.find(args.inference_repo)
    # servers and workers run from other folders: make local paths absolute (Hub repo ids stay as they are)
    for key in ('model_path', 'llama_server', 'model_vllm', 'judge_vllm'):
        path = getattr(args, key)
        if path and osp.exists(osp.expanduser(path)):
            setattr(args, key, osp.abspath(osp.expanduser(path)))
    if args.api_nproc is None:
        args.api_nproc = 4 if args.backend == 'llama.cpp' else 64
    return args


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def gpu_list(args):
    if args.gpus:
        return args.gpus.split(',')
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        return os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    out = subprocess.run(['nvidia-smi', '--list-gpus'], capture_output=True, text=True).stdout
    return [str(i) for i in range(len(out.strip().splitlines()))]


def datasets_of(benchmarks):
    order = {d: i for i, d in enumerate(HEAVY_FIRST)}
    ds = [(b, d) for b in benchmarks for d in BENCHMARKS[b]]
    return sorted(ds, key=lambda x: order.get(x[1], len(order)))


def pred_file(run_dir, run, bench, dataset):
    return osp.join(run_dir, bench, f'{run}_{dataset}.xlsx')


def complete(path):
    if not osp.exists(path):
        return False
    import pandas as pd
    preds = pd.read_excel(path)['prediction'].astype(str)
    return not preds.str.contains(FAIL_MSG, regex=False).any()


def run_tasks(tasks, max_parallel, label):
    """tasks: list of (name, cmd, env, log_file). Each failed task is retried once."""
    def one(t):
        name, cmd, env, log_file = t
        for attempt in (1, 2):
            with open(log_file, 'a') as f:
                rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                    cwd=osp.dirname(log_file)).returncode
            if rc == 0:
                log(f'{label} done: {name}')
                return name, 0
            log(f'{label} failed (attempt {attempt}, rc={rc}): {name}, see {log_file}')
        return name, rc

    with ThreadPoolExecutor(max_parallel) as ex:
        results = list(ex.map(one, tasks))
    return [n for n, rc in results if rc != 0]


def worker_cmd(stage, run, dataset, work_dir, extra=()):
    return [sys.executable, '-m', 'vp2eval.worker', stage, '--run-name', run, '--dataset', dataset,
            '--work-dir', work_dir, *extra]


def resolve_model_files(args):
    """Local paths of the model files, downloading them from Hugging Face when needed."""
    from huggingface_hub import hf_hub_download, snapshot_download
    m = args.models[args.model]
    if args.backend == 'llama.cpp':
        if args.model_path:
            lm = args.model_path
        else:
            lm = hf_hub_download(m['gguf'], f'{args.model}-{args.quant}.gguf', revision=m['gguf_revision'])
        mmproj = hf_hub_download(m['gguf'], f'mmproj-{args.model}-q8.gguf', revision=m['gguf_revision'])
        return lm, mmproj
    if args.model_path:
        return args.model_path, None
    return snapshot_download(m['hf'], revision=m['hf_revision']), None


def stage_prepare(args, run, run_dir, env):
    for bench, dataset in datasets_of(args.benchmarks):
        log(f'prepare {dataset}')
        rc = subprocess.run(worker_cmd('prepare', run, dataset, osp.join(run_dir, bench)), env=env,
                            cwd=run_dir).returncode
        if rc != 0:
            sys.exit(f'could not prepare {dataset}')


def stage_infer(args, run, run_dir, env, gpus):
    todo = [(b, d) for b, d in datasets_of(args.benchmarks) if not complete(pred_file(run_dir, run, b, d))]
    if not todo:
        log('inference: all predictions present')
        return []
    model_path, mmproj = resolve_model_files(args)
    log_dir = osp.join(run_dir, 'logs')

    if args.backend == 'transformers':
        # one torchrun per benchmark: the model is loaded once for all its datasets (CC-OCR: 39)
        failed, by_bench = [], {}
        for bench, dataset in todo:
            by_bench.setdefault(bench, []).append(dataset)
        for bench, datasets in by_bench.items():
            log(f'infer {bench} on GPUs {",".join(gpus)}')
            cmd = [sys.executable, '-m', 'torch.distributed.run', f'--nproc-per-node={len(gpus)}',
                   f'--master-port={args.port_base + 500}',
                   '-m', 'vp2eval.worker', 'infer', '--run-name', run, '--dataset', ','.join(datasets),
                   '--work-dir', osp.join(run_dir, bench), '--backend', 'transformers', '--model-path', model_path,
                   '--inference-repo', args.inference_repo]
            e = dict(env, CUDA_VISIBLE_DEVICES=','.join(gpus))
            failed += run_tasks([(bench, cmd, e, osp.join(log_dir, f'infer_{bench}.log'))], 1, 'infer')
        return failed

    repo = args.inference_repo
    if args.backend == 'llama.cpp':
        llama_server = args.llama_server or inference_repo.llama_server_bin(repo)
        if not osp.exists(llama_server):
            sys.exit(f'llama-server not found at {llama_server}: run llama-cpp-inference/scripts/build.sh '
                     'in the inference repo first')
        servers = srv.start_model_servers(repo, 'llama.cpp', args.model, gpus, args.port_base, log_dir,
                                          lm_file=model_path, mmproj_file=mmproj, llama_server=llama_server,
                                          extra_args=shlex.split(args.server_args))
    else:
        servers = srv.start_model_servers(repo, 'vllm', args.model, gpus, args.port_base, log_dir,
                                          model_path=model_path, vllm_bin=args.model_vllm,
                                          extra_args=shlex.split(args.server_args))
    served_name = args.model                          # serve.sh serves the model under its name
    watchdog = srv.Watchdog(servers, log=log)
    try:
        log(f'waiting for {len(servers)} model server(s)')
        srv.wait_ready(servers)
        watchdog.start()
        urls = ','.join(s.url for s in servers)
        # Large datasets are split over several client processes: one process cannot prepare
        # requests (image decoding / encoding) fast enough to keep the servers busy. A dataset
        # with an earlier partial prediction file is resumed unsplit (only its missing samples).
        tasks, split = [], {}
        for bench, dataset in todo:
            nproc = max(1, args.api_nproc // 2) if dataset in MULTI_IMAGE else args.api_nproc
            extra = ['--backend', args.backend, '--api-base', urls, '--api-nproc', str(nproc), '--served-name', served_name]
            wd = osp.join(run_dir, bench)
            n = 1 if osp.exists(pred_file(run_dir, run, bench, dataset)) else n_shards(dataset)
            if n == 1:
                tasks.append((dataset, worker_cmd('infer', run, dataset, wd, extra), env,
                              osp.join(log_dir, f'infer_{dataset}.log')))
                continue
            split[dataset] = (bench, n)
            for j in range(n):
                tasks.append((f'{dataset} [{j + 1}/{n}]',
                              worker_cmd('infer', run, dataset, wd, extra + ['--shard', f'{j}/{n}']), env,
                              osp.join(log_dir, f'infer_{dataset}_{j}of{n}.log')))
        failed = run_tasks(tasks, args.max_parallel, 'infer')
    finally:
        watchdog.stop()
        srv.stop_all(servers)
    for dataset, (bench, n) in split.items():
        if any(f.startswith(f'{dataset} [') for f in failed):
            continue
        cmd = worker_cmd('merge', run, dataset, osp.join(run_dir, bench), ['--shards', str(n)])
        failed += run_tasks([(dataset, cmd, env, osp.join(log_dir, f'infer_{dataset}.log'))], 1, 'merge')
    return failed


def stage_score(args, run, run_dir, env, gpus):
    todo = [(b, d) for b, d in datasets_of(args.benchmarks) if osp.exists(pred_file(run_dir, run, b, d))]
    log_dir = osp.join(run_dir, 'logs')
    servers = []
    if args.judge_url:
        urls = args.judge_url
    else:
        judge_vllm = args.judge_vllm or args.model_vllm or inference_repo.vllm_bin(args.inference_repo)
        if not judge_vllm:
            sys.exit('vllm not found for the judge: run vllm-inference/scripts/setup.sh in the inference repo, '
                     'or pass --judge-vllm / --judge-url')
        groups = [','.join(gpus[i:i + args.judge_tp]) for i in range(0, len(gpus) - args.judge_tp + 1, args.judge_tp)]
        servers = srv.start_judge(groups, args.port_base + 100, log_dir, judge_vllm)
        urls = ','.join(s.url for s in servers)
    try:
        if servers:
            log(f'waiting for {len(servers)} judge server(s)')
            srv.wait_ready(servers)
        e = dict(env, VP2_JUDGE_API_BASE=urls)
        tasks = [(d, worker_cmd('score', run, d, osp.join(run_dir, b)), e, osp.join(log_dir, f'score_{d}.log'))
                 for b, d in todo]
        return run_tasks(tasks, args.max_parallel, 'score')
    finally:
        srv.stop_all(servers)


def reference_scores(args):
    """{name: {column: score}} for every --reference NAME=FILE that covers this run."""
    refs = {}
    for item in args.reference:
        name, _, path = item.partition('=')
        if not osp.exists(path):
            log(f'reference {name}: {path} not found, not compared')
            continue
        with open(path) as f:
            ref = json.load(f).get(args.model, {})
        scores = ref.get('gguf', {}).get(args.quant) if args.backend == 'llama.cpp' else \
            ref.get(args.backend, ref.get('hf'))
        if scores:
            refs[name] = scores
    return refs


def main(argv=None):
    args = parse_args(argv)
    run = run_name(args.model, args.backend, args.quant)
    run_dir = osp.join(osp.abspath(args.work_dir), run)
    os.makedirs(osp.join(run_dir, 'logs'), exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    env = dict(os.environ, LMUData=osp.abspath(args.data_dir), TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               VLMEVAL_EVAL_NPROC=os.environ.get('VLMEVAL_EVAL_NPROC', str(min(os.cpu_count() or 1, 64))))
    gpus = gpu_list(args)
    log(f'run {run}: {len(args.benchmarks)} benchmarks, GPUs {",".join(gpus)}, results in {run_dir}')

    failed = []
    if 'prepare' in args.stages:
        stage_prepare(args, run, run_dir, env)
    if 'infer' in args.stages:
        failed += stage_infer(args, run, run_dir, env, gpus)
    if 'score' in args.stages:
        failed += stage_score(args, run, run_dir, env, gpus)
    if 'summary' in args.stages:
        df = summarize(run_dir, reference_scores(args))
        log(f'scores written to {osp.join(run_dir, "scores.csv")}\n{df.to_string(index=False)}')
    if failed:
        sys.exit(f'failed datasets (re-run the same command to resume): {sorted(set(failed))}')


if __name__ == '__main__':
    main()
