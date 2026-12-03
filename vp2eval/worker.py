"""Data preparation, inference or scoring of one dataset for one model run.

    python -m vp2eval.worker infer --run-name R --dataset D --work-dir W --backend vllm --api-base URLS
    python -m vp2eval.worker infer ... --shard 0/4           # every 4th sample, into W/shards/
    python -m vp2eval.worker merge ... --shards 4            # shard results -> the prediction file
    torchrun --nproc-per-node N -m vp2eval.worker infer ... --backend transformers --model-path P
    python -m vp2eval.worker score --run-name R --dataset D --work-dir W --judge-nproc 16
"""
import argparse
import datetime
import glob
import os
import os.path as osp
import shutil
import sys

from vp2eval.catalog import MAX_NEW_TOKENS

JUDGE_NAME = 'qwen3.6-27b'
FAIL_MSG = 'Failed to obtain answer via API.'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'infer', 'merge', 'score'])
    p.add_argument('--run-name', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--work-dir', required=True)
    p.add_argument('--backend', choices=['vllm', 'transformers', 'llama.cpp'])
    p.add_argument('--model-path', help='HF repo id or local folder (transformers backend)')
    p.add_argument('--inference-repo', help='qvac-visionpsy2 checkout (transformers backend)')
    p.add_argument('--served-name', default='visionpsy2', help='model name the server answers to')
    p.add_argument('--api-base', help='comma-separated /v1/chat/completions URLs (server backends)')
    p.add_argument('--api-nproc', type=int, default=32)
    p.add_argument('--shard', help='j/n: infer only samples j, j+n, j+2n, ... (server backends)')
    p.add_argument('--shards', type=int, help='merge: number of shards')
    p.add_argument('--judge-nproc', type=int, default=16)
    return p.parse_args()


def shard_dir(work_dir, dataset, j, n):
    return osp.join(work_dir, 'shards', f'{dataset}_{j}of{n}')


def build_model(args):
    if args.backend == 'transformers':
        from vlmeval.vlm import VisionPsy2HF
        return VisionPsy2HF(args.model_path, inference_repo=args.inference_repo, max_new_tokens=MAX_NEW_TOKENS)
    from vlmeval.api import GPT4V
    return GPT4V(model=args.served_name, api_base=args.api_base, temperature=0, max_tokens=MAX_NEW_TOKENS,
                 retry=6, timeout=300, enable_thinking=False)


def infer_shard(args):
    """Predictions for one shard, kept as {index: prediction} in <work_dir>/shards/."""
    from vlmeval.dataset import build_dataset
    from vlmeval.inference import infer_data
    from vlmeval.smp import dump, load
    j, n = (int(x) for x in args.shard.split('/'))
    wd = shard_dir(args.work_dir, args.dataset, j, n)
    os.makedirs(wd, exist_ok=True)
    out_file = osp.join(wd, 'predictions.pkl')
    if osp.exists(out_file):        # retry unanswered samples of an earlier attempt
        dump({k: v for k, v in load(out_file).items() if FAIL_MSG not in str(v)}, out_file)
    dataset = build_dataset(args.dataset)
    dataset.data = dataset.data.iloc[j::n]
    infer_data(build_model(args), model_name=args.run_name, work_dir=wd, dataset=dataset, out_file=out_file,
               api_nproc=args.api_nproc, retry_failed=True)


def merge(args):
    """Write the prediction file from the shard results, exactly as an unsharded run writes it."""
    from vlmeval.dataset import build_dataset
    from vlmeval.smp import dump, get_pred_file_path, load
    res = {}
    for j in range(args.shards):
        res.update(load(osp.join(shard_dir(args.work_dir, args.dataset, j, args.shards), 'predictions.pkl')))
    data = build_dataset(args.dataset).data
    missing = [x for x in data['index'] if x not in res]
    assert not missing, f'{len(missing)} samples have no prediction'
    data['prediction'] = [str(res[x]) for x in data['index']]
    if 'image' in data:
        data.pop('image')
    dump(data, get_pred_file_path(args.work_dir, args.run_name, args.dataset))
    for d in glob.glob(osp.join(args.work_dir, 'shards', f'{args.dataset}_*of{args.shards}')):
        shutil.rmtree(d)


def infer(args):
    import torch
    import torch.distributed as dist
    from vlmeval.dataset import build_dataset
    from vlmeval.inference import infer_data_job
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    if world > 1:
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        dist.init_process_group(backend='nccl', timeout=datetime.timedelta(hours=3))
    # transformers' device_map would shard the model over ranks when WORLD_SIZE is visible
    ws = os.environ.pop('WORLD_SIZE', None)
    model = build_model(args)
    if ws:
        os.environ['WORLD_SIZE'] = ws
    # --dataset may list several datasets (comma-separated): the model is loaded once for all
    for name in args.dataset.split(','):
        if world > 1:
            if rank == 0:      # rank 0 downloads / prepares the data first
                build_dataset(name)
            dist.barrier()
        infer_data_job(model, work_dir=args.work_dir, model_name=args.run_name, dataset=build_dataset(name),
                       api_nproc=args.api_nproc, retry_failed=True)
    if world > 1:
        dist.destroy_process_group()


def score(args):
    from vlmeval.dataset import build_dataset
    from vlmeval.smp import get_pred_file_path, load
    pred = get_pred_file_path(args.work_dir, args.run_name, args.dataset)
    if not os.path.exists(pred):
        sys.exit(f'no predictions for {args.dataset}: {pred}')
    n_fail = int(load(pred)['prediction'].astype(str).str.contains(FAIL_MSG, regex=False).sum())
    if n_fail:
        print(f'{args.dataset}: {n_fail} unanswered samples are scored as wrong', flush=True)
    dataset = build_dataset(args.dataset)
    judge_kwargs = dict(model=JUDGE_NAME, nproc=args.judge_nproc, verbose=False, retry=6, timeout=600)
    result = dataset.evaluate(pred, **judge_kwargs)
    print(f'{args.dataset} done:\n{result}', flush=True)


def main():
    args = parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    if args.stage == 'prepare':
        from vlmeval.dataset import build_dataset
        assert build_dataset(args.dataset) is not None, args.dataset
    elif args.stage == 'infer':
        infer_shard(args) if args.shard else infer(args)
    elif args.stage == 'merge':
        merge(args)
    else:
        score(args)


if __name__ == '__main__':
    main()
