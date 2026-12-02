import os
import os.path as osp
import warnings

import torch
import torch.distributed as dist
from tqdm import tqdm

from vlmeval.smp import dump, get_logger, get_pred_file_path, get_rank_and_world_size, load
from vlmeval.utils import track_progress_rich

logger = get_logger(__name__)
FAIL_MSG = 'Failed to obtain answer via API.'


def infer_data_api(model, work_dir, model_name, dataset, index_set=None, api_nproc=4, retry_failed=True):
    """Inference through an OpenAI-compatible server: api_nproc requests in flight."""
    rank, world_size = get_rank_and_world_size()
    assert rank == 0 and world_size == 1
    dataset_name = dataset.dataset_name
    data = dataset.data
    if index_set is not None:
        data = data[data['index'].isin(index_set)]

    assert getattr(model, 'is_api', False)
    if hasattr(model, 'set_dump_image'):
        model.set_dump_image(dataset.dump_image)

    lt, indices = len(data), list(data['index'])
    index_str_to_orig = {str(i): i for i in indices}
    structs = [dataset.build_prompt(data.iloc[i]) for i in range(lt)]

    out_file = f'{work_dir}/{model_name}_{dataset_name}_checkpoint.pkl'
    res = {}
    if osp.exists(out_file):
        res = load(out_file)
        if retry_failed:
            res = {k: v for k, v in res.items() if FAIL_MSG not in v}
        logger.info(f'Reuse {len(res)} inference results from previous run.')

    structs = [s for i, s in zip(indices, structs) if str(i) not in res]
    indices = [i for i in indices if str(i) not in res]
    structs = [dict(message=struct, dataset=dataset_name) for struct in structs]

    if len(structs):
        str_indices = [str(i) for i in indices]
        track_progress_rich(model.generate, structs, nproc=api_nproc, chunksize=api_nproc, save=out_file,
                            keys=str_indices)

    if osp.exists(out_file):
        res = load(out_file)
    result = {index_str_to_orig[k]: v for k, v in res.items() if k in index_str_to_orig}
    if index_set is not None:
        result = {k: v for k, v in result.items() if k in index_set}
    return result


def infer_data(model, model_name, work_dir, dataset, out_file, verbose=False, api_nproc=4, retry_failed=True):
    dataset_name = dataset.dataset_name
    prev_file = f'{work_dir}/{model_name}_{dataset_name}_PREV.pkl'
    res = load(prev_file) if osp.exists(prev_file) else {}
    if osp.exists(out_file):
        res.update(load(out_file))

    rank, world_size = get_rank_and_world_size()
    full = dataset.data
    sheet_indices = list(range(rank, len(full), world_size))
    data = full.iloc[sheet_indices]
    data_indices = [i for i in data['index']]

    if all(idx in res for idx in data['index']):
        res = {k: res[k] for k in data_indices}
        dump(res, out_file)
        return model

    data = data[~data['index'].isin(res)]
    lt = len(data)

    if getattr(model, 'is_api', False):
        indices = list(data['index'])
        supp = infer_data_api(
            model=model, work_dir=work_dir, model_name=model_name, dataset=dataset,
            index_set=set(indices), api_nproc=api_nproc, retry_failed=retry_failed)
        for idx in indices:
            assert idx in supp
        res.update(supp)
        res = {k: res[k] for k in data_indices}
        dump(res, out_file)
        return model

    model.set_dump_image(dataset.dump_image)
    for i in tqdm(range(lt), desc=f'Infer {model_name}/{dataset_name}, Rank {rank}/{world_size}'):
        idx = data.iloc[i]['index']
        if idx in res:
            continue
        struct = dataset.build_prompt(data.iloc[i])
        # A sample the model cannot process (e.g. out of memory on a huge image) is recorded as
        # unanswered and scored wrong, the same as a request a server rejects.
        try:
            response = model.generate(message=struct, dataset=dataset_name)
        except RuntimeError as err:
            torch.cuda.synchronize()
            warnings.warn(f'{type(err)} {str(err)}')
            response = f'{FAIL_MSG}: {type(err)} {str(err)}'
        torch.cuda.empty_cache()
        if verbose:
            print(response, flush=True)
        res[idx] = response
        if (i + 1) % 10 == 0:
            dump(res, out_file)

    res = {k: res[k] for k in data_indices}
    dump(res, out_file)
    return model


def infer_data_job(model, work_dir, model_name, dataset, verbose=False, api_nproc=4, retry_failed=True):
    """Run (or resume) inference for one dataset and write the prediction file."""
    rank, world_size = get_rank_and_world_size()
    dataset_name = dataset.dataset_name
    result_file = get_pred_file_path(work_dir, model_name, dataset_name, use_env_format=True)

    prev_file = f'{work_dir}/{model_name}_{dataset_name}_PREV.pkl'
    if osp.exists(result_file):
        if rank == 0:
            data = load(result_file)
            results = {k: v for k, v in zip(data['index'], data['prediction'])}
            if retry_failed:
                results = {k: v for k, v in results.items() if FAIL_MSG not in str(v)}
            dump(results, prev_file)
        if world_size > 1:
            dist.barrier()

    tmpl = osp.join(work_dir, '{}' + f'{world_size}_{dataset_name}.pkl')
    out_file = tmpl.format(rank)

    model = infer_data(
        model=model, work_dir=work_dir, model_name=model_name, dataset=dataset,
        out_file=out_file, verbose=verbose, api_nproc=api_nproc, retry_failed=retry_failed)
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        data_all = {}
        for i in range(world_size):
            data_all.update(load(tmpl.format(i)))

        data = dataset.data
        for x in data['index']:
            assert x in data_all
        data['prediction'] = [str(data_all[x]) for x in data['index']]
        if 'image' in data:
            data.pop('image')

        dump(data, result_file)
        for i in range(world_size):
            os.remove(tmpl.format(i))
        checkpoint_file = f'{work_dir}/{model_name}_{dataset_name}_checkpoint.pkl'
        if osp.exists(checkpoint_file):
            os.remove(checkpoint_file)
        if osp.exists(prev_file):
            os.remove(prev_file)
    if world_size > 1:
        dist.barrier()
    return model
