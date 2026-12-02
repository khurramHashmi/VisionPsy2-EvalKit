import json
import os
import os.path as osp
import re
import zipfile

import pandas as pd

from vlmeval.smp import load
from vlmeval.smp.file import LMUDataRoot
from .image_mcq import ImageMCQDataset

MMIU_REPO = 'FanqingM/MMIU-Benchmark'
MMIU_ZIPS = ['2D-spatial.zip', '3D-spatial.zip', 'Continuous-temporal.zip', 'Discrete-temporal.zip',
             'High-level-obj-semantic.zip', 'High-level-sub-semantic.zip', 'Low-level-semantic.zip']


def build_mmiu_tsv(tsv):
    """Download the authors' release and convert it to a VLMEvalKit MCQ table.

    Rows whose images are missing from the release or whose answer is not one of the
    options are dropped (11 of 11,698), leaving 11,687 questions.
    """
    from huggingface_hub import hf_hub_download
    img_root = osp.join(LMUDataRoot(), 'images', 'MMIU')
    os.makedirs(img_root, exist_ok=True)
    df = pd.read_parquet(hf_hub_download(MMIU_REPO, 'all.parquet', repo_type='dataset'))
    for z in MMIU_ZIPS:
        marker = osp.join(img_root, f'.done_{z}')
        if osp.exists(marker):
            continue
        with zipfile.ZipFile(hf_hub_download(MMIU_REPO, z, repo_type='dataset')) as zf:
            zf.extractall(img_root)
        open(marker, 'w').close()

    rows = []
    opt_re = re.compile(r'^([A-Z])[:.]\s*(.*)$')
    for i, r in df.iterrows():
        opts = {}
        raw = r['options']
        lines = ([str(x) for x in raw] if isinstance(raw, (list, tuple))
                 or type(raw).__name__ == 'ndarray' else str(raw).splitlines())
        for line in lines:
            m = opt_re.match(line.strip())
            if m:
                opts[m.group(1)] = m.group(2)
        # the zips extract as <task_dir>/<file>: drop the category prefix of the parquet paths
        paths = ['/'.join(p.lstrip('./').split('/')[1:]) for p in list(r['input_image_path'])]
        ans = str(r['output']).strip()
        if not all(osp.exists(osp.join(img_root, p)) for p in paths) or not opts or ans not in opts:
            continue
        row = dict(index=i, category=r['task'],
                   hint=str(r['context']).replace('\t', ' ').replace('\n', ' '),
                   question=str(r['question']).replace('\t', ' ').replace('\n', ' '),
                   answer=ans, image_path=json.dumps([osp.join(img_root, p) for p in paths]))
        for k, v in opts.items():
            row[k] = v.replace('\t', ' ').replace('\n', ' ')
        rows.append(row)
    pd.DataFrame(rows).to_csv(tsv, sep='\t', index=False)


class MMIU(ImageMCQDataset):
    """MMIU: Multimodal Multi-image Understanding (ICLR 2025).

    Paper: https://arxiv.org/abs/2408.02718
    Data:  https://huggingface.co/datasets/FanqingM/MMIU-Benchmark
    11,687 multi-image multiple-choice questions over 52 tasks, scored with the standard
    MCQ protocol (exact match, LLM-judge answer extraction as fallback), overall accuracy.
    The table is built from the authors' release on first use.
    """

    TYPE = 'MCQ'
    MODALITY = 'IMAGE'

    DATASET_URL = {'MMIU': 'MMIU.tsv'}
    DATASET_MD5 = {}

    def load_data(self, dataset):
        tsv = osp.join(LMUDataRoot(), f'{dataset}.tsv')
        if not osp.exists(tsv):
            build_mmiu_tsv(tsv)
        return load(tsv)
