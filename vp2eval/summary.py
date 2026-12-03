"""Headline score of every benchmark, read from the files the scorers wrote.

Each benchmark reports its own headline metric on a 0-100 scale (higher is better); MME is
reported as two numbers (perception and cognition), CC-OCR as the mean over its 39 subsets.
"""
import glob
import json
import os.path as osp
import re

import pandas as pd

from vp2eval.catalog import BENCHMARKS, CCOCR_SUBSETS

COLUMNS = ['MMStar', 'MMBench_DEV_EN_V11', 'MME-P', 'MME-C', 'SEEDBench_IMG', 'MMMU_DEV_VAL', 'AI2D_TEST',
           'ScienceQA_TEST', 'BLINK', 'MathVista_MINI', 'MMVet', 'MM-IFEval', 'POPE', 'RealWorldQA',
           'TextVQA_VAL', 'DocVQA_VAL', 'InfoVQA_VAL', 'ChartQA_TEST', 'OCRBench', 'OCRBench_v2', 'OmniDocBench',
           'MME-RealWorld', 'MUIRBench', 'CCOCR', 'MMIU', 'BabyVision']


def pct(v):
    """Accuracies are written as 0-1 or 0-100; report 0-100."""
    v = float(v)
    return v * 100 if v <= 1.0001 else v


def _one(d, pattern):
    fs = sorted(glob.glob(osp.join(d, pattern)))
    return fs[-1] if fs else None


def _overall_acc(f, key='Overall_judge'):
    d = pd.read_csv(f)
    cols = set(d.columns)
    if 'split' in cols and ({'Strict', 'LLM_judge'} & cols):   # LLM-judge rescored VQA benchmarks
        row = d[d['split'].astype(str) == 'Overall']
        row = row if len(row) else d.iloc[[0]]
        for k in ('LLM_judge', 'Strict'):
            if k in cols and pd.notna(row[k].iloc[0]):
                return pct(row[k].iloc[0])
    if 'split' in cols and len(d) > 1:                         # MMMU: the validation split
        d = d[d['split'].astype(str).str.lower().str.startswith('val')]
    for k in (key, 'Overall'):
        if k in d.columns and pd.notna(d[k].iloc[0]):
            return pct(d[k].iloc[0])
    return None


def bench_scores(bench_dir, bench):
    """{column: score} for one benchmark folder; empty when it has not been scored."""
    d = bench_dir
    try:
        if bench == 'MME':
            f = _one(d, '*_MME_score.csv')
            if not f:
                return {}
            r = pd.read_csv(f).iloc[0]
            return {'MME-P': float(r['perception']) / 20, 'MME-C': float(r['reasoning']) / 8}
        if bench == 'OCRBench':
            f = _one(d, '*_OCRBench_score.json')
            if not f:
                return {}
            j = json.load(open(f))
            j = j.get('LLM_judge') or j.get('Strict') or j
            return {bench: float(j.get('Final Score_judge', j.get('Final Score'))) / 10}
        if bench in ('MMVet', 'MathVista_MINI'):
            f = _one(d, f'*_{bench}_*score.csv')
            if not f:
                return {}
            t = pd.read_csv(f)
            row = t[t[t.columns[0]].astype(str) == 'Overall']
            return {bench: pct(row['acc'].iloc[0])}
        if bench == 'MM-IFEval':
            f = _one(d, '*_MM-IFEval_*score.csv')
            return {bench: pct(pd.read_csv(f)['overall_accuracy'].iloc[0])} if f else {}
        if bench == 'POPE':
            f = _one(d, '*_POPE_score.csv')
            if not f:
                return {}
            t = pd.read_csv(f)
            return {bench: pct(t[t['split'] == 'Overall']['Overall'].iloc[0])}
        if bench == 'MME-RealWorld':
            f = _one(d, '*_MME-RealWorld_rating.json')
            return {bench: pct(json.load(open(f))['Overall'])} if f else {}
        if bench == 'OCRBench_v2':
            f = _one(d, '*_OCRBench_v2_score.json')
            return {bench: pct(json.load(open(f))['English Overall Score'])} if f else {}
        if bench == 'OmniDocBench':
            f = _one(d, '*_OmniDocBench_overall.xlsx')
            return {bench: (1 - float(pd.read_excel(f).iloc[0]['overall_EN'])) * 100} if f else {}
        if bench == 'CCOCR':
            vals = []
            for sub in CCOCR_SUBSETS:
                f = _one(d, f'*_{sub}_comprehensive_eval.json')
                if not f:
                    return {}
                for v in (json.load(open(f)).get('summaries') or {}).values():
                    s = v.get('macro_f1_score', v.get('score', v.get('acc')))
                    if s is not None:
                        vals.append(pct(s))
                        break
            return {bench: sum(vals) / len(vals)} if len(vals) == len(CCOCR_SUBSETS) else {}
        if bench == 'BabyVision':
            f = _one(d, '*_BabyVision_diag.csv')
            return {bench: float(pd.read_csv(f)['Overall_lenient'].iloc[0])} if f else {}
        dataset = BENCHMARKS[bench][0]
        f = _one(d, f'*_{dataset}_acc.csv')
        if not f:
            return {}
        v = _overall_acc(f)
        return {bench: v} if v is not None else {}
    except Exception as err:
        print(f'[summary] {bench}: could not read scores ({type(err).__name__}: {err})')
        return {}


def summarize(run_dir, references=None):
    """Write <run_dir>/scores.csv, with a column and a delta for every {name: {column: score}} reference."""
    scores = {}
    for bench in BENCHMARKS:
        scores.update(bench_scores(osp.join(run_dir, bench), bench))
    rows = []
    for col in COLUMNS:
        row = dict(benchmark=col, score=round(scores[col], 2) if col in scores else None)
        for name, reference in (references or {}).items():
            ref = reference.get(col)
            row[name] = ref
            row[f'delta_{name}'] = round(row['score'] - ref, 2) if (ref is not None and row['score'] is not None) \
                else None
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(osp.join(run_dir, 'scores.csv'), index=False)
    return df


def ccocr_detail(run_dir):
    """Per-subset CC-OCR scores (for inspection)."""
    out = {}
    for f in glob.glob(osp.join(run_dir, 'CCOCR', '*_comprehensive_eval.json')):
        m = re.search(r'_(CCOCR_.+)_comprehensive_eval\.json$', osp.basename(f))
        for v in (json.load(open(f)).get('summaries') or {}).values():
            s = v.get('macro_f1_score', v.get('score', v.get('acc')))
            if m and s is not None:
                out[m.group(1)] = pct(s)
                break
    return out
