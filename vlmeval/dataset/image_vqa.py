import base64
import json
import multiprocessing as mp
import os
import os.path as osp
import re
import string
import tempfile
import warnings
from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd
from PIL import Image
from tabulate import tabulate
from tqdm import tqdm

from vlmeval.smp import (LMUDataRoot, d2df, decode_base64_to_image_file, download_file, dump,
                         encode_image_to_base64, file_size, get_file_extension,
                         get_intermediate_file_path, listinstr, load, md5, read_ok, toliststr)
from ..utils import track_progress_rich
from .image_base import ImageBaseDataset
from .utils import DEBUG_MESSAGE, build_judge
from .utils.vqa_eval import istype


class ImageVQADataset(ImageBaseDataset):
    TYPE = 'VQA'

    DATASET_URL = {
        'OCRVQA_TEST':
        'https://opencompass.openxlab.space/utils/VLMEval/OCRVQA_TEST.tsv',
        'OCRVQA_TESTCORE':
        'https://opencompass.openxlab.space/utils/VLMEval/OCRVQA_TESTCORE.tsv',
        'TextVQA_VAL':
        'https://opencompass.openxlab.space/utils/VLMEval/TextVQA_VAL.tsv',
        'DocVQA_VAL':
        'https://opencompass.openxlab.space/utils/VLMEval/DocVQA_VAL.tsv',
        'DocVQA_TEST':
        'https://opencompass.openxlab.space/utils/VLMEval/DocVQA_TEST.tsv',
        'InfoVQA_VAL':
        'https://opencompass.openxlab.space/utils/VLMEval/InfoVQA_VAL.tsv',
        'InfoVQA_TEST':
        'https://opencompass.openxlab.space/utils/VLMEval/InfoVQA_TEST.tsv',
        'ChartQA_TEST':
        'https://opencompass.openxlab.space/utils/VLMEval/ChartQA_TEST.tsv',
        'GQA_TestDev_Balanced':
        'https://opencompass.openxlab.space/utils/VLMEval/GQA_TestDev_Balanced.tsv',
    }

    DATASET_MD5 = {
        'OCRVQA_TEST': 'ca46a6d74b403e9d6c0b670f6fc00db9',
        'OCRVQA_TESTCORE': 'c5239fe77db8bdc1f2ad8e55e0d1fe97',
        'TextVQA_VAL': 'b233b31f551bbf4056f2f955da3a92cd',
        'DocVQA_VAL': 'd5ee77e1926ff10690d469c56b73eabf',
        'DocVQA_TEST': '6a2f28cac26ef2d3447374e8c6f6c8e9',
        'InfoVQA_VAL': '2342e9c225222f0ef4dec545ebb126fe',
        'InfoVQA_TEST': 'df535bf51b88dc9718252c34131a6227',
        'ChartQA_TEST': 'c902e0aa9be5582a7aad6dcf52734b42',
        'GQA_TestDev_Balanced': '99b62f22e224d9b2f32dcbe41359d1c9',
    }

    def build_prompt(self, line):
        msgs = super().build_prompt(line)
        assert msgs[-1]['type'] == 'text'
        msgs[-1][
            'value'] += '\nAnswer the question using a single word or phrase.'
        return msgs

    def evaluate(self, eval_file, **judge_kwargs):
        if judge_kwargs.get('use_verifier', False):
            return self.evaluate_verifier(eval_file, **judge_kwargs)
        # VQA datasets whose default metric is brittle string/numeric compare
        # benefit from an LLM-judge fallback on strict fails. When a judge
        # model is configured, emit Strict / LLM_judge / Δ columns.
        if (listinstr(['ChartQA', 'DocVQA', 'InfoVQA', 'TextVQA', 'ScreenQA'], self.dataset_name)
                and judge_kwargs.get('model')
                and not judge_kwargs.get('strict_only', False)):
            return self.evaluate_vqa_with_llm_judge(eval_file, **judge_kwargs)
        return self.evaluate_heuristic(eval_file, **judge_kwargs)

    # It returns a DataFrame
    def evaluate_heuristic(self, eval_file, **judge_kwargs):
        from .utils.vqa_eval import hit_calculate, process_line

        data = load(eval_file)
        dataset = self.dataset_name
        assert 'answer' in data and 'prediction' in data
        data['prediction'] = [str(x) for x in data['prediction']]
        data['answer'] = [str(x) for x in data['answer']]
        lt = len(data)
        pool = mp.Pool(16)
        lines = [data.iloc[i] for i in range(lt)]
        if listinstr(['TextVQA'], dataset):
            res = pool.map(partial(process_line, method='vqa_score'), lines)
        elif listinstr(['ChartQA'], dataset):
            res = pool.map(partial(process_line, method='relaxed_accuracy'), lines)
        elif listinstr(['OCRVQA', 'GQA', 'ScreenQA'], dataset):
            res = pool.map(partial(process_line, method='accuracy'), lines)
        elif listinstr(['DocVQA', 'InfoVQA'], dataset):
            res = pool.map(partial(process_line, method='anls'), lines)
        else:  # default using vqa_score to calculate score
            res = pool.map(process_line, lines)

        data['eval_gt'] = [r['gt'] for r in res]
        data['eval_pred'] = [r['pred'] for r in res]
        data['eval_match'] = [r['match'] for r in res]
        data['eval_score'] = [np.mean(r['match']) for r in res]

        detailed_result_file = get_intermediate_file_path(eval_file, '_results')
        dump(data, detailed_result_file)

        hit = hit_calculate(res, dataset)
        ret = dict()
        if 'split' in data:
            splits = set(data['split'])
            for sp in splits:
                sub = [r for line, r in zip(lines, res) if line['split'] == sp]
                # [np.mean(x['match']) >= full_score_weight for x in sub]
                hit = hit_calculate(sub, dataset)
                ret[sp] = np.mean(hit) * 100
            sub = [r for line, r in zip(lines, res)]
            hit = hit_calculate(sub, dataset)
            ret['Overall'] = np.mean(hit) * 100
        else:
            ret['Overall'] = np.mean(hit) * 100
            if 'category' in data:
                cates = list(set(data['category']))
                cates.sort()
                for c in cates:
                    sub = [r for line, r in zip(lines, res) if line['category'] == c]
                    # [np.mean(x['match']) >= full_score_weight for x in sub]
                    hit = hit_calculate(sub, dataset)
                    ret[c] = np.mean(hit) * 100
        ret = d2df(ret)
        ret.round(2)

        result_file = get_intermediate_file_path(eval_file, '_acc')
        dump(ret, result_file)
        return ret

    def evaluate_vqa_with_llm_judge(self, eval_file, **judge_kwargs):
        """VQA-style scoring with an LLM-judge fallback for format-only fails.

        Supports ChartQA / DocVQA / InfoVQA / TextVQA. Computes the dataset's
        default strict metric first via vlmeval's existing `hit_calculate`,
        then re-scores rows that strict marked wrong via the judge model.
        Outputs Strict / LLM_judge / Δ per split.
        """
        from .utils.vqa_eval import hit_calculate, process_line
        from .utils.llm_judge_vqa import LLMJudge_auxeval

        ds_name = self.dataset_name
        if 'ChartQA' in ds_name:
            method = 'relaxed_accuracy'
        elif any(x in ds_name for x in ('DocVQA', 'InfoVQA')):
            method = 'anls'
        elif 'TextVQA' in ds_name:
            method = 'vqa_score'
        elif 'ScreenQA' in ds_name:
            # ScreenQA rows can carry a single annotator answer (all 11781 rows of
            # ScreenQA_Complex, and 1804 of ScreenQA_Short). vqa_score only credits
            # a prediction that matches >=3 OTHER annotator answers, so a
            # single-answer row scores 0 no matter how right it is -- which is why
            # ScreenQA_Complex Strict came out as exactly 0.00 for every model.
            # 'accuracy' is case-insensitive exact match against ANY answer, and
            # hit_calculate already takes the max over answers for ScreenQA.
            method = 'accuracy'
        else:
            method = 'vqa_score'

        judge_name = judge_kwargs['model']
        storage = get_intermediate_file_path(eval_file, f'_llm_judge_{judge_name}')
        tmp_file = get_intermediate_file_path(eval_file, f'_llm_judge_{judge_name}', 'pkl')

        # ---- 1) Strict per dataset's default metric (vlmeval's own logic) ----
        data = load(eval_file)
        assert 'answer' in data and 'prediction' in data
        if 'ScreenQA' in ds_name and eval_file.endswith('.xlsx'):
            # verbatim: read_excel's NA parsing turns the answers "None" / "N/A" -- correct
            # for ScreenQA's unanswerable questions -- into NaN, which the judge saw as 'nan'
            data['prediction'] = pd.read_excel(eval_file, usecols=['prediction'],
                                               keep_default_na=False)['prediction'].values
        data['prediction'] = [str(x) for x in data['prediction']]
        if 'ScreenQA' in ds_name:
            # score the answer, not the reasoning: what vLLM's reasoning parser returns for
            # thinking models. UI-Venus-1.5 thinks unprompted on QA; shown the whole
            # trace, the judge failed exact-match answers (10 rows, ScreenQA_Complex)
            data['prediction'] = [x.split('</think>')[-1].strip() if '</think>' in x else x
                                  for x in data['prediction']]
        data['answer'] = [str(x) for x in data['answer']]
        lt = len(data)
        lines = [data.iloc[i] for i in range(lt)]
        pool = mp.Pool(16)
        try:
            strict_res = pool.map(partial(process_line, method=method), lines)
        finally:
            pool.close()
            pool.join()
        # hit_calculate returns per-sample hit (binary for ANLS/relaxed_accuracy,
        # partial score for vqa_score). Threshold at >= 0.5 for binary view.
        hit = hit_calculate(strict_res, ds_name)
        # strict_match (binary, >=0.5) is used ONLY to route strict-fail rows to the
        # judge. The reported Strict column must equal the dataset's native metric
        # (upstream vanilla = mean of the raw per-sample scores), NOT the binarized
        # flag -- otherwise ANLS/vqa_score partial credit is inflated.
        strict_match = [bool(h >= 0.5) for h in hit]
        data['strict_match'] = strict_match
        data['strict_score'] = list(hit)

        # ---- 2) LLM judge on strict-fail rows ----
        if not osp.exists(storage):
            fail_pairs = [(i, lines[i]) for i, m in enumerate(strict_match) if not m]
            fail_indices = [int(p[1]['index']) for p in fail_pairs]

            ans = load(tmp_file) if osp.exists(tmp_file) else {}
            todo_idx_pairs = [(idx, p) for idx, p in zip(fail_indices, fail_pairs) if idx not in ans]

            if len(todo_idx_pairs):
                nproc = judge_kwargs.pop('nproc', 8)
                model = build_judge(max_tokens=16, **judge_kwargs)
                assert model.working(), (
                    'VQA LLM-judge evaluation requires a working judge endpoint\n' + DEBUG_MESSAGE
                )
                tups = [(model, p[1], ds_name) for _, p in todo_idx_pairs]
                indices = [idx for idx, _ in todo_idx_pairs]
                new_results = track_progress_rich(
                    LLMJudge_auxeval,
                    tups,
                    nproc=nproc,
                    chunksize=nproc,
                    keys=indices,
                    save=tmp_file,
                )
                ans = load(tmp_file)
                for k, v in zip(indices, new_results):
                    assert k in ans

            verdicts = []
            for i in range(lt):
                idx = int(data.iloc[i]['index'])
                if strict_match[i]:
                    verdicts.append(1)
                elif idx in ans:
                    verdicts.append(1 if ans[idx]['res'] == '1' else 0)
                else:
                    verdicts.append(0)
            data['llm_judge_match'] = [bool(v) for v in verdicts]
            dump(data, storage)
        else:
            data = load(storage)
            # older cached storage predates strict_score; backfill from the raw
            # per-sample scores just recomputed (same row order as the eval file).
            if 'strict_score' not in data.columns:
                data['strict_score'] = list(hit)

        # ---- 3) Aggregate scores ----
        def per_split(col):
            out = {}
            if 'split' in data.columns:
                for sp in sorted(set(data['split'])):
                    out[sp] = float(data.loc[data['split'] == sp, col].mean()) * 100
            out['Overall'] = float(data[col].mean()) * 100
            return out

        strict = per_split('strict_score')
        llm_judge = per_split('llm_judge_match')

        rows = []
        for k in llm_judge:
            rows.append({
                'split': k,
                'Strict': round(strict.get(k, 0), 2),
                'LLM_judge': round(llm_judge.get(k, 0), 2),
                'Δ': round(llm_judge.get(k, 0) - strict.get(k, 0), 2),
            })
        ret = pd.DataFrame(rows)
        out_file = get_intermediate_file_path(eval_file, '_acc')
        dump(ret, out_file)
        return ret

    def evaluate_verifier(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        assert 'answer' in data and 'prediction' in data
        data['prediction'] = [str(x) for x in data['prediction']]
        data['answer'] = [str(x) for x in data['answer']]
        lt = len(data)
        lines = [data.iloc[i] for i in range(lt)]
        from .utils.verifier import Verifier
        verifier = Verifier(use_vllm=judge_kwargs.get('use_vllm', False))
        res = []
        scores = []
        for line in tqdm(lines):
            score = verifier.evaluate(line['question'], line['prediction'], line['answer'])
            scores.append(score)
            res.append({
                'gt': [line['answer']],
                'pred': line['prediction'],
                'match': [1.0 if score else 0.0]
            })

        data['verifier_score'] = scores
        data['verifier_match'] = [1.0 if score else 0.0 for score in scores]

        detailed_result_file = get_intermediate_file_path(eval_file, '_detailed_results')
        dump(data, detailed_result_file)

        def hit_calculate(result):
            return [np.mean(x['match']) for x in result]

        hit = hit_calculate(res)
        ret = dict()
        if 'split' in data:
            splits = set(data['split'])
            for sp in splits:
                sub = [r for line, r in zip(lines, res) if line['split'] == sp]
                # [np.mean(x['match']) >= full_score_weight for x in sub]
                hit = hit_calculate(sub)
                ret[sp] = np.mean(hit) * 100
            sub = [r for line, r in zip(lines, res)]
            hit = hit_calculate(sub)
            ret['Overall'] = np.mean(hit) * 100
        else:
            ret['Overall'] = np.mean(hit) * 100
            if 'category' in data:
                cates = list(set(data['category']))
                cates.sort()
                for c in cates:
                    sub = [r for line, r in zip(lines, res) if line['category'] == c]
                    hit = hit_calculate(sub)
                    ret[c] = np.mean(hit) * 100
        ret = d2df(ret)
        ret.round(2)

        result_file = get_intermediate_file_path(eval_file, '_acc')
        dump(ret, result_file)
        return ret

    @classmethod
    def report_primary_metric(cls, metrics: dict | None) -> dict:
        if not isinstance(metrics, dict) or not metrics:
            return {}

        if 'split=none|Overall' in metrics:
            return {'Overall Acc': metrics['split=none|Overall']}
        else:
            return super().report_primary_metric(metrics)


class OCRBench(ImageBaseDataset):
    TYPE = 'VQA'
    DATASET_URL = {
        'OCRBench':
        'https://opencompass.openxlab.space/utils/VLMEval/OCRBench.tsv',
        # For internal test only
        'OCRBench_MINI':
        'https://opencompass.openxlab.space/utils/TEST/OCRBench_MINI.tsv'
    }
    DATASET_MD5 = {'OCRBench': 'e953d98a987cc6e26ef717b61260b778'}

    # It returns a dictionary
    @classmethod
    def evaluate(self, eval_file, **judge_kwargs):
        OCRBench_score = {
            'Regular Text Recognition': 0,
            'Irregular Text Recognition': 0,
            'Artistic Text Recognition': 0,
            'Handwriting Recognition': 0,
            'Digit String Recognition': 0,
            'Non-Semantic Text Recognition': 0,
            'Scene Text-centric VQA': 0,
            'Doc-oriented VQA': 0,
            'Key Information Extraction': 0,
            'Handwritten Mathematical Expression Recognition': 0,
        }

        data = load(eval_file)
        lt = len(data)
        lines = [data.iloc[i] for i in range(lt)]
        strict_correct = [False] * lt
        for i in tqdm(range(len(lines))):
            line = lines[i]
            predict = str(line['prediction'])
            answers = eval(line['answer'])
            category = line['category']
            if category == 'Handwritten Mathematical Expression Recognition':
                for j in range(len(answers)):
                    answer = answers[j].strip().replace('\n',
                                                        ' ').replace(' ', '')
                    predict_norm = predict.strip().replace('\n',
                                                           ' ').replace(' ', '')
                    if answer in predict_norm:
                        OCRBench_score[category] += 1
                        strict_correct[i] = True
                        break
            else:
                for j in range(len(answers)):
                    answer = answers[j].lower().strip().replace('\n', ' ')
                    predict_norm = predict.lower().strip().replace('\n', ' ')
                    if answer in predict_norm:
                        OCRBench_score[category] += 1
                        strict_correct[i] = True
                        break

        # ---- LLM judge fallback on strict-fail rows ----
        if judge_kwargs.get('model') and not judge_kwargs.get('strict_only', False):
            from .utils.llm_judge_vqa import LLMJudge_auxeval

            judge_name = judge_kwargs['model']
            tmp_file = get_intermediate_file_path(eval_file, f'_llm_judge_{judge_name}', 'pkl')
            fail_idxs = [i for i, c in enumerate(strict_correct) if not c]
            fail_indices = [int(lines[i]['index']) for i in fail_idxs]
            ans = load(tmp_file) if osp.exists(tmp_file) else {}
            todo = [(idx, lines[i]) for i, idx in zip(fail_idxs, fail_indices) if idx not in ans]

            if len(todo):
                nproc = judge_kwargs.pop('nproc', 8)
                model = build_judge(max_tokens=16, **judge_kwargs)
                assert model.working(), (
                    'OCRBench LLM-judge evaluation requires a working judge endpoint\n' + DEBUG_MESSAGE
                )
                # OCRBench answer is a list-as-string; expose a normalized "answer" to the judge.
                tups = []
                for _, line in todo:
                    line2 = line.copy()
                    try:
                        ans_list = eval(line['answer'])
                        line2['answer'] = ' | '.join(str(a) for a in ans_list)
                    except Exception:
                        line2['answer'] = str(line['answer'])
                    tups.append((model, line2, 'OCRBench'))
                indices = [idx for idx, _ in todo]
                new_results = track_progress_rich(
                    LLMJudge_auxeval,
                    tups,
                    nproc=nproc,
                    chunksize=nproc,
                    keys=indices,
                    save=tmp_file,
                )
                ans = load(tmp_file)

            # Apply LLM-judge verdicts: rescue strict-fail samples where judge said '1'
            llm_judge_score = {k: OCRBench_score[k] for k in OCRBench_score}
            llm_judge_correct = list(strict_correct)
            rescued = 0
            for i, idx in zip(fail_idxs, fail_indices):
                if idx in ans and ans[idx]['res'] == '1':
                    cat = lines[i]['category']
                    llm_judge_score[cat] = llm_judge_score.get(cat, 0) + 1
                    llm_judge_correct[i] = True
                    rescued += 1

            def compose_final(score_dict):
                tr = sum(score_dict[k] for k in [
                    'Regular Text Recognition', 'Irregular Text Recognition',
                    'Artistic Text Recognition', 'Handwriting Recognition',
                    'Digit String Recognition', 'Non-Semantic Text Recognition',
                ])
                out = {
                    'Text Recognition': tr,
                    'Scene Text-centric VQA': score_dict['Scene Text-centric VQA'],
                    'Doc-oriented VQA': score_dict['Doc-oriented VQA'],
                    'Key Information Extraction': score_dict['Key Information Extraction'],
                    'Handwritten Mathematical Expression Recognition':
                        score_dict['Handwritten Mathematical Expression Recognition'],
                }
                out['Final Score'] = sum(out.values())
                out['Final Score Norm'] = float(out['Final Score']) / 10
                return out

            strict_final = compose_final(OCRBench_score)
            llm_judge_final = compose_final(llm_judge_score)
            combined = {
                'Strict': strict_final,
                'LLM_judge': llm_judge_final,
                'Rescued': rescued,
            }
            score_pth = get_intermediate_file_path(eval_file, '_score', 'json')
            dump(combined, score_pth)
            return combined

        # ---- strict-only path (legacy) ----
        final_score_dict = {}
        final_score_dict['Text Recognition'] = \
            (OCRBench_score['Regular Text Recognition'] + OCRBench_score['Irregular Text Recognition']
             + OCRBench_score['Artistic Text Recognition'] + OCRBench_score['Handwriting Recognition']
             + OCRBench_score['Digit String Recognition'] + OCRBench_score['Non-Semantic Text Recognition'])
        final_score_dict['Scene Text-centric VQA'] = OCRBench_score[
            'Scene Text-centric VQA']
        final_score_dict['Doc-oriented VQA'] = OCRBench_score[
            'Doc-oriented VQA']
        final_score_dict['Key Information Extraction'] = OCRBench_score[
            'Key Information Extraction']
        final_score_dict['Handwritten Mathematical Expression Recognition'] = \
            (OCRBench_score['Handwritten Mathematical Expression Recognition'])
        final_score_dict['Final Score'] = \
            (final_score_dict['Text Recognition'] + final_score_dict['Scene Text-centric VQA']
             + final_score_dict['Doc-oriented VQA'] + final_score_dict['Key Information Extraction']
             + final_score_dict['Handwritten Mathematical Expression Recognition'])
        final_score_dict['Final Score Norm'] = (
            float(final_score_dict['Final Score']) / 10)
        score_pth = get_intermediate_file_path(eval_file, '_score', 'json')
        dump(final_score_dict, score_pth)
        return final_score_dict


class MathVista(ImageBaseDataset):
    TYPE = 'VQA'
    DATASET_URL = {
        'MathVista_MINI':
        'https://opencompass.openxlab.space/utils/VLMEval/MathVista_MINI.tsv'
    }
    DATASET_MD5 = {'MathVista_MINI': 'f199b98e178e5a2a20e7048f5dcb0464'}

    def evaluate(self, eval_file, **judge_kwargs):
        if judge_kwargs.get('use_verifier', False):
            return self.evaluate_verifier(eval_file, **judge_kwargs)
        else:
            return self.evaluate_heuristic(eval_file, **judge_kwargs)

    # It returns a DataFrame
    @classmethod
    def evaluate_heuristic(self, eval_file, **judge_kwargs):
        from .utils.mathvista import MathVista_acc, MathVista_auxeval

        model = judge_kwargs['model']
        storage = get_intermediate_file_path(eval_file, f'_{model}')
        tmp_file = get_intermediate_file_path(eval_file, f'_{model}', 'pkl')
        nproc = judge_kwargs.pop('nproc', 4)

        if not osp.exists(storage):
            data = load(eval_file)
            model = build_judge(max_tokens=128, **judge_kwargs)
            assert model.working(), 'MathVista evaluation requires a working OPENAI API\n' + DEBUG_MESSAGE
            lt = len(data)
            lines = [data.iloc[i] for i in range(lt)]
            tups = [(model, line) for line in lines]
            indices = [line['index'] for line in lines]

            ans = {}
            if osp.exists(tmp_file):
                ans = load(tmp_file)
            tups = [x for x, i in zip(tups, indices) if i not in ans]
            indices = [i for i in indices if i not in ans]

            if len(indices):
                new_results = track_progress_rich(
                    MathVista_auxeval,
                    tups,
                    nproc=nproc,
                    chunksize=nproc,
                    keys=indices,
                    save=tmp_file,
                )
                ans = load(tmp_file)
                for k, v in zip(indices, new_results):
                    assert k in ans
                    assert ans[k]['log'] == v['log'] and ans[k]['res'] == v[
                        'res']

            data['res'] = [ans[idx]['res'] for idx in data['index']]
            data['log'] = [ans[idx]['log'] for idx in data['index']]
            dump(data, storage)

        score = MathVista_acc(storage)
        score_pth = get_intermediate_file_path(storage, '_score', 'csv')
        dump(score, score_pth)
        return score

    # It returns a DataFrame
    @classmethod
    def evaluate_verifier(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'verifier_score' not in data.columns:
            from .utils.verifier import Verifier
            verifier = Verifier(use_vllm=judge_kwargs.get('use_vllm', False))

            verifier_scores = []
            verifier_matches = []
            for idx, row in tqdm(data.iterrows(), total=len(data), desc="Verifier Evaluation Progress"):
                question_text = row['question'] if 'question' in row else ""
                prediction_text = row['prediction'] if 'prediction' in row else ""
                answer_text = row['answer'] if 'answer' in row else ""

                score = verifier.evaluate(question_text, prediction_text, answer_text)
                verifier_scores.append(score)
                verifier_matches.append(1.0 if score else 0.0)

            data['verifier_score'] = verifier_scores
            data['verifier_match'] = verifier_matches

            detailed_result_file = get_intermediate_file_path(eval_file, '_detailed_results')
            dump(data, detailed_result_file)

        def MathVista_acc_verifier(result_file):
            from collections import defaultdict
            data = load(result_file)
            tot = defaultdict(lambda: 0)
            hit = defaultdict(lambda: 0)
            lt = len(data)
            skill_list = []
            for i in range(lt):
                item = data.iloc[i]
                cate = item['task']
                tot['Overall'] += 1
                try:
                    skills = eval(item['skills'])
                except SyntaxError:
                    skills = [item['skills']]
                for skill in skills:
                    if skill not in skill_list:
                        skill_list.append(skill)
                    tot[skill] += 1
                tot[cate] += 1
                if item['verifier_score'] is True:
                    hit['Overall'] += 1
                    hit[cate] += 1
                    for skill in skills:
                        hit[skill] += 1

            res = defaultdict(list)
            for k in tot.keys():
                res['Task&Skill'].append(k)
                res['tot'].append(tot[k])
                res['hit'].append(hit[k])
                res['acc'].append(hit[k] / tot[k] * 100)
            res = pd.DataFrame(res)
            return res

        score = MathVista_acc_verifier(detailed_result_file)
        score_pth = get_intermediate_file_path(eval_file, '_score', 'csv')
        dump(score, score_pth)
        return score


class MMVet(ImageBaseDataset):
    TYPE = 'VQA'
    DATASET_URL = {
        'MMVet':
        'https://opencompass.openxlab.space/utils/VLMEval/MMVet.tsv',
        'MMVet_Hard':
        'https://opencompass.openxlab.space/utils/VLMEval/MMVet_Hard.tsv'
    }
    DATASET_MD5 = {
        'MMVet': '748aa6d4aa9d4de798306a63718455e3',
        'MMVet_Hard': '63a598819a936a2e77c410a78a21ff16'
    }

    # It returns a DataFrame
    @classmethod
    def evaluate(self, eval_file, **judge_kwargs):
        from .utils.mmvet import MMVet_acc, MMVet_auxeval

        model = judge_kwargs['model']
        storage = get_intermediate_file_path(eval_file, f'_{model}')
        tmp_file = get_intermediate_file_path(eval_file, f'_{model}', 'pkl')
        nproc = judge_kwargs.pop('nproc', 4)
        if not osp.exists(storage):
            data = load(eval_file)
            model = build_judge(max_tokens=2048, **judge_kwargs)
            assert model.working(), 'MMVet evaluation requires a working OPENAI API\n' + DEBUG_MESSAGE

            lt = len(data)
            lines = [data.iloc[i] for i in range(lt)]
            tups = [(model, line) for line in lines]
            indices = [line['index'] for line in lines]

            ans = load(tmp_file) if osp.exists(tmp_file) else {}
            tups = [x for x, i in zip(tups, indices) if i not in ans]
            indices = [i for i in indices if i not in ans]

            if len(indices):
                new_results = track_progress_rich(
                    MMVet_auxeval,
                    tups,
                    nproc=nproc,
                    chunksize=nproc,
                    keys=indices,
                    save=tmp_file,
                )
                ans = load(tmp_file)
                for k, v in zip(indices, new_results):
                    assert k in ans
                    assert ans[k]['log'] == v['log'] and ans[k]['score'] == v[
                        'score']
            data['score'] = [ans[idx]['score'] for idx in data['index']]
            data['log'] = [ans[idx]['log'] for idx in data['index']]
            dump(data, storage)

        score, score_fine = MMVet_acc(storage)
        score_pth = get_intermediate_file_path(storage, '_score', 'csv')
        score_fine_pth = get_intermediate_file_path(storage, '_score_fine', 'csv')
        dump(score, score_pth)
        dump(score_fine, score_fine_pth)
        return score


class OCRBench_v2(ImageBaseDataset):
    TYPE = 'VQA'
    DATASET_URL = {
        'OCRBench_v2':
        'https://huggingface.co/datasets/QYWH/ocrbench_v2/resolve/main/OCRBench_v2.tsv?download=true',
        'OCRBench_v2_MINI': 'https://opencompass.openxlab.space/utils/VLMEval/OCRBench_v2_MINI.tsv',
    }
    DATASET_MD5 = {
        'OCRBench_v2': '65d04fe07b4d4ee33e73fc8e7d4d46b0',
        'OCRBench_v2_MINI': '11f79b8e1e0b0fe150964de4cb2feb02',
    }

    # It returns a dictionary
    @classmethod
    def evaluate(self, eval_file, **judge_kwargs):
        import ast

        import pandas as pd

        from .utils.ocrbrnch_v2_eval import ocrbench_v2_aggregate_accuracy, process_predictions

        data = load(eval_file)
        lt = len(data)
        lines = [data.iloc[i] for i in range(lt)]
        predict_result = []
        for i in tqdm(range(len(lines))):
            line = lines[i]
            predict = str(line['prediction']) if pd.notna(line['prediction']) else ''
            answers = ast.literal_eval(line['answer'])
            category = line['category']
            questions = line['question']
            evals = line['eval']
            bbox_raw = line['bbox']
            content_raw = line['content']

            # Process bbox and content fields
            bbox = ast.literal_eval(bbox_raw) if bbox_raw != 'without bbox' else bbox_raw
            content = ast.literal_eval(content_raw) if content_raw != 'without content' else content_raw

            # Build result dictionary
            result_entry = {
                "type": category,
                "question": questions,
                "predict": predict,
                "answers": answers,
                "bbox": bbox,
                "content": content
            }
            # Add eval field if present
            if evals != 'without eval':
                result_entry["eval"] = evals
            predict_result.append(result_entry)
        res_data_list = process_predictions(predict_result)
        en_scores, cn_scores = ocrbench_v2_aggregate_accuracy(res_data_list)
        score_en_overall = sum(en_scores.values()) / len(en_scores)
        score_cn_overall = sum(cn_scores.values()) / len(cn_scores)
        final_score_dict = {**en_scores, **cn_scores}
        final_score_dict["English Overall Score"] = score_en_overall
        final_score_dict["Chinese Overall Score"] = score_cn_overall
        score_pth = get_intermediate_file_path(eval_file, '_score', 'json')
        dump(final_score_dict, score_pth)
        return final_score_dict


