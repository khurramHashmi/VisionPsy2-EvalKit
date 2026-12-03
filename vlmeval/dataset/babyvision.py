import os.path as osp
import string

import pandas as pd
import regex

from vlmeval.smp import dump, load
from vlmeval.smp.file import LMUDataRoot, get_intermediate_file_path
from vlmeval.smp.log import get_logger
from ..utils import track_progress_rich
from .image_base import ImageBaseDataset

logger = get_logger(__name__)

# Ported verbatim from the authors' evaluation package
# (github.com/UniPat-AI/BabyVision, babyvision_eval/utils.py).
LLM_JUDGE_PROMPT = """You are a careful and strict evaluator. You will be given:

1. **Question**
2. **Ground Truth Answer** (correct answer)
3. **Model Output** (answer from another model)

**Your goal:** Determine if the Model Output **accurately matches** the Ground Truth Answer in meaning.

* Matching means: the facts, entities, and key details are equivalent, even if phrasing differs.
* Not matching means: the Model Output is wrong, incomplete, contains extra incorrect facts, or changes the meaning.

**Process (internal reasoning):**

1. Read and understand the Question, Ground Truth Answer, and Model Output.
2. Ignore small wording differences, formatting, or synonyms.
3. If all factual content matches, conclude `1`. Otherwise, conclude `0`.

**Important:**

* Think through your decision step-by-step **internally** before responding.
* In your final output, return **only** True or False, with no extra text or explanation.

**Output format:**

True

or

False

**Input:**

Question: {question},
Ground Truth Answer: {groundtruth},
Model Output: {modeloutput}
"""

# the authors append this to every question and read only what it produces
ANSWER_FORMAT_SUFFIX = (
    "\nThink about the question and give your final answer in \\boxed{Answer} format."
)

# The reported (lenient) score: the authors' protocol scores an answer without \boxed{} as wrong;
# the lenient pass lets the judge read the end of the raw answer instead.
LENIENT_TAIL_CHARS = 3000


def extract_boxed_answer(text):
    """Content of the last \\boxed{}; also accepts <|begin_of_box|>...<|end_of_box|>."""
    if text is None:
        return None
    m = regex.findall(r'\\boxed\{((?:[^{}]|{(?:[^{}]|{.*})*})*)\}', str(text))
    if m:
        return m[-1]
    m = regex.findall(r'<\|begin_of_box\|>(.*?)<\|end_of_box\|>', str(text))
    if m:
        return m[-1].strip()
    return None


def _judge_one(judge, prompt):
    """One judge verdict; a judge that keeps failing scores the item wrong."""
    for _ in range(3):
        resp = judge.generate(prompt)
        if isinstance(resp, str) and 'Failed to obtain answer' not in resp:
            low = resp.strip().lower()
            return int('true' in low)
    return 0


def format_choices(choices):
    """Options as (A) ... (B) ..., the authors' formatting."""
    return "\n".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(choices)).strip()


def build_babyvision_tsv(tsv):
    """Download the authors' release and convert it to a VLMEvalKit table (388 items).

    Choice answers follow the authors' convention: choiceAns is a 0-based option index.
    """
    import io
    import os

    from huggingface_hub import hf_hub_download
    from PIL import Image
    img_root = osp.join(LMUDataRoot(), 'images', 'BabyVision')
    os.makedirs(img_root, exist_ok=True)
    df = pd.read_parquet(hf_hub_download('UnipatAI/BabyVision', 'data/train-00000-of-00001.parquet',
                                         repo_type='dataset'))
    rows = []
    for _, r in df.iterrows():
        img = r['image']
        name = f"{int(r['taskId'])}.png"
        p = osp.join(img_root, name)
        if not osp.exists(p):
            Image.open(io.BytesIO(img['bytes'] if isinstance(img, dict) else img)).convert('RGB').save(p)
        row = dict(index=int(r['taskId']), category=str(r['type']),
                   subtype=str(r['subtype']), ansType=str(r['ansType']),
                   question=str(r['question']).replace('\t', ' ').replace('\n', ' '),
                   image_path=name)
        opts = [str(o) for o in list(r['options'] if r['options'] is not None else [])]
        if str(r['ansType']) == 'choice':
            letters = [chr(65 + k) for k in range(len(opts))]
            for L, o in zip(letters, opts):
                row[L] = o.replace('\t', ' ').replace('\n', ' ')
            ca = str(r['choiceAns']).strip()
            if ca in letters:
                row['answer'] = ca
            elif ca in opts:
                row['answer'] = letters[opts.index(ca)]
            else:
                row['answer'] = letters[int(float(ca))]
        else:
            row['answer'] = str(r['blankAns']).strip()
        rows.append(row)
    pd.DataFrame(rows).to_csv(tsv, sep='\t', index=False)


class BabyVision(ImageBaseDataset):
    """BabyVision: fine-grained visual discrimination, 388 single-image samples.

    Data:  https://huggingface.co/datasets/UnipatAI/BabyVision
    Code:  https://github.com/UniPat-AI/BabyVision  (paper: arXiv 2601.06521)

    Not in VLMEvalKit at the time this kit was made. Prompt, answer extraction, judge prompt and
    metrics follow the authors' babyvision_eval package: every question is asked
    with the \\boxed{} answer-format suffix, the answer is the content of the
    last \\boxed{}, and an LLM judge decides whether it matches the ground truth
    (choice and blank items alike). Metric: overall accuracy plus per-Type and
    per-Subtype accuracy, 0-100.

    Deviation from the authors: they also pass
    `reasoning: {enabled: true}` to their API provider; that flag has no local
    equivalent here, so a model's own default mode is used instead.
    """

    TYPE = 'VQA'
    MODALITY = 'IMAGE'

    DATASET_URL = {'BabyVision': 'BabyVision.tsv'}
    DATASET_MD5 = {}

    def load_data(self, dataset):
        tsv = osp.join(LMUDataRoot(), f'{dataset}.tsv')
        if not osp.exists(tsv):
            build_babyvision_tsv(tsv)
        return load(tsv)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        tgt_path = self.dump_image(line)
        question = str(line['question'])
        opts = [line[c] for c in string.ascii_uppercase
                if c in line and not pd.isna(line[c])]
        if opts:
            question = f"{question}\nChoices:\n{format_choices(opts)}"
        msgs = [dict(type='image', value=p) for p in tgt_path]
        msgs.append(dict(type='text', value=question + ANSWER_FORMAT_SUFFIX))
        return msgs

    def evaluate(self, eval_file, **judge_kwargs):
        from .utils import build_judge
        data = load(eval_file)
        judge = build_judge(**judge_kwargs)
        assert getattr(judge, 'working', lambda: True)(), \
            'BabyVision needs a working judge: every item is scored by the LLM judge.'

        prompts, lenient, extracted = [], {}, []
        for i, (_, line) in enumerate(data.iterrows()):
            question = str(line['question'])
            opts = [line[c] for c in string.ascii_uppercase
                    if c in line and not pd.isna(line[c])]
            if opts:
                question = f"{question}\nChoices:\n{format_choices(opts)}"
            question += ANSWER_FORMAT_SUFFIX
            ans = extract_boxed_answer(line['prediction'])
            extracted.append(ans)
            prompts.append(LLM_JUDGE_PROMPT.format(
                question=question, groundtruth=line['answer'], modeloutput=ans))
            if ans is None:
                lenient[i] = LLM_JUDGE_PROMPT.format(
                    question=question, groundtruth=line['answer'],
                    modeloutput=str(line['prediction'])[-LENIENT_TAIL_CHARS:])

        nproc = judge_kwargs.pop('nproc', 4)
        keys = [str(i) for i in data['index']]
        hits = track_progress_rich(
            _judge_one, [(judge, p) for p in prompts], nproc=nproc, chunksize=nproc,
            keys=keys, save=get_intermediate_file_path(eval_file, '_judge', 'pkl'))
        idx = sorted(lenient)
        extra = track_progress_rich(
            _judge_one, [(judge, lenient[i]) for i in idx], nproc=nproc, chunksize=nproc,
            keys=[keys[i] for i in idx],
            save=get_intermediate_file_path(eval_file, '_judgelen', 'pkl')) if idx else []
        hits_len = list(hits)
        for i, v in zip(idx, extra):
            hits_len[i] = v

        data['extracted'] = extracted
        data['hit'] = hits
        data['hit_lenient'] = hits_len
        dump(data, get_intermediate_file_path(eval_file, '_result'))

        # the authors' metrics stay in their own file; the lenient score and the \boxed{} rate go
        # in a separate one
        diag = pd.DataFrame({
            'Overall': [100.0 * data['hit'].mean()],
            'Overall_lenient': [100.0 * data['hit_lenient'].mean()],
            'boxed_rate': [100.0 * data['extracted'].notna().mean()]})
        dump(diag, get_intermediate_file_path(eval_file, '_diag', 'csv'))

        res = {'Overall': [100.0 * data['hit'].mean()]}
        for cat, sub in data.groupby('category'):          # authors' "Type"
            res[cat] = [100.0 * sub['hit'].mean()]
        for (cat, st), sub in data.groupby(['category', 'subtype']):
            res[f'{cat}/{st}'] = [100.0 * sub['hit'].mean()]
        score = pd.DataFrame(res)
        dump(score, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return score
