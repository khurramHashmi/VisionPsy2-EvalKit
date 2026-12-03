"""Backends and benchmarks covered by the kit; the models come from a config file."""
import json

BACKENDS = ['vllm', 'transformers', 'llama.cpp']
MODEL_KEYS = ('hf', 'hf_revision', 'gguf', 'gguf_revision', 'quants')


def load_models(path):
    """{name: {hf, hf_revision, gguf, gguf_revision, quants}} from the "models" entry of a JSON config.
    GGUF files are named <name>-<quant>.gguf, the vision projector mmproj-<name>-q8.gguf."""
    with open(path) as f:
        models = json.load(f)['models']
    for name, m in models.items():
        missing = [k for k in MODEL_KEYS if k not in m]
        if missing:
            raise SystemExit(f'{path}: model {name} misses {missing}')
    return models

# Decoding used for every backend: greedy, at most 2048 new tokens, non-thinking chat template.
MAX_NEW_TOKENS = 2048

CCOCR_SUBSETS = [
    'CCOCR_DocParsing_DocPhotoChn', 'CCOCR_DocParsing_DocPhotoEng', 'CCOCR_DocParsing_DocScanChn',
    'CCOCR_DocParsing_DocScanEng', 'CCOCR_DocParsing_FormulaHandwriting', 'CCOCR_DocParsing_MolecularHandwriting',
    'CCOCR_DocParsing_TablePhotoChn', 'CCOCR_DocParsing_TablePhotoEng', 'CCOCR_DocParsing_TableScanChn',
    'CCOCR_DocParsing_TableScanEng', 'CCOCR_Kie_ColdCell', 'CCOCR_Kie_ColdSibr', 'CCOCR_Kie_Cord',
    'CCOCR_Kie_EphoieScut', 'CCOCR_Kie_Poie', 'CCOCR_Kie_Sroie2019Word', 'CCOCR_MultiLanOcr_Arabic',
    'CCOCR_MultiLanOcr_French', 'CCOCR_MultiLanOcr_German', 'CCOCR_MultiLanOcr_Italian',
    'CCOCR_MultiLanOcr_Japanese', 'CCOCR_MultiLanOcr_Korean', 'CCOCR_MultiLanOcr_Portuguese',
    'CCOCR_MultiLanOcr_Russian', 'CCOCR_MultiLanOcr_Spanish', 'CCOCR_MultiLanOcr_Vietnamese',
    'CCOCR_MultiSceneOcr_Cord', 'CCOCR_MultiSceneOcr_Funsd', 'CCOCR_MultiSceneOcr_Hieragent',
    'CCOCR_MultiSceneOcr_Iam', 'CCOCR_MultiSceneOcr_Ic15', 'CCOCR_MultiSceneOcr_Inversetext',
    'CCOCR_MultiSceneOcr_Totaltext', 'CCOCR_MultiSceneOcr_UgcLaion', 'CCOCR_MultiSceneOcr_ZhDense',
    'CCOCR_MultiSceneOcr_ZhDoc', 'CCOCR_MultiSceneOcr_ZhHandwriting', 'CCOCR_MultiSceneOcr_ZhScene',
    'CCOCR_MultiSceneOcr_ZhVertical',
]

# benchmark -> VLMEvalKit dataset(s) it runs. MUIRBench uses labelled images and a reasoning
# prompt; CC-OCR is the mean over its 39 subsets.
BENCHMARKS = {
    'MMStar': ['MMStar'],
    'MMBench_DEV_EN_V11': ['MMBench_DEV_EN_V11'],
    'MME': ['MME'],
    'SEEDBench_IMG': ['SEEDBench_IMG'],
    'MMMU_DEV_VAL': ['MMMU_DEV_VAL'],
    'AI2D_TEST': ['AI2D_TEST'],
    'ScienceQA_TEST': ['ScienceQA_TEST'],
    'BLINK': ['BLINK'],
    'MathVista_MINI': ['MathVista_MINI'],
    'MMVet': ['MMVet'],
    'MM-IFEval': ['MM-IFEval'],
    'POPE': ['POPE'],
    'RealWorldQA': ['RealWorldQA'],
    'TextVQA_VAL': ['TextVQA_VAL'],
    'DocVQA_VAL': ['DocVQA_VAL'],
    'InfoVQA_VAL': ['InfoVQA_VAL'],
    'ChartQA_TEST': ['ChartQA_TEST'],
    'OCRBench': ['OCRBench'],
    'OCRBench_v2': ['OCRBench_v2'],
    'OmniDocBench': ['OmniDocBench'],
    'MME-RealWorld': ['MME-RealWorld'],
    'MUIRBench': ['MUIRBench_LABELED_COT'],
    'CCOCR': CCOCR_SUBSETS,
    'MMIU': ['MMIU'],
    'BabyVision': ['BabyVision'],
}

# Multi-image benchmarks carry many images per request: half the requests in flight keeps
# client and server memory bounded.
MULTI_IMAGE = {'BLINK', 'MUIRBench_LABELED_COT', 'MMIU'}

# Rough relative inference cost, used to start the long benchmarks first.
HEAVY_FIRST = ['MME-RealWorld', 'OmniDocBench', 'MMIU', 'OCRBench_v2', 'MUIRBench_LABELED_COT', 'MM-IFEval',
               'MMBench_DEV_EN_V11', 'SEEDBench_IMG', 'InfoVQA_VAL', 'DocVQA_VAL', 'MMVet', 'BLINK']


def run_name(model, backend, quant=None):
    tag = {'vllm': 'vllm', 'transformers': 'transformers', 'llama.cpp': 'llamacpp'}[backend]
    return f'{model}_{tag}' + (f'_{quant}' if quant else '')

# Samples per dataset (for splitting the large ones over several client processes).
SIZES = {'MME-RealWorld': 23609, 'SEEDBench_IMG': 14233, 'MMIU': 11687, 'OCRBench_v2': 10000,
         'DocVQA_VAL': 5349, 'POPE': 5127, 'TextVQA_VAL': 5000, 'MMBench_DEV_EN_V11': 4876}
SHARD_SAMPLES, SHARD_MAX = 4000, 4


def n_shards(dataset):
    return max(1, min(SHARD_MAX, -(-SIZES.get(dataset, 0) // SHARD_SAMPLES)))
