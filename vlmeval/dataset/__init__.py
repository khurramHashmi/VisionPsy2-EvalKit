import warnings

from .babyvision import BabyVision
from .image_base import ImageBaseDataset, img_root_map
from .image_ccocr import CCOCRDataset
from .image_mcq import ImageMCQDataset, MMERealWorld, MMMUDataset, MUIRPromptProbe
from .image_vqa import ImageVQADataset, MathVista, MMVet, OCRBench, OCRBench_v2
from .image_yorn import ImageYORNDataset
from .mmifeval import MMIFEval
from .mmiu import MMIU
from .OmniDocBench.omnidocbench import OmniDocBench
from .utils import DEBUG_MESSAGE, build_judge, extract_answer_from_item, prefetch_answer

# Order matters: build_dataset returns the first class that claims a dataset name.
DATASET_CLASSES = [
    ImageYORNDataset, ImageMCQDataset, ImageVQADataset, MMIU, BabyVision, MMMUDataset, OCRBench,
    MathVista, MMVet, MUIRPromptProbe, CCOCRDataset, MMERealWorld, OmniDocBench, MMIFEval,
    OCRBench_v2,
]
SUPPORTED_DATASETS = []
for DATASET_CLS in DATASET_CLASSES:
    SUPPORTED_DATASETS.extend(DATASET_CLS.supported_datasets())


def DATASET_TYPE(dataset, *, default: str = 'MCQ') -> str:
    for cls in DATASET_CLASSES:
        if dataset in cls.supported_datasets() and hasattr(cls, 'TYPE'):
            return cls.TYPE
    warnings.warn(f'Dataset {dataset} is not supported, will treat as {default}. ')
    return default


def DATASET_MODALITY(dataset, *, default: str = 'IMAGE') -> str:
    return default


def build_dataset(dataset_name, **kwargs):
    for cls in DATASET_CLASSES:
        if dataset_name in cls.supported_datasets():
            return cls(dataset=dataset_name, **kwargs)
    warnings.warn(f'Dataset {dataset_name} is not supported by this kit. ')
    return None


__all__ = [
    'build_dataset',
    'img_root_map',
    'build_judge',
    'extract_answer_from_item',
    'prefetch_answer',
    'DEBUG_MESSAGE',
]
__all__.extend([cls.__name__ for cls in DATASET_CLASSES])
