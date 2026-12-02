import warnings

# Ignore pkg_resources warning due to jieba depends on it.
warnings.filterwarnings("ignore", category=UserWarning, message="pkg_resources is deprecated")

__version__ = '1.0.0'
