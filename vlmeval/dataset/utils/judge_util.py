import os

# The judge is any OpenAI-compatible endpoint; the kit's launcher serves Qwen/Qwen3.6-27B-FP8
# with vLLM and exports these two variables. Benchmarks call build_judge(model=JUDGE_NAME, ...).
JUDGE_NAME = 'qwen3.6-27b'


def build_judge(**kwargs):
    from vlmeval.api import OpenAIWrapper
    kwargs.pop('model', None)
    kwargs.pop('nproc', None)
    model = OpenAIWrapper(
        os.environ.get('VP2_JUDGE_MODEL', 'Qwen/Qwen3.6-27B-FP8'),
        api_base=os.environ.get('VP2_JUDGE_API_BASE') or os.environ.get('OPENAI_API_BASE'),
        **kwargs)
    # A judge that cannot answer must stop the benchmark instead of silently scoring the
    # sample as wrong (BaseAPI.generate raises when fail_on_error is set).
    model.fail_on_error = True
    return model


DEBUG_MESSAGE = """
The judge endpoint did not answer. Check that the judge server is up and that
VP2_JUDGE_API_BASE points to its /v1/chat/completions URL.
"""
