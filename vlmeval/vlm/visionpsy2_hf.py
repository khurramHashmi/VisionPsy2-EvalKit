"""In-process transformers backend for VisionPsy2.

The model is loaded and run by the inference repo's hf-inference/usage_inference.py (load_model,
generate: the checkpoint's own chat template with enable_thinking=False, greedy decoding). This
class only turns a benchmark prompt into a chat, built exactly like the server backends receive it:
the same message order and the same JPEG re-encoding of every image
(vlmeval.smp.encode_image_to_base64).
"""
import base64
import io

from PIL import Image

from vlmeval.smp import encode_image_to_base64
from .base import BaseModel


def _as_served_image(path):
    """The image exactly as the OpenAI-compatible client sends it to a server."""
    b64 = encode_image_to_base64(Image.open(path), target_size=-1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB')


class VisionPsy2HF(BaseModel):

    INTERLEAVE = True
    is_api = False

    def __init__(self, model_path, inference_repo, max_new_tokens=2048, dtype='bfloat16', **kwargs):
        from vp2eval import inference_repo as repo
        super().__init__()
        self.hf = repo.hf_module(inference_repo)
        self.processor, self.model = self.hf.load_model(model_path, dtype=dtype, device_map='cuda')
        self.max_new_tokens = max_new_tokens

    def _to_chat(self, message):
        system, items = [], []
        for x in message:
            if x.get('role') == 'system':
                system.append(x['value'])
            else:
                items.append(x)
        if any(x['type'] == 'image' for x in items):
            content = []
            for x in items:
                if x['type'] == 'text' and x['value']:
                    content.append(dict(type='text', text=x['value']))
                elif x['type'] == 'image':
                    content.append(dict(type='image', image=_as_served_image(x['value'])))
        else:
            content = [dict(type='text', text='\n'.join(x['value'] for x in items))]
        msgs = [dict(role='system', content=[dict(type='text', text='\n'.join(system) + '\n')])] if system else []
        return msgs + [dict(role='user', content=content)]

    def generate_inner(self, message, dataset=None):
        return self.hf.generate(self.processor, self.model, self._to_chat(message),
                                max_new_tokens=self.max_new_tokens)
