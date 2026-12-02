"""OpenAI-compatible chat client, used for the evaluated model (vLLM / llama.cpp servers)
and for the LLM judge."""
import json
import math
import os

import numpy as np
import requests
from PIL import Image

from vlmeval.smp import encode_image_to_base64, get_logger
from .base import BaseAPI

logger = get_logger(__name__)


class OpenAIWrapper(BaseAPI):

    is_api: bool = True

    def __init__(self,
                 model: str,
                 retry: int = 5,
                 key: str = None,
                 verbose: bool = False,
                 system_prompt: str = None,
                 temperature: float = 0,
                 timeout: int = 300,
                 api_base: str = None,
                 max_tokens: int = 2048,
                 max_file_size: int = 1e9,
                 enable_thinking: bool = False,
                 img_size: int = -1,
                 img_detail: str = 'low',
                 **kwargs):
        """
        Args:
            model: model name sent in the request (the server's served model name).
            api_base: `http://host:port/v1/chat/completions`; a comma-separated list spreads the
                requests over several identical servers. Defaults to $OPENAI_API_BASE.
            enable_thinking: sent as `chat_template_kwargs` (Qwen3.5-family chat templates).
        """
        self.model = model
        self.cur_idx = 0
        self._pool = None
        self.fail_msg = 'Failed to obtain answer via API. '
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.enable_thinking = enable_thinking
        self.key = key if key is not None else os.environ.get('OPENAI_API_KEY', 'EMPTY')
        self.max_file_size = max_file_size
        self.timeout = timeout
        super().__init__(retry=retry, system_prompt=system_prompt, verbose=verbose, **kwargs)

        if api_base is None:
            api_base = os.environ.get('OPENAI_API_BASE', '')
        assert api_base.startswith('http'), f'api_base must be an http(s) URL, got {api_base!r}'
        urls = [u.strip() for u in api_base.split(',') if u.strip()]
        self.api_base = urls[0]
        if len(urls) > 1:
            from ..utils.endpoint_pool import EndpointPool
            self._pool = EndpointPool(urls, timeout=self.timeout)
        logger.info(f'{self.model}: {len(urls)} endpoint(s), first {self.api_base}')

    # inputs can be a lvl-2 nested list: [content1, content2, content3, ...]
    # content can be a string or a list of image & text
    def prepare_itlist(self, inputs):
        assert np.all([isinstance(x, dict) for x in inputs])
        has_images = np.sum([x['type'] == 'image' for x in inputs])
        if has_images:
            content_list = []
            for msg in inputs:
                if msg['type'] == 'text' and msg['value']:  # Skip empty string
                    content_list.append(dict(type='text', text=msg['value']))
                elif msg['type'] == 'image':
                    img = Image.open(msg['value'])
                    b64 = encode_image_to_base64(img, target_size=-1, max_file_size=self.max_file_size)
                    img_struct = dict(url=f'data:image/jpeg;base64,{b64}', detail='low')
                    content_list.append(dict(type='image_url', image_url=img_struct))
        else:
            assert all([x['type'] == 'text' for x in inputs])
            text = '\n'.join([x['value'] for x in inputs])
            content_list = [dict(type='text', text=text)]
        return content_list

    def prepare_inputs(self, inputs):
        input_msgs = []
        if self.system_prompt is not None:
            input_msgs.append(dict(role='system', content=self.system_prompt))
        assert isinstance(inputs, list) and isinstance(inputs[0], dict)
        assert np.all(['type' in x for x in inputs]) or np.all(['role' in x for x in inputs]), inputs
        if 'role' in inputs[0]:
            assert inputs[-1]['role'] == 'user', inputs[-1]
            for item in inputs:
                input_msgs.append(dict(role=item['role'], content=self.prepare_itlist(item['content'])))
        else:
            input_msgs.append(dict(role='user', content=self.prepare_itlist(inputs)))
        return input_msgs

    def generate_inner(self, inputs, **kwargs) -> str:
        input_msgs = self.prepare_inputs(inputs)
        temperature = kwargs.pop('temperature', self.temperature)
        max_tokens = kwargs.pop('max_tokens', self.max_tokens)
        headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'}
        payload = dict(model=self.model, messages=input_msgs, temperature=temperature, **kwargs)
        payload['chat_template_kwargs'] = {'enable_thinking': self.enable_thinking}
        payload['max_tokens'] = max_tokens

        url = self._pool.next_url() if self._pool else self.api_base
        try:
            response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=self.timeout * 1.1)
        except Exception as err:
            if self._pool:
                # a refused connection (server restarting) is cheap to retry;
                # a timeout means a wedged server held a thread for the full wait
                self._pool.cool(url, cheap=not isinstance(err, requests.Timeout))
            raise
        if self._pool:
            self._pool.cool(url) if response.status_code >= 500 else self._pool.ok(url)
        ret_code = response.status_code
        ret_code = 0 if (200 <= int(ret_code) < 300) else ret_code
        answer = self.fail_msg
        try:
            resp_struct = json.loads(response.text)
            msg = resp_struct['choices'][0]['message']
            # thinking-mode servers may return everything in the reasoning field
            content = msg.get('content')
            if content is None or content == '':
                content = msg.get('reasoning') or msg.get('reasoning_content') or ''
            answer = content.strip()
            if not answer:
                answer = self.fail_msg
        except Exception as err:
            if self.verbose:
                logger.error(f'{type(err)}: {err}')
                logger.error(response.text if hasattr(response, 'text') else response)
        return ret_code, answer, response


class GPT4V(OpenAIWrapper):

    def generate(self, message, dataset=None):
        return super(GPT4V, self).generate(message)
