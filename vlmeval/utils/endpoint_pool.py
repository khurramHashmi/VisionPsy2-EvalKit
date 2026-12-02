"""Thread-safe pool of OpenAI-compatible endpoints for the v2 server-pool eval.

One model is served by N identical vLLM servers (one per GPU). Any client that
speaks the OpenAI chat API can push each request through the pool:

    pool = EndpointPool.from_env(os.environ['NANOVLM_VLLM_SERVER'])
    data = pool.post_chat(payload)          # dict of the /chat/completions JSON

Semantics:
- Per-request round-robin (thread-safe), so samples from every benchmark are
  interleaved across all servers and load self-balances.
- Failover: on connection errors / timeouts / 5xx the SAME payload is retried
  on the next endpoint; the failing endpoint goes into a short cooldown rather
  than being dropped, so a restarted server heals automatically.
- Fail-loud: when every endpoint has been tried and failed, raise. Never return
  a sentinel string - a garbage prediction recorded in the xlsx would be
  treated as a completed sample by the resume logic and silently poison scores.
- A single-endpoint pool behaves like a plain requests.post plus one retry,
  so existing single-server setups keep working unchanged.
"""
import threading
import time

import requests

__all__ = ['EndpointPool']


class EndpointPool:

    def __init__(self, urls, timeout=900, cooldown=45, max_cooldown=300):
        urls = [u.strip().rstrip('/') for u in urls if u and u.strip()]
        if not urls:
            raise ValueError('EndpointPool needs at least one endpoint URL')
        self.urls = urls
        self.timeout = timeout
        self.cooldown = cooldown
        self.max_cooldown = max_cooldown
        self._lock = threading.Lock()
        # start offset spread by pid so concurrent driver processes do not all
        # hit endpoint 0 on their first request
        import os
        self._idx = os.getpid() % len(urls)
        self._cool_until = {u: 0.0 for u in urls}
        self._strikes = {u: 0 for u in urls}

    @classmethod
    def from_env(cls, value, **kw):
        return cls([u for u in str(value).split(',')], **kw)

    # ------------------------------------------------------------------
    def _pick(self):
        now = time.time()
        with self._lock:
            n = len(self.urls)
            for _ in range(n):
                url = self.urls[self._idx % n]
                self._idx += 1
                if self._cool_until[url] <= now:
                    return url
            # every endpoint is cooling down: take the one that recovers first
            return min(self.urls, key=lambda u: self._cool_until[u])

    def _cool(self, url, cheap=False):
        # A wedged vLLM engine keeps accepting connections and never answers, so
        # a fixed short cooldown would send a fresh request into the same hole
        # every 45s and burn one client thread per timeout: back those off hard.
        # A refused connection is different - it costs nothing and is what a
        # server being restarted looks like, so keep re-testing it often.
        with self._lock:
            if cheap:
                self._cool_until[url] = max(self._cool_until[url],
                                            time.time() + self.cooldown)
                return
            self._strikes[url] += 1
            wait = min(self.cooldown * 2 ** (self._strikes[url] - 1), self.max_cooldown)
            self._cool_until[url] = time.time() + wait

    def _ok(self, url):
        with self._lock:
            self._strikes[url] = 0

    # public handles for clients that issue the HTTP call themselves (they own
    # their headers/proxies/error handling) but want the pool's balancing
    next_url = _pick
    cool = _cool
    ok = _ok

    # ------------------------------------------------------------------
    def post_chat(self, payload):
        """POST payload to <endpoint>/chat/completions with pool failover."""
        attempts = max(2, 2 * len(self.urls))
        last_err = None
        for _ in range(attempts):
            url = self._pick()
            try:
                resp = requests.post(f'{url}/chat/completions', json=payload,
                                     timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
                self._cool(url, cheap=not isinstance(e, requests.Timeout))
                continue
            if resp.status_code >= 500:
                last_err = RuntimeError(f'{url} -> HTTP {resp.status_code}: '
                                        f'{resp.text[:200]}')
                self._cool(url)
                continue
            # 4xx is a payload problem: retrying elsewhere cannot fix it
            resp.raise_for_status()
            self._ok(url)
            return resp.json()
        raise RuntimeError(
            f'All {len(self.urls)} endpoint(s) failed for this request; '
            f'last error: {last_err}. Aborting instead of recording a bogus '
            f'prediction (safe to re-run: completed samples are cached).')
