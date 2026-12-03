"""Start / stop the local OpenAI-compatible servers: the evaluated model (vLLM or llama.cpp, through
the inference repo's serve.sh) and the LLM judge (vLLM)."""
import json
import os
import os.path as osp
import signal
import subprocess
import threading
import time
import urllib.request

JUDGE_MODEL = 'Qwen/Qwen3.6-27B-FP8'
JUDGE_TEMPLATE = osp.join(osp.dirname(osp.abspath(__file__)), 'judge', 'qwen3.6_nothink.jinja')


class Server:
    def __init__(self, cmd, gpus, port, log_file, health, env=None, model=None):
        self.cmd, self.port, self.health, self.log_file, self.model = cmd, port, health, log_file, model
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, **(env or {}))
        self.log = open(log_file, 'w')
        self.restarts = 0
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(self.cmd, env=self.env, stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True)

    @property
    def url(self):
        return f'http://127.0.0.1:{self.port}/v1/chat/completions'

    def ready(self):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{self.port}{self.health}', timeout=5) as r:
                return r.status == 200
        except Exception:
            return False

    def responds(self, timeout):
        """Whether a one-token request completes: catches servers that are up but stuck."""
        body = json.dumps(dict(model=self.model, max_tokens=1, temperature=0,
                               messages=[dict(role='user', content='Hi')])).encode()
        req = urllib.request.Request(self.url, data=body, headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def alive(self):
        return self.proc.poll() is None

    def kill(self):
        if self.alive():
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()

    def restart(self):
        self.kill()
        self.restarts += 1
        self.log.write(f'\n[vp2eval] restarting this server (restart {self.restarts})\n')
        self.log.flush()
        self._start()

    def stop(self):
        self.kill()
        self.log.close()


class Watchdog:
    """Restarts a model server that exited or stopped answering (one checker thread per server).
    Requests in flight on it fail and are retried by the client on the other servers."""

    def __init__(self, servers, interval=60, timeout=300, startup=3600, log=print):
        self.servers, self.interval, self.timeout, self.startup, self.log = servers, interval, timeout, startup, log
        self.stopped = threading.Event()
        self.threads = [threading.Thread(target=self._watch, args=(s,), daemon=True) for s in servers]

    def _watch(self, s):
        restarted, misses = None, 0
        while not self.stopped.wait(self.interval):
            if restarted is not None:           # give a restarted server time to load
                if s.alive() and not s.ready() and time.time() - restarted < self.startup:
                    continue
                restarted = None
            if s.alive() and s.responds(self.timeout):
                misses = 0
                continue
            misses += 1
            # a busy server can be slow to answer once; a stuck one never answers again
            if s.alive() and misses < 2:
                continue
            if self.stopped.is_set():
                return
            misses = 0
            self.log(f'model server on port {s.port} {"stopped answering" if s.alive() else "exited"}, '
                     f'restarting it (see {s.log_file})')
            s.restart()
            restarted = time.time()

    def start(self):
        for t in self.threads:
            t.start()

    def stop(self):
        self.stopped.set()


def wait_ready(servers, timeout=3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for s in servers:
            if not s.alive():
                raise RuntimeError(f'server on port {s.port} exited during startup, see {s.log_file}')
        if all(s.ready() for s in servers):
            return
        time.sleep(10)
    raise TimeoutError(f'servers not ready after {timeout}s')


def stop_all(servers):
    for s in servers:
        s.stop()


def start_model_servers(repo, backend, model, gpu_groups, port_base, log_dir, model_path=None, lm_file=None,
                        mmproj_file=None, vllm_bin=None, llama_server=None, extra_args=()):
    """One model server per GPU group, started with the inference repo's own serve.sh, so the
    evaluated server is the one users run. The evaluation only adds options through SERVE_ARGS:
    vLLM --enforce-eager (as the reported scores were measured) and --reasoning-parser qwen3
    (requests disable thinking), llama.cpp 4 slots sharing one KV cache; vLLM's per-request image
    limit is lifted for the multi-image benchmarks."""
    from vp2eval import inference_repo as ir
    size = model.split('-')[-1]                       # VisionPsy2-850M -> 850M
    vllm_bin = vllm_bin or ir.vllm_bin(repo)
    servers = []
    for i, gpus in enumerate(gpu_groups):
        port = port_base + i
        env = dict(MODEL=size, HOST='127.0.0.1', PORT=str(port))
        if backend == 'vllm':
            script = ir.vllm_serve(repo)
            serve_args = ['--enforce-eager', '--reasoning-parser', 'qwen3',
                          '--tensor-parallel-size', str(len(gpus.split(','))), *extra_args]
            env.update(CKPT=model_path, GPU_MEM_UTIL='0.90', LIMIT_MM_IMAGE='', SERVE_ARGS=' '.join(serve_args),
                       VLLM_PORT=str(port_base + 1000 + 50 * i),
                       PATH=osp.dirname(vllm_bin) + os.pathsep + os.environ.get('PATH', ''))
            health = '/v1/models'
        else:
            script = ir.llama_serve(repo)
            env.update(BACKEND='cuda', LM=lm_file, MMPROJ=mmproj_file, SERVER=llama_server or ir.llama_server_bin(repo),
                       SERVE_ARGS=' '.join(['-np', '4', '--kv-unified', '--no-webui', *extra_args]))
            health = '/health'
        servers.append(Server(['bash', script], gpus, port, osp.join(log_dir, f'model_server_{i}.log'), health,
                              env=env, model=model))
    return servers

def start_judge(gpu_groups, port_base, log_dir, vllm_bin='vllm'):
    """One Qwen3.6-27B-FP8 judge per GPU group (thinking disabled by the chat template). --max-num-seqs:
    recent vLLM defaults to 1024 sequences, more than the hybrid model's Mamba cache holds.

    vllm_bin is the `vllm` executable that serves it (by default the one of the model servers)."""
    import tempfile
    cache = tempfile.mkdtemp(prefix='vp2judge_')
    servers = []
    for i, gpus in enumerate(gpu_groups):
        port = port_base + i
        cmd = [vllm_bin, 'serve', JUDGE_MODEL, '--served-model-name', JUDGE_MODEL, '--host', '127.0.0.1',
               '--port', str(port), '--tensor-parallel-size', str(len(gpus.split(','))),
               '--gpu-memory-utilization', '0.94', '--max-model-len', '49152', '--kv-cache-dtype', 'fp8',
               '--max-num-seqs', '256', '--chat-template', JUDGE_TEMPLATE,
               '--mm-processor-kwargs', '{"max_pixels": 2000000, "min_pixels": 65536}']
        # one compile cache per server: concurrent servers (and runs sharing a home folder) corrupt a shared one
        env = dict(VLLM_PORT=str(port_base + 2000 + 50 * i), TORCHINDUCTOR_CACHE_DIR=osp.join(cache, f'inductor_{i}'),
                   VLLM_CACHE_ROOT=osp.join(cache, f'vllm_{i}'))
        servers.append(Server(cmd, gpus, port, osp.join(log_dir, f'judge_server_{i}.log'), '/v1/models',
                              env=env))
    return servers
