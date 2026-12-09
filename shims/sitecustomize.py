"""K3.1 serving shims, loaded into the SGLang container by serve-kimik31.sh.

serve-kimik31.sh binds this directory into the container and puts it first on
PYTHONPATH, so Python imports this file at startup in every process. It only
installs import hooks; nothing heavy is imported here. Each patch is opt-in
through its environment variable and touches one sglang module once it loads.

reasoning_effort "medium" (K31_MEDIUM_EFFORT=low|high|max)
    SGLang (the pinned de0f4918 and v1.0.0/main as of Dec 2026) treats "medium"
    as a native K3.1 tier and passes it to the chat template. The checkpoint's
    tokenizer (encoding_k3.py, still at 80aff651) only accepts low/high/max and
    asserts on anything else, so every client that defaults to medium (most
    OpenAI-style agent clients) gets HTTP 500. This remaps medium to the given
    tier, as SGLang already does for Kimi K3. The table lives in serving_chat
    on the pinned image and in serving_kimi_k3 on later builds.

Presharded post-load (K31_PRESHARDED_POSTLOAD=1)
    PreshardedModelLoader._load_from_presharded never calls the model's
    post_load_weights(). For K3.1 that step builds the merged decode buffers
    (KDA in_proj, MoE front, indexer k-gate, MLA w_kc/w_vc, o_proj full weight),
    all as views of, or copies derived from, parameters it does not modify;
    without it the monokernel refuses to start. This calls it after a
    presharded load, which is what the normal load path does inside
    model.load_weights(). Validate with K31_FINGERPRINT_DIR before trusting it.

Tensor fingerprint (K31_FINGERPRINT_DIR=/path)
    Right after the model loads (before graph capture), every rank writes a
    JSON fingerprint of every tensor reachable from the model's modules:
    parameters, buffers and plain tensor attributes, private merged buffers
    included. Compare a normal load with a presharded one to prove they match.
"""

import importlib.abc
import importlib.util
import os
import sys


def _log(msg):
    print(f"[k31 shim] {msg}", file=sys.stderr, flush=True)


# ── reasoning_effort "medium" ───────────────────────────────────────────────

_MEDIUM = os.environ.get("K31_MEDIUM_EFFORT", "").strip()


def _remap_medium(module, attr, warn_missing):
    tiers = getattr(module, attr, None)
    if not isinstance(tiers, dict):
        if warn_missing:
            _log(f"{attr} not found in {module.__name__}; medium-effort remap NOT applied")
        return
    if tiers.get("medium") == _MEDIUM:
        return
    old = tiers.get("medium")
    tiers["medium"] = _MEDIUM  # in place: the K3.1 tier lookup returns this dict
    _log(f"reasoning_effort 'medium' -> thinking_effort '{_MEDIUM}' "
         f"(was {old!r}; checkpoint accepts low/high/max)")


def _patch_serving_chat(module):
    # Pinned image: the table is here. Later builds moved it (no warning then).
    _remap_medium(module, "_KIMI_K31_EFFORT_TIERS", warn_missing=False)


def _patch_serving_kimi_k3(module):
    _remap_medium(module, "_KIMI_K31_LEVEL_BY_TIER", warn_missing=True)


# ── presharded post-load ────────────────────────────────────────────────────

def _patch_loader(module):
    cls = getattr(module, "PreshardedModelLoader", None)
    fn = getattr(cls, "_load_from_presharded", None)
    if fn is None:
        _log("PreshardedModelLoader._load_from_presharded not found; presharded post-load NOT applied")
        return
    if getattr(fn, "_k31_postload", False):
        return

    def _load_from_presharded(self, *args, **kwargs):
        model = fn(self, *args, **kwargs)
        hook = getattr(model, "post_load_weights", None)
        if callable(hook):
            hook()
            _log(f"presharded load: ran {type(model).__name__}.post_load_weights()")
        return model

    _load_from_presharded._k31_postload = True
    cls._load_from_presharded = _load_from_presharded
    _log("presharded loads will run the model's post_load_weights()")


# ── tensor fingerprint ──────────────────────────────────────────────────────

_FP_DIR = os.environ.get("K31_FINGERPRINT_DIR", "").strip()


def _tensor_sig(t):
    import torch

    meta = [list(t.shape), str(t.dtype), list(t.stride())]
    if t.numel() == 0 or t.device.type == "meta":
        return meta + ["0", "0"]
    x = t.detach()
    if not x.is_contiguous():
        x = x.contiguous()
    b = x.reshape(-1).view(torch.uint8)
    n, s1, s2, step = b.numel(), 0, 0, 1 << 28
    for i in range(0, n, step):
        c = b[i:i + step].to(torch.int32)
        w = (torch.arange(i, i + c.numel(), device=c.device, dtype=torch.int64) % 251 + 1).to(torch.int32)
        s1 += int(c.sum(dtype=torch.int64))
        s2 += int((c * w).sum(dtype=torch.int64))  # position-weighted: catches permutations
        del c, w
    return meta + [str(s1), str(s2)]


def _fingerprint(model, out_dir):
    import json
    import torch

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    res, seen = {}, set()

    def visit(name, obj, depth):
        if isinstance(obj, torch.Tensor):
            res[name] = _tensor_sig(obj)
            return
        if depth > 3 or obj is None or isinstance(obj, (torch.nn.Module, str, bytes, int, float, bool)):
            return
        if isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                visit(f"{name}[{i}]", v, depth + 1)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, (str, int)):
                    visit(f"{name}.{k}", v, depth + 1)
        elif type(obj).__module__.split(".")[0] in ("sglang", "types") and hasattr(obj, "__dict__"):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            for k, v in vars(obj).items():
                visit(f"{name}.{k}", v, depth + 1)

    for mname, mod in model.named_modules():
        for k, v in vars(mod).items():
            if k in ("_modules", "_forward_hooks", "_forward_pre_hooks", "_backward_hooks") or k.startswith("__"):
                continue
            if k in ("_parameters", "_buffers"):
                for pk, pv in v.items():
                    if pv is not None:
                        visit(f"{mname}.{pk}", pv, 0)
                continue
            visit(f"{mname}.{k}", v, 0)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"fp-{type(model).__name__}-rank{rank}.json")
    with open(path, "w") as f:
        json.dump(res, f, sort_keys=True)
    _log(f"fingerprint: {len(res)} tensors -> {path}")


def _patch_model_runner(module):
    orig = getattr(module, "install_monokernel_forward", None)
    if orig is None or getattr(orig, "_k31_fp", False):
        if orig is None:
            _log("model_runner.install_monokernel_forward not found; fingerprint NOT installed")
        return

    def install_monokernel_forward(*args, **kwargs):
        model = kwargs.get("model", args[0] if args else None)
        try:
            _fingerprint(model, _FP_DIR)
        except Exception as exc:  # diagnostics must never stop the server
            _log(f"fingerprint failed: {exc!r}")
        return orig(*args, **kwargs)

    install_monokernel_forward._k31_fp = True
    module.install_monokernel_forward = install_monokernel_forward
    _log(f"tensor fingerprints will be written to {_FP_DIR}")


# ── stack dumps on demand ───────────────────────────────────────────────────
# `kill -USR1 <pid>` makes any process print every thread's Python stack to
# stderr (the server log). py-spy cannot attach on Bunya (ptrace is denied), so
# this is how to see where a hung scheduler is stuck. SGLang does not use SIGUSR1.
if os.environ.get("K31_STACK_SIGNAL", "1") != "0":
    try:
        import faulthandler
        import signal

        _stack_dir = os.environ.get("K31_STACK_DIR", "").strip()
        if _stack_dir:  # one file per process: concurrent dumps to one log interleave
            os.makedirs(_stack_dir, exist_ok=True)
            _STACK_FILE = open(os.path.join(_stack_dir, f"stack-{os.getpid()}.txt"), "a")
            faulthandler.register(signal.SIGUSR1, file=_STACK_FILE, all_threads=True)
        else:
            faulthandler.register(signal.SIGUSR1, all_threads=True)
    except Exception:  # never let diagnostics stop the server starting
        pass


# ── import hook plumbing ────────────────────────────────────────────────────

_PATCHES = {}
if _MEDIUM and _MEDIUM.lower() != "off":
    if _MEDIUM in ("low", "high", "max"):
        _PATCHES["sglang.srt.entrypoints.openai.serving_chat"] = _patch_serving_chat
        _PATCHES["sglang.srt.entrypoints.openai.serving_kimi_k3"] = _patch_serving_kimi_k3
    else:
        _log(f"K31_MEDIUM_EFFORT={_MEDIUM!r} is not low/high/max; ignoring")
if os.environ.get("K31_PRESHARDED_POSTLOAD", "") == "1":
    _PATCHES["sglang.srt.model_loader.loader"] = _patch_loader
if _FP_DIR:
    _PATCHES["sglang.srt.model_executor.model_runner"] = _patch_model_runner


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, inner, patch):
        self._inner, self._patch = inner, patch

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        self._patch(module)

    def __getattr__(self, name):  # get_source/get_code etc. for tracebacks
        return getattr(self._inner, name)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._pending = dict(_PATCHES)
        self._busy = set()

    def find_spec(self, name, path=None, target=None):
        patch = self._pending.get(name)
        if patch is None or name in self._busy:
            return None
        self._busy.add(name)  # find_spec below must not recurse into us
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self._busy.discard(name)
        if spec is None or spec.loader is None:
            return None
        del self._pending[name]
        spec.loader = _PatchingLoader(spec.loader, patch)
        if not self._pending:
            sys.meta_path.remove(self)
        return spec


if _PATCHES:
    sys.meta_path.insert(0, _PatchFinder())


# Chain to the next sitecustomize on sys.path (the image ships Debian's
# apport hook), so shadowing it changes nothing else.
def _chain():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in sys.path:
        if os.path.abspath(d or os.curdir) == here:
            continue
        f = os.path.join(d, "sitecustomize.py")
        if os.path.isfile(f):
            with open(f) as fh:
                code = compile(fh.read(), f, "exec")
            exec(code, {"__name__": "sitecustomize", "__file__": f})
            return


try:
    _chain()
except Exception as exc:  # never let a chained hook stop the server starting
    _log(f"chained sitecustomize failed: {exc}")
