"""CPU-only checks for the Kimi K3.1 Bunya tooling.

No model, GPU, Apptainer, endpoint or Slurm job is needed: the launcher's
'plan' mode resolves the recipe in pure bash, and agentstress.py is driven
against an in-process fake server.

    python3 -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SERVE = ROOT / "serve-kimik31.sh"


def plan(**env):
    base = {"PATH": os.environ.get("PATH", os.defpath), "HOME": tempfile.gettempdir(),
            "KIMIK31_ENV": "/nonexistent"}
    base.update({k: str(v) for k, v in env.items()})
    r = subprocess.run(["bash", str(SERVE), "plan"], env=base, capture_output=True, text=True, timeout=30)
    return r


def parse_plan(out):
    env, argv, summary, hicache = {}, [], "", ""
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("# profile="):
            summary = line[2:]
        elif line.startswith("# hicache:"):
            hicache = line
        elif line.startswith("  ") and "=" in line and not line.strip().startswith("sglang"):
            k, v = line.strip().split("=", 1)
            env[k] = v
        elif line == "# argv:":
            argv = shlex.split(lines[i + 1])
    return summary, env, argv, hicache


def flagval(argv, flag):
    i = argv.index(flag)
    vals = []
    for a in argv[i + 1:]:
        if a.startswith("--"):
            break
        vals.append(a)
    return vals


@unittest.skipUnless(shutil.which("bash"), "bash required")
class RecipeTests(unittest.TestCase):
    """The argv must match upstream's verified MI355X Kimi-K3.1-Pro cells."""

    COMMON = ["--trust-remote-code", "--weight-loader-prefetch-checkpoints",
              "--enable-linear-replayssm-spec", "--speculative-use-block-verification"]

    def resolve(self, **env):
        r = plan(**env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return parse_plan(r.stdout)

    def test_lowlatency_matches_cookbook_cell(self):
        s, env, argv, _ = self.resolve(AGENTS=4)
        self.assertIn("profile=lowlatency", s)
        for f in self.COMMON + ["--enable-amd-monokernel"]:
            self.assertIn(f, argv)
        self.assertNotIn("--dcp-size", argv)
        self.assertNotIn("--enable-hierarchical-cache", argv)
        expect = {"--tp-size": ["8"], "--mem-fraction-static": ["0.85"], "--chunked-prefill-size": ["16384"],
                  "--max-running-requests": ["4"], "--cuda-graph-max-bs-decode": ["4"],
                  "--schedule-policy": ["lpm"], "--prefill-decode-interval": ["16"],
                  "--max-mamba-cache-size": ["150"], "--mamba-radix-cache-strategy": ["extra_buffer_lazy"],
                  "--cuda-graph-backend-prefill": ["breakable"],
                  "--cuda-graph-bs-prefill": "256 512 768 1024 1536 2048 3072 4096".split(),
                  "--speculative-algorithm": ["DFLASH"], "--speculative-dflash-block-size": ["6"],
                  "--speculative-draft-attention-backend": ["triton"],
                  "--speculative-draft-kv-cache-dtype": ["fp8_e4m3"],
                  "--reasoning-parser": ["kimi_k3"], "--tool-call-parser": ["kimi_k3"]}
        for f, v in expect.items():
            self.assertEqual(flagval(argv, f), v, f)
        self.assertEqual(env["SGLANG_AMD_MONO_K31_WIDE"], "1")
        self.assertEqual(env["SGLANG_ROCM_RUNTIME_RESERVE_GB"], "6")
        for k in ("SGLANG_USE_AITER", "SGLANG_AITER_K3_OPT", "AITER_FLYDSL_FORCE", "AITER_SITUV2_A8W4",
                  "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK"):
            self.assertEqual(env[k], "1", k)
        self.assertEqual(env["HSA_USERPTR_FOR_PAGED_MEM"], "0")
        self.assertEqual(env["SGLANG_SET_CPU_AFFINITY"], "0")
        for k in ("SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT", "SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM"):
            self.assertEqual(env[k], "1", k)
        self.assertEqual(env["SGLANG_TIMEOUT_KEEP_ALIVE"], "900")

    def test_single_agent_is_agentx_c1_point(self):
        _, _, argv, _ = self.resolve(AGENTS=1)
        self.assertEqual(flagval(argv, "--max-running-requests"), ["1"])
        self.assertEqual(flagval(argv, "--cuda-graph-max-bs-decode"), ["4"])
        self.assertEqual(flagval(argv, "--max-mamba-cache-size"), ["150"])
        self.assertEqual(flagval(argv, "--prefill-decode-interval"), ["16"])

    def test_throughput_has_hicache_and_no_monokernel(self):
        s, env, argv, hc = self.resolve(AGENTS=8)
        self.assertIn("profile=throughput ", s + " ")
        self.assertNotIn("--enable-amd-monokernel", argv)
        self.assertNotIn("SGLANG_AMD_MONO_K31_WIDE", env)
        self.assertIn("--enable-hierarchical-cache", argv)
        self.assertEqual(flagval(argv, "--hicache-write-policy"), ["write_back"])
        self.assertEqual(flagval(argv, "--dcp-size"), ["8"])
        self.assertEqual(flagval(argv, "--dcp-comm-backend"), ["a2a"])
        self.assertEqual(flagval(argv, "--mamba-full-memory-ratio"), ["0.65"])
        self.assertEqual(flagval(argv, "--prefill-decode-interval"), ["32"])
        self.assertEqual(env["SGLANG_ROCM_RUNTIME_RESERVE_GB"], "10")
        self.assertEqual(env["RUSTUP_TOOLCHAIN"], "stable")
        self.assertIn("SGLANG_HICACHE_MAMBA_HOST_RATIO", env)
        self.assertTrue(hc)

    def test_throughput_sizes_follow_inferencex_4928(self):
        # agents -> (max running = decode graph bs, draft tokens, chunk)
        cells = {5: (6, 6, 16384), 8: (6, 6, 16384), 16: (8, 5, 16384), 24: (13, 5, 16384),
                 32: (20, 5, 16384), 40: (48, 5, 32768), 48: (48, 5, 32768), 56: (56, 5, 32768)}
        for agents, (run, block, chunk) in cells.items():
            with self.subTest(agents=agents):
                r = plan(AGENTS=agents)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertNotIn("will queue", r.stderr)
                _, env, argv, _ = parse_plan(r.stdout)
                self.assertEqual(flagval(argv, "--max-running-requests"), [str(run)])
                self.assertEqual(flagval(argv, "--cuda-graph-max-bs-decode"), [str(run)])
                self.assertEqual(flagval(argv, "--speculative-dflash-block-size"), [str(block)])
                self.assertEqual(flagval(argv, "--chunked-prefill-size"), [str(chunk)])
                self.assertNotIn("SGLANG_OPT_DFLASH_RING_LOCS_FUSED", env)

    def test_retired_profiles_rejected(self):
        for prof in ("mono-dcp8", "throughput-wide"):
            r = plan(PROFILE=prof)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("retired", r.stderr)

    def test_hicache_scaled_to_bunya_gtt_not_cookbook(self):
        # Upstream's 2.5 / 10 pins ~1.4 TB: over Bunya's 1133 GiB GTT. Must scale down.
        _, env, argv, hc = self.resolve(AGENTS=16)
        ratio = float(flagval(argv, "--hicache-ratio")[0])
        self.assertLess(ratio, 2.5)
        self.assertGreater(ratio, 1.0)
        self.assertLess(int(env["SGLANG_HICACHE_MAMBA_HOST_RATIO"]), 10)
        m = re.search(r"~(\d+) GiB pinned of (\d+) GiB", hc)
        self.assertTrue(m, hc)
        self.assertLess(int(m.group(1)), int(m.group(2)) * 0.9)

    def test_explicit_overrides_win(self):
        _, env, argv, _ = self.resolve(AGENTS=4, MAX_RUNNING_REQUESTS=2, DFLASH_BLOCK_SIZE=4,
                                       CONTEXT_LEN=262144, HICACHE_RATIO="2.0", PROFILE="throughput")
        self.assertEqual(flagval(argv, "--max-running-requests"), ["2"])
        self.assertEqual(flagval(argv, "--speculative-dflash-block-size"), ["4"])
        self.assertEqual(flagval(argv, "--context-length"), ["262144"])
        self.assertEqual(flagval(argv, "--hicache-ratio"), ["2.0"])

    def test_spec_none_drops_all_draft_flags(self):
        _, env, argv, _ = self.resolve(SPECULATIVE="none")
        self.assertFalse([a for a in argv if a.startswith("--speculative")])
        self.assertNotIn("--enable-linear-replayssm-spec", argv)
        # SGLang's monokernel refuses non-speculative setups at startup.
        self.assertNotIn("--enable-amd-monokernel", argv)
        self.assertNotIn("SGLANG_AMD_MONO_K31_WIDE", env)

    def test_monokernel_needs_block_6_or_8(self):
        _, _, argv, _ = self.resolve(DFLASH_BLOCK_SIZE=5)
        self.assertNotIn("--enable-amd-monokernel", argv)
        _, _, argv, _ = self.resolve(DFLASH_BLOCK_SIZE=8)
        self.assertIn("--enable-amd-monokernel", argv)
        for env in (dict(MONOKERNEL=1, SPECULATIVE="none"), dict(MONOKERNEL=1, DFLASH_BLOCK_SIZE=5)):
            r = plan(**env)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("DFLASH_BLOCK_SIZE 6 or 8", r.stderr)

    def test_no_k3_only_flags_leak_into_k31(self):
        # K3.1 pins DSA to triton on ROCm and forces fp8 KV; the K3 launcher's
        # --attention-backend/--dtype defaults must not appear.
        _, env, argv, _ = self.resolve()
        for f in ("--attention-backend", "--dtype", "--kv-cache-dtype", "--speculative-dspark-block-size"):
            self.assertNotIn(f, argv)
        self.assertNotIn("SGLANG_MLA_DECODE_TUNE", env)
        self.assertIn("<redacted>", argv)

    def test_rejections(self):
        for env, msg in ((dict(AGENTS=57), "56"), (dict(KV_CACHE_DTYPE="bfloat16"), "fp8"),
                         (dict(SPECULATIVE="dspark"), "DFLASH"), (dict(AGENTS=0), "positive"),
                         (dict(MONOKERNEL=1, HICACHE="on"), "KV"),
                         (dict(AITER_GPU_ARCHS="gfx942;gfx950"), "exactly one")):
            with self.subTest(env=env):
                r = plan(**env)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(msg, r.stderr)

    def test_extra_env_and_args(self):
        _, env, argv, _ = self.resolve(EXTRA_ENV="FOO_BAR=1 SGLANG_X=y", EXTRA_ENGINE_ARGS="--foo 3")
        self.assertEqual(env["FOO_BAR"], "1")
        self.assertEqual(argv[-2:], ["--foo", "3"])
        self.assertNotEqual(plan(EXTRA_ENV="bad").returncode, 0)

    def test_presharded_loader_config(self):
        _, _, argv, _ = self.resolve(LOAD_FORMAT="presharded", PRESHARDED_PATH="/s/p", WEIGHT_LOAD_THREADS=8, AGENTS=16)
        cfg = json.loads(flagval(argv, "--model-loader-extra-config")[0])
        self.assertEqual(cfg, {"enable_multithread_load": True, "num_threads": 8,
                               "presharded_path": "/s/p", "draft_presharded_path": "/s/p/dflash"})


class EnvTemplateTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bash"), "bash required")
    def test_example_resolves_to_launcher_defaults(self):
        # Sourcing the example with nothing set must produce the same plan as no config.
        with tempfile.TemporaryDirectory() as d:
            a = plan(KIMIK31_ENV=str(ROOT / "kimik31-env.example"))
            b = plan()
            self.assertEqual(a.returncode, 0, a.stderr)
            self.assertEqual(a.stdout, b.stdout)

    def test_example_has_no_secrets(self):
        text = (ROOT / "kimik31-env.example").read_text()
        self.assertNotRegex(text, r"hf_[A-Za-z0-9]{20,}")
        self.assertIn('HF_TOKEN="${HF_TOKEN:-}"', text)

    def test_gitignore_keeps_local_config_out(self):
        self.assertIn("kimik31.env", (ROOT / ".gitignore").read_text().split())


def run_stress(outcome="clean", args=("60000", "20000"), env=None):
    requests = []

    def fake_urlopen(request, timeout):
        body = json.loads(request.data)
        requests.append(body)
        if outcome == "transport":
            raise OSError("synthetic connection failure")
        text = body["messages"][-1]["content"]
        code = re.findall(r"ticket for this section is ([0-9]{6}-[a-z]+)\.", text)[-1]
        reply = {"pad": "[PAD]", "missing": "No ticket found."}.get(outcome, code + "; it configures the image.")
        events = [{"choices": [{"delta": {"reasoning_content": "Looking for the ticket."}}]},
                  {"choices": [{"delta": {"content": reply}}]},
                  {"choices": [], "usage": {"completion_tokens": 24, "prompt_tokens": 100,
                                            "prompt_tokens_details": {"cached_tokens": 60}}}]
        data = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
        return io.BytesIO(data + b"data: [DONE]\n\n")

    argv = [str(ROOT / "agentstress.py"), "http://unused.invalid", "k", "kimi-k3.1-pro", *args]
    out = io.StringIO()
    with patch.object(sys, "argv", argv), patch("urllib.request.urlopen", fake_urlopen), \
            patch.dict(os.environ, env or {}), contextlib.redirect_stdout(out):
        try:
            runpy.run_path(argv[0], run_name="__main__")
        except SystemExit as exc:
            return exc.code, requests, out.getvalue()
    raise AssertionError("agentstress did not exit")


class StressTests(unittest.TestCase):
    def test_clean_run_replays_reasoning_content(self):
        code, reqs, out = run_stress()
        self.assertEqual(code, 0, out)
        self.assertEqual(len(reqs), 3)
        last = reqs[-1]["messages"]
        assistants = [m for m in last if m["role"] == "assistant"]
        self.assertEqual(len(assistants), 2)
        self.assertTrue(all(m.get("reasoning_content") for m in assistants))
        self.assertEqual(reqs[0]["reasoning_effort"], "low")
        self.assertEqual((reqs[0]["temperature"], reqs[0]["top_p"]), (1.0, 0.95))
        self.assertIn("cached 60/100", out)

    def test_effort_env(self):
        _, reqs, _ = run_stress(env={"AGENTSTRESS_EFFORT": "max"})
        self.assertEqual(reqs[0]["reasoning_effort"], "max")

    def test_outcomes(self):
        for outcome, status in (("pad", 1), ("transport", 2), ("missing", 0)):
            with self.subTest(outcome=outcome):
                self.assertEqual(run_stress(outcome)[0], status)


class MediumEffortShimTests(unittest.TestCase):
    """shims/sitecustomize.py remaps reasoning_effort 'medium' (HTTP 500 otherwise)."""

    FAKE = (
        "_KIMI_K3_EFFORT_TIERS = {'minimal': 'low', 'low': 'low', 'medium': 'high',"
        " 'high': 'high', 'xhigh': 'max', 'max': 'max'}\n"
        "_KIMI_K31_EFFORT_TIERS = {**_KIMI_K3_EFFORT_TIERS, 'medium': 'medium'}\n"
    )

    def run_fake(self, effort):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp, "sglang", "srt", "entrypoints", "openai")
            pkg.mkdir(parents=True)
            for d in [pkg, *pkg.parents]:
                if d == Path(tmp):
                    break
                (d / "__init__.py").touch()
            (pkg / "serving_chat.py").write_text(self.FAKE)
            env = {"PATH": os.environ.get("PATH", os.defpath),
                   "PYTHONPATH": f"{ROOT / 'shims'}{os.pathsep}{tmp}"}
            if effort is not None:
                env["K31_MEDIUM_EFFORT"] = effort
            code = ("import sglang.srt.entrypoints.openai.serving_chat as m;"
                    "print(m._KIMI_K31_EFFORT_TIERS['medium'], m._KIMI_K3_EFFORT_TIERS['medium'])")
            r = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp,
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout.split(), r.stderr

    def test_remaps_medium_to_high(self):
        (k31, k3), err = self.run_fake("high")
        self.assertEqual((k31, k3), ("high", "high"))
        self.assertIn("[k31 shim]", err)

    def test_inactive_without_env_or_off(self):
        for effort in (None, "off"):
            (k31, _), err = self.run_fake(effort)
            self.assertEqual(k31, "medium")
            self.assertNotIn("[k31 shim] reasoning_effort", err)

    def test_rejects_unknown_target(self):
        (k31, _), err = self.run_fake("medium")
        self.assertEqual(k31, "medium")
        self.assertIn("ignoring", err)

    def test_presharded_allowed_with_monokernel(self):
        r = plan(LOAD_FORMAT="presharded", PRESHARDED_PATH="/s/p", AGENTS=4)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--enable-amd-monokernel", r.stdout)
        text = SERVE.read_text()
        self.assertIn("shim_env+=(--env K31_PRESHARDED_POSTLOAD=1)", text)

    def test_launcher_binds_shim(self):
        text = SERVE.read_text()
        self.assertIn('MEDIUM_EFFORT="${MEDIUM_EFFORT:-auto}"', text)
        self.assertIn('--env PYTHONPATH=/opt/k31-shims', text)
        self.assertIn('K31_FINGERPRINT_DIR', text)
        self.assertIn('${effort_args[@]+"${effort_args[@]}"}', text)


class ShimPatchTests(unittest.TestCase):
    """Fake sglang modules: each opt-in patch applies on import, and only when asked."""

    def run_fake(self, files, code, env):
        with tempfile.TemporaryDirectory() as tmp:
            for rel, text in files.items():
                path = Path(tmp, rel)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                for d in path.parents:
                    if d == Path(tmp):
                        break
                    (d / "__init__.py").touch()
            full = {"PATH": os.environ.get("PATH", os.defpath),
                    "PYTHONPATH": f"{ROOT / 'shims'}{os.pathsep}{tmp}", **env}
            r = subprocess.run([sys.executable, "-c", code], env=full, cwd=tmp,
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout.strip(), r.stderr

    LOADER = {"sglang/srt/model_loader/loader.py":
              "class PreshardedModelLoader:\n"
              "    def _load_from_presharded(self, model):\n        return model\n"}
    LOAD_CODE = ("from sglang.srt.model_loader.loader import PreshardedModelLoader as L\n"
                 "class M:\n    n = 0\n    def post_load_weights(self): M.n += 1\n"
                 "m = L()._load_from_presharded(M()); print(M.n)")

    def test_presharded_postload_runs_post_load_weights(self):
        out, err = self.run_fake(self.LOADER, self.LOAD_CODE, {"K31_PRESHARDED_POSTLOAD": "1"})
        self.assertEqual(out, "1")
        self.assertIn("post_load_weights()", err)

    def test_presharded_postload_off_by_default(self):
        out, _ = self.run_fake(self.LOADER, self.LOAD_CODE, {})
        self.assertEqual(out, "0")

    def test_medium_remap_in_relocated_table(self):
        files = {"sglang/srt/entrypoints/openai/serving_kimi_k3.py":
                 "_KIMI_K3_LEVEL_BY_TIER = {'medium': 'high'}\n"
                 "_KIMI_K31_LEVEL_BY_TIER = {**_KIMI_K3_LEVEL_BY_TIER, 'medium': 'medium'}\n",
                 "sglang/srt/entrypoints/openai/serving_chat.py": "X = 1\n"}
        code = ("import sglang.srt.entrypoints.openai.serving_chat\n"
                "import sglang.srt.entrypoints.openai.serving_kimi_k3 as m\n"
                "print(m._KIMI_K31_LEVEL_BY_TIER['medium'])")
        out, err = self.run_fake(files, code, {"K31_MEDIUM_EFFORT": "high"})
        self.assertEqual(out, "high")
        self.assertNotIn("NOT applied", err)


class SecretsTests(unittest.TestCase):
    """No tracked file may carry a credential. SGLang prints server_args (API key
    included) into its log, and a raw log copied into logs/ leaked the key once."""

    PATTERNS = [
        re.compile(r"'(?:admin_)?api_key'\s*:\s*'(?!<redacted>)[^']+'"),
        re.compile(r"--(?:admin-)?api-key[ =](?!<redacted>|sk-\.\.\.|\"\$|\$|<key>|K\])\S{12,}"),
        re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
        re.compile(r"\b(?:ghp|gho|ghs)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ]

    def test_no_credentials_in_tracked_files(self):
        r = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            self.skipTest("not a git checkout")
        hits = []
        for rel in filter(None, r.stdout.split("\0")):
            path = ROOT / rel
            if not path.is_file():
                continue
            text = path.read_bytes().decode("utf-8", "replace")
            for pat in self.PATTERNS:
                m = pat.search(text)
                if m:
                    hits.append(f"{rel}: {m.group(0)[:40]}...")
        self.assertEqual(hits, [], "credentials in tracked files (use ./serve-kimik31.sh savelog)")


# A laptop config after Kimi Code rewrote it (sentinels and comments dropped),
# then kimicode-setup.sh appended its block again: the shape of the 9 Dec
# "failed to decode config.toml as toml" report.
KIMI_REWRITTEN_CONFIG = """telemetry = false
default_model = "kimik31-bunya/kimi-k3.1-pro"

[providers.kimik3-bunya]
type = "openai"
base_url = "http://localhost:30000/v1"
api_key = "REDACTED"

[providers.kimik31-bunya]
type = "openai"
base_url = "http://localhost:30000/v1"
api_key = "REDACTED"

[models."kimik3-bunya/kimi-k3"]
provider = "kimik3-bunya"
model = "kimi-k3"
max_context_size = 1048576

[models."kimik31-bunya/kimi-k3.1-pro"]
provider = "kimik31-bunya"
model = "kimi-k3.1-pro"
max_context_size = 1048576
capabilities = [ "thinking", "tool_use" ]

# >>> other-tool >>>
[[hooks]]
event = "PreToolUse"
command = "true"
# <<< other-tool <<<

# >>> kimik31-bunya (managed by kimicode-setup.sh) >>>
[providers.kimik31-bunya]
type = "openai"
base_url = "http://localhost:30000/v1"
api_key = "REDACTED"

[models."kimik31-bunya/kimi-k3.1-pro"]
provider = "kimik31-bunya"
model = "kimi-k3.1-pro"
# <<< kimik31-bunya <<<
"""


class KimiCodeSetupTests(unittest.TestCase):
    OURS = ("[providers.kimik31-bunya]", '[models."kimik31-bunya/kimi-k3.1-pro"]')

    def run_setup(self, cfg):
        env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": str(cfg.parent)}
        subprocess.run(["bash", str(ROOT / "kimicode-setup.sh"), "--host", "localhost",
                        "--api-key", "sk-test", "--context", "1048576", "--config", str(cfg)],
                       env=env, check=True, capture_output=True, text=True, timeout=30)
        return cfg.read_text()

    def assert_clean(self, text):
        lines = text.splitlines()
        for header in self.OURS:
            self.assertEqual(lines.count(header), 1, header)
        for kept in ("[providers.kimik3-bunya]", '[models."kimik3-bunya/kimi-k3"]',
                     "# >>> other-tool >>>", "# <<< other-tool <<<", "telemetry = false"):
            self.assertIn(kept, lines)
        self.assertEqual(lines.count("[[hooks]]"), 1)
        self.assertNotIn("\n\n\n", text)
        try:
            import tomllib
        except ImportError:
            return
        tomllib.loads(text)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("awk"), "bash and awk required")
    def test_dedupes_tables_that_lost_their_sentinels(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "config.toml"
            cfg.write_text(KIMI_REWRITTEN_CONFIG)
            first = self.run_setup(cfg)
            self.assert_clean(first)
            self.assertIn('api_key = "sk-test"', first)
            # A rerun is a no-op, and so is a rerun after Kimi drops comments again.
            self.assertEqual(self.run_setup(cfg), first)
            cfg.write_text("\n".join(l for l in first.splitlines() if not l.startswith("# >>> kimik31")
                                     and not l.startswith("# <<< kimik31")) + "\n")
            self.assert_clean(self.run_setup(cfg))


class SyntaxAndDocsTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bash"), "bash required")
    def test_shell_syntax(self):
        for p in list(ROOT.glob("*.sh")) + list(ROOT.glob("*.sbatch")) + [ROOT / "kimik31-env.example"]:
            with self.subTest(path=p.name):
                subprocess.run(["bash", "-n", str(p)], check=True, capture_output=True, timeout=10)

    def test_executables(self):
        for n in ("serve-kimik31.sh", "bench-kimik31.sh", "serve-kimik31.sbatch", "agentstress.py",
                  "opencode-setup.sh", "kimicode-setup.sh"):
            self.assertTrue(os.access(ROOT / n, os.X_OK), n)

    def test_doc_links_resolve(self):
        def slugs(path):
            out, seen, fenced = set(), {}, False
            for line in path.read_text().splitlines():
                if line.startswith("```"):
                    fenced = not fenced
                    continue
                m = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)
                if fenced or not m:
                    continue
                s = re.sub(r"[^\w\- ]", "", re.sub(r"<[^>]*>", "", m.group(1).lower())).replace(" ", "-")
                n = seen.get(s, 0); seen[s] = n + 1
                out.add(s + (f"-{n}" if n else ""))
            return out
        for path in [ROOT / "README.md"] + sorted((ROOT / "docs").rglob("*.md")):
            for target in re.findall(r"(?<!!)\[[^\]]+\]\(([^\s)]+)\)", path.read_text()):
                parts = urlsplit(target)
                if parts.scheme or parts.netloc:
                    continue
                with self.subTest(source=path.name, target=target):
                    linked = (path.parent / unquote(parts.path)).resolve() if parts.path else path
                    self.assertTrue(linked.exists(), "missing link target")
                    if parts.fragment and linked.suffix == ".md":
                        self.assertIn(parts.fragment, slugs(linked))


if __name__ == "__main__":
    unittest.main()
