"""gen_backend.py and tools/vllm_generate.py: which backend answers an evaluation, and how much GPU memory
vLLM is given. None of this needs torch, vllm or a GPU."""
import importlib.util
import json
import os
import stat
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import gen_backend  # noqa: E402

GIB = 2 ** 30


def vllm_generate():
    spec = importlib.util.spec_from_file_location("vllm_generate", os.path.join(REPO, "tools", "vllm_generate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_budget_leaves_the_student_alone():
    assert gen_backend.vllm_budget(None, 10.0) == (10.0, 4.0)
    assert gen_backend.vllm_budget(1.11, 10.0) == (10.0, 4.0)     # Qwen3-0.6B in bf16


def test_budget_makes_room_for_the_teacher():
    assert gen_backend.vllm_budget(7.5, 10.0) == (16.0, 10.0)     # Qwen3-4B in bf16
    assert gen_backend.vllm_budget(7.5, 40.0) == (40.0, 10.0)


def test_kv_cache_uses_the_reserve():
    engine_kwargs = vllm_generate().engine_kwargs
    base = dict(model="m", max_model_len=768, enforce_eager=False, lora=None, max_lora_rank=16)
    teacher = engine_kwargs(types.SimpleNamespace(gpu_memory_gb=16.0, reserve_gb=10.0, **base), 141.0)
    assert teacher["kv_cache_memory_bytes"] == 6 * GIB
    student = engine_kwargs(types.SimpleNamespace(gpu_memory_gb=10.0, reserve_gb=4.0, **base), 141.0)
    assert student["kv_cache_memory_bytes"] == 6 * GIB
    assert student["gpu_memory_utilization"] == pytest.approx(10 / 141)


def test_small_splits_stay_on_generate():
    assert gen_backend.use_vllm("vllm", 300, 2000) is False
    assert gen_backend.use_vllm("vllm", 2000, 2000) is True
    assert gen_backend.use_vllm("vllm", 5, 0) is True
    assert gen_backend.use_vllm("hf", 9999, 0) is False


def patch_environment(monkeypatch, found=True, version="0.27.1", sees_gpu=True):
    def find():
        if not found:
            raise RuntimeError("no vLLM environment")
        return "/venv/main/bin/python", version
    monkeypatch.setattr(gen_backend, "find_vllm_python", find)
    monkeypatch.setattr(gen_backend, "vllm_sees_gpu", lambda python: sees_gpu)


def test_pick_backend_takes_a_working_vllm(monkeypatch):
    patch_environment(monkeypatch)
    backend, reason = gen_backend.pick_backend(1)
    assert backend == "vllm"
    assert "0.27.1" in reason


@pytest.mark.parametrize("kwargs, world_size, word", [
    (dict(found=False), 1, "no vLLM environment"),
    (dict(version="0.30.0"), 1, "0.30.0"),
    (dict(sees_gpu=False), 1, "GPU"),
    (dict(), 2, "process"),
])
def test_pick_backend_falls_back_to_generate(monkeypatch, kwargs, world_size, word):
    patch_environment(monkeypatch, **kwargs)
    backend, reason = gen_backend.pick_backend(world_size)
    assert backend == "hf"
    assert word in reason


def test_fallback_only_in_auto():
    def broken():
        raise OSError("interpreter gone")
    seen = []
    assert gen_backend.generate_with_fallback(broken, lambda: ["hf"], True, seen.append) == ["hf"]
    assert len(seen) == 1 and isinstance(seen[0], OSError)
    with pytest.raises(OSError):
        gen_backend.generate_with_fallback(broken, lambda: ["hf"], False, seen.append)


def test_no_fallback_when_vllm_answers():
    def never():
        raise AssertionError("generate() must not run when vLLM answered")
    assert gen_backend.generate_with_fallback(lambda: ["vllm"], never, True, never) == ["vllm"]


def fake_vllm_python(tmp_path):
    """Stands in for the vLLM interpreter: records its arguments and answers every request with token 7."""
    script = tmp_path / "fake_vllm_python"
    script.write_text(f"""#!{sys.executable}
import json, sys
args = sys.argv[2:]
value = lambda flag: args[args.index(flag) + 1]
json.dump(args, open({str(tmp_path / 'argv.json')!r}, "w"))
with open(value("--out"), "w") as out:
    for _ in open(value("--requests")):
        out.write(json.dumps({{"token_ids": [7]}}) + "\\n")
""")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


def run_and_read_args(tmp_path, monkeypatch, **kwargs):
    monkeypatch.delenv("VLLM_GPU_GB", raising=False)
    requests = [{"prompt_token_ids": [1, 2], "max_tokens": 4, "seed": 0}]
    outputs = gen_backend.run_vllm(str(tmp_path / "work"), "model_dir", requests, {"temperature": 0.0},
                                   vllm_py=fake_vllm_python(tmp_path), **kwargs)
    assert outputs == [{"token_ids": [7]}]
    args = json.load(open(tmp_path / "argv.json"))
    return {flag: float(args[args.index(flag) + 1]) for flag in ("--gpu-memory-gb", "--reserve-gb")}


def test_run_vllm_keeps_the_students_memory(tmp_path, monkeypatch):
    assert run_and_read_args(tmp_path, monkeypatch) == {"--gpu-memory-gb": 10.0, "--reserve-gb": 4.0}


def test_run_vllm_sizes_for_the_teacher(tmp_path, monkeypatch):
    sized = run_and_read_args(tmp_path, monkeypatch, weights_gb=7.5)
    assert sized == {"--gpu-memory-gb": 16.0, "--reserve-gb": 10.0}
