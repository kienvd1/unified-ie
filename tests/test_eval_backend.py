"""eval_loop.py with a real torch and a stub model and dataset: what --gen-backend auto does when vLLM fails at
start-up or in an evaluation, which splits go to vLLM, and what the log says about it (train_teachers.sh reads
those lines for its summary). Needs torch and transformers, skipped without them; the rest of the training
stack is replaced where it is not installed."""
import importlib
import os
import re
import subprocess
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
import torch.distributed as dist  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# what utils.py and rouge_metric.py import at the top; nothing here calls into them
STAND_INS = {
    "deepspeed": {},
    "accelerate": {"load_checkpoint_and_dispatch": None, "init_empty_weights": None},
    "peft": {"get_peft_model": None, "LoraConfig": None, "TaskType": None, "PeftModel": None},
    "rouge_score": {"rouge_scorer": types.SimpleNamespace(RougeScorer=lambda *a, **k: None)},   # built at import
}
TOKENIZER = types.SimpleNamespace(eos_token_id=2, pad_token_id=2)
VOCABULARY = 11


class Rows(torch.utils.data.Dataset):
    """n rows, as far as evaluate() looks at an LMTrainDataset"""

    def __init__(self, n):
        self.n, self.answers, self.raw = n, [["a"]] * n, [{"task": "re", "dataset": "d"}] * n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i

    def collate(self, samples):
        rows = len(samples)
        label = torch.full((rows, 6), -100)
        label[:, 3:] = 1
        prompt = torch.ones(rows, 3, dtype=torch.long)
        return {"input_ids": torch.ones(rows, 6, dtype=torch.long)}, {"label": label}, \
               {"input_ids": prompt, "attention_mask": prompt.clone()}, None, None

    def move_to_device(self, *batches):
        pass


class Model(torch.nn.Module):
    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        return types.SimpleNamespace(logits=torch.zeros(input_ids.shape[0], len(logits_to_keep), VOCABULARY))


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    for name, attributes in STAND_INS.items():
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__dict__.update(attributes)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    started_here = not dist.is_initialized()
    if started_here:                                  # evaluate() reduces its loss over the (one) process
        dist.init_process_group("gloo", init_method=f"file://{tmp_path_factory.mktemp('rendezvous')}/file", rank=0, world_size=1)
    yield importlib.import_module("eval_loop")
    if started_here:
        dist.destroy_process_group()


@pytest.fixture
def eval_loop(loaded, monkeypatch):
    """eval_loop on a machine where a vLLM 0.27 is found; scoring and generate() replaced"""
    monkeypatch.setattr(loaded, "pick_backend", lambda world_size: ("vllm", "vLLM 0.27.1 at /x/python"))
    monkeypatch.setattr(loaded, "find_vllm_python", lambda: ("/x/python", "0.27.1"))
    monkeypatch.setattr(loaded, "resolve_generation_config", lambda *a, **k: None)
    monkeypatch.setattr(loaded, "vllm_params", lambda *a, **k: {})
    monkeypatch.setattr(loaded, "score_responses", lambda *a, **k: ({}, 0.5))
    monkeypatch.setattr(loaded, "_hf_responses", lambda args, tokenizer, model, loader, config, device: ["hf"] * len(loader.dataset))
    return loaded


def new_args(tmp_path, backend, vllm_min_rows=0):
    return types.SimpleNamespace(gen_backend=backend, vllm_min_rows=vllm_min_rows, save=str(tmp_path), eval_gen=True,
                                 eval_batch_size=4, num_workers=0, do_sample=False, top_p=1.0, top_k=0, temperature=1.0,
                                 repetition_penalty=1.0, max_length=16, type="lm", label_map=None, seed=1,
                                 eval_gen_mode="every", model_path="m")


def two_epochs(eval_loop, args):
    best = float("-inf")
    for epoch in range(2):
        _, best = eval_loop.evaluate_dev_and_test(args, TOKENIZER, Model(), {"dev": Rows(5), "test": Rows(9)}, epoch, "cpu", best)
    return open(os.path.join(args.save, "log.txt")).read()


FAILURES = [RuntimeError("vLLM generation failed twice"), OSError("interpreter gone"),
            subprocess.TimeoutExpired("vllm", 5), KeyError("token_ids")]


@pytest.mark.parametrize("error", FAILURES, ids=lambda error: type(error).__name__)
def test_auto_goes_on_with_generate_when_vllm_fails(eval_loop, monkeypatch, tmp_path, error):
    args = new_args(tmp_path, "auto")
    eval_loop.check_gen_backend(args, Model(), TOKENIZER)
    assert args.gen_backend == "vllm"
    tried = []

    def broken(*a, **k):
        tried.append(1)
        raise error
    monkeypatch.setattr(eval_loop, "_vllm_responses", broken)
    log = two_epochs(eval_loop, args)
    assert len(tried) == 1 and args.gen_backend == "hf"       # one failure, then no evaluation waits for vLLM again
    assert len(re.findall(r"^dev \| avg_loss", log, re.M)) == 2 and len(re.findall(r"^test \| avg_loss", log, re.M)) == 2
    assert len(re.findall(r"^vLLM generation failed at dev epoch 0", log, re.M)) == 1


def test_strict_vllm_ends_the_run(eval_loop, monkeypatch, tmp_path):
    args = new_args(tmp_path, "vllm")
    eval_loop.check_gen_backend(args, Model(), TOKENIZER)

    def broken(*a, **k):
        raise OSError("interpreter gone")
    monkeypatch.setattr(eval_loop, "_vllm_responses", broken)
    with pytest.raises(OSError):
        eval_loop.evaluate(args, TOKENIZER, Model(), Rows(5), "dev", 0, "cpu")


STARTUP = [RuntimeError("no vLLM environment"), ValueError("top_k"), PermissionError("vllm python"),
           subprocess.TimeoutExpired("vllm", 600)]


@pytest.mark.parametrize("error", STARTUP, ids=lambda error: type(error).__name__)
def test_auto_starts_whatever_the_look_at_vllm_raises(eval_loop, monkeypatch, tmp_path, error):
    def gone():
        raise error
    monkeypatch.setattr(eval_loop, "find_vllm_python", gone)
    args = new_args(tmp_path, "auto")
    eval_loop.check_gen_backend(args, Model(), TOKENIZER)
    assert args.gen_backend == "hf"
    assert "generation backend (auto): hf" in open(tmp_path / "log.txt").read()


def test_strict_vllm_does_not_start_without_an_environment(eval_loop, monkeypatch, tmp_path):
    def gone():
        raise RuntimeError("no vLLM environment")
    monkeypatch.setattr(eval_loop, "find_vllm_python", gone)
    with pytest.raises(RuntimeError):
        eval_loop.check_gen_backend(new_args(tmp_path, "vllm"), Model(), TOKENIZER)


def test_only_large_splits_go_to_vllm_and_say_so(eval_loop, monkeypatch, tmp_path):
    args = new_args(tmp_path, "auto", vllm_min_rows=6)
    eval_loop.check_gen_backend(args, Model(), TOKENIZER)
    asked = []

    def answers(args, tokenizer, model, loader, config, split, epoch):
        asked.append((split, epoch))
        return ["vllm"] * len(loader.dataset)
    monkeypatch.setattr(eval_loop, "_vllm_responses", answers)
    log = two_epochs(eval_loop, args)
    assert asked == [("test", 0), ("test", 1)]                # dev has 5 rows
    assert re.findall(r"^vLLM answered (\w+) epoch (\d): (\d+) rows in \d+ s$", log, re.M) == [("test", "0", "9"), ("test", "1", "9")]
    assert [json_line for json_line in open(tmp_path / "eval" / "1" / "test_answers.jsonl")] == ['{"text": "vllm"}\n'] * 9
    assert [json_line for json_line in open(tmp_path / "eval" / "1" / "dev_answers.jsonl")] == ['{"text": "hf"}\n'] * 5


def test_the_failure_line_ends_with_the_reason_and_names_the_logs(eval_loop, monkeypatch, tmp_path):
    args = new_args(tmp_path, "auto")
    eval_loop.check_gen_backend(args, Model(), TOKENIZER)

    def broken(*a, **k):
        raise RuntimeError("vLLM generation failed twice:\n" + "INFO loading\n" * 2000 + "ValueError: the real reason")
    monkeypatch.setattr(eval_loop, "_vllm_responses", broken)
    eval_loop.evaluate(args, TOKENIZER, Model(), Rows(5), "dev", 0, "cpu")
    log = open(tmp_path / "log.txt").read()
    assert "ValueError: the real reason" in log               # the end of a long vLLM log, where the exception is
    assert os.path.join(str(tmp_path), "vllm_tmp") in log     # run_vllm keeps its files there after a failure
    assert len(log) < 4000
