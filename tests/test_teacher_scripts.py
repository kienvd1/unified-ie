"""The five teacher scripts train_teachers.sh calls: the torchrun command they build, with and without the
environment overrides of a larger card. torchrun is replaced by a script that records its arguments."""
import os
import stat
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = [
    ("scripts/general_domain/ee/sft_teacher_4B_ee_v2.sh", ["ace"]),
    ("scripts/general_domain/ner/sft_teacher_4B_ner.sh", ["ontonotes"]),
    ("scripts/general_domain/re/sft_teacher_4B_re_tacred.sh", []),
    ("scripts/general_domain/re/sft_teacher_4B_re_fewrel.sh", []),
    ("scripts/domains/sft_teacher_4B.sh", ["specific_domain", "ner", "bc5cdr"]),
]
OVERRIDES = ("BATCH_SIZE", "GRAD_ACC", "EVAL_BATCH_SIZE", "GEN_BACKEND", "VLLM_MIN_ROWS", "PAD_MULTIPLE", "EPOCHS",
             "EVAL_MODE", "PEFT_PATH", "GPU", "PORT")
# the last commit before the overrides existed: the scripts as their authors run them. A commit, not a branch
# name: a branch moves on to hold these scripts, and a checkout of one branch has no other.
BEFORE = "3454efb36a6ca11951f3b4c4595bdc910a19e7c5"


def torchrun_args(tmp_path, script_text, script_args, **env):
    """The arguments torchrun gets from the script, run in an empty folder that has only what it checks."""
    work = tmp_path / "work"
    (work / "bin").mkdir(parents=True, exist_ok=True)
    fake = work / "bin" / "torchrun"
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > args.txt\n')
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    data = work / "processed_data" / "specific_domain" / "ner" / "qwen"
    data.mkdir(parents=True, exist_ok=True)
    (data / "train_0.bin").touch()
    script = work / "script.sh"
    script.write_text(script_text)
    clean = {k: v for k, v in os.environ.items() if k not in OVERRIDES}
    clean["PATH"] = f"{work / 'bin'}{os.pathsep}{clean['PATH']}"
    clean.update(env)
    (work / "args.txt").unlink(missing_ok=True)
    out = subprocess.run(["bash", str(script), *script_args], cwd=work, env=clean, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    return (work / "args.txt").read_text().split("\n")[:-1]


def value(args, flag):
    return args[args.index(flag) + 1]


@pytest.mark.parametrize("script, script_args", SCRIPTS)
def test_defaults_are_the_command_from_before_the_overrides(tmp_path, script, script_args):
    earlier = subprocess.run(["git", "show", f"{BEFORE}:{script}"], cwd=REPO, capture_output=True, text=True)
    if earlier.returncode != 0:
        pytest.skip(f"commit {BEFORE[:7]} is not in this checkout (no history): no earlier command to compare with")
    before = torchrun_args(tmp_path, earlier.stdout, script_args)
    after = torchrun_args(tmp_path, open(os.path.join(REPO, script)).read(), script_args)
    assert value(before, "--batch-size") == "8"      # the recorded command is a real one, not an empty list
    assert after == before


@pytest.mark.parametrize("script, script_args", SCRIPTS)
def test_defaults_without_overrides(tmp_path, script, script_args):
    """what the comparison above pins, for a checkout without the history it needs"""
    args = torchrun_args(tmp_path, open(os.path.join(REPO, script)).read(), script_args)
    assert value(args, "--batch-size") == "8"
    assert value(args, "--gradient-accumulation-steps") == "4"
    assert value(args, "--eval-batch-size") == "64"
    assert "--gen-backend" not in args and "--vllm-min-rows" not in args and "--pad-multiple" not in args


@pytest.mark.parametrize("script, script_args", SCRIPTS)
def test_pad_multiple_reaches_torchrun(tmp_path, script, script_args):
    args = torchrun_args(tmp_path, open(os.path.join(REPO, script)).read(), script_args, PAD_MULTIPLE="8")
    assert value(args, "--pad-multiple") == "8"


@pytest.mark.parametrize("script, script_args", SCRIPTS)
def test_h200_values_reach_torchrun(tmp_path, script, script_args):
    args = torchrun_args(tmp_path, open(os.path.join(REPO, script)).read(), script_args,
                         BATCH_SIZE="16", GRAD_ACC="2", EVAL_BATCH_SIZE="128", GEN_BACKEND="auto", VLLM_MIN_ROWS="2000")
    assert value(args, "--batch-size") == "16"
    assert value(args, "--gradient-accumulation-steps") == "2"
    assert value(args, "--eval-batch-size") == "128"
    assert value(args, "--gen-backend") == "auto"
    assert value(args, "--vllm-min-rows") == "2000"


@pytest.mark.parametrize("script, script_args", SCRIPTS)
def test_backend_without_a_row_threshold(tmp_path, script, script_args):
    args = torchrun_args(tmp_path, open(os.path.join(REPO, script)).read(), script_args, GEN_BACKEND="vllm")
    assert value(args, "--gen-backend") == "vllm"
    assert value(args, "--vllm-min-rows") == "0"
