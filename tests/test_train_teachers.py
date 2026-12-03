"""train_teachers.sh end to end, on a copy of the launcher and its scripts with a stand-in torchrun
(tests/fake_torchrun.py), python and nvidia-smi: which teacher goes to which GPU, what is skipped, what a
failed or half-trained teacher leads to. Runs with /bin/bash (3.2 on macOS) when there is one."""
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = "ontonotes fewrel maven conll03 bkee rams ddi vlsp2021 tacred ace geneva phee bc5cdr vlsp2020".split()
BASH = "/bin/bash" if os.path.exists("/bin/bash") else "bash"
SYSTEM_PATH = "/bin:/usr/bin:/usr/sbin:/sbin"
# on a GPU server the real nvidia-smi is on that path: the stand-in in the venv still comes first
REAL_NVIDIA_SMI = shutil.which("nvidia-smi", path=SYSTEM_PATH)
# what a shell that runs the tests may already have set
CONTROL = ("VENV", "GPUS", "H200", "SMOKE", "FORCE", "PLAN", "STATUS", "BUSY_OK", "POLL_S", "BATCH_SIZE", "GRAD_ACC",
           "EVAL_BATCH_SIZE", "GEN_BACKEND", "VLLM_MIN_ROWS", "VLLM_PY", "EPOCHS", "EVAL_MODE", "PEFT_PATH", "GPU",
           "PORT", "PYTHONPATH", "VIRTUAL_ENV")
DATA_FILES = (["data/general_domain/ner_label_map.tsv", "data/general_domain/ee_label_map.tsv"]
              + [f"processed_data/general_domain/{d}/qwen/train_0.bin" for d in ("ner_v2", "mt_v2", "ee_v2", "re_tacred", "re_fewrel")]
              + [f"data/{d}/label_map.tsv" for d in ("specific_domain", "vietnamese")]
              + [f"processed_data/{d}/{t}/qwen/train_0.bin" for d in ("specific_domain", "vietnamese") for t in ("all", "ner", "re", "ee")])


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def repo(tmp_path):
    """The launcher, its scripts and tools, the (empty) data files it checks, and a venv whose activate puts
    the stand-ins first on PATH."""
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copy(os.path.join(REPO, "train_teachers.sh"), root)
    shutil.copy(os.path.join(REPO, "gen_backend.py"), root)
    for folder in ("tools", "scripts"):
        shutil.copytree(os.path.join(REPO, folder), root / folder)
    for name in DATA_FILES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()
    bin_dir = root / ".venv" / "bin"
    executable(bin_dir / "python", f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    executable(bin_dir / "torchrun", f'#!/bin/bash\nexec {sys.executable} {REPO}/tests/fake_torchrun.py "$@"\n')
    # one "index, MiB in use" line per GPU, as nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits
    executable(bin_dir / "nvidia-smi", '#!/bin/bash\n[ -n "${FAKE_SMI_SAYS:-}" ] && { echo "${FAKE_SMI_SAYS}"; exit 9; }\n'
                                       'for g in ${FAKE_GPUS}; do echo "${g}, ${FAKE_GPU_USED:-3}"; done\n')
    (bin_dir / "activate").write_text(f'export PATH="{bin_dir}:$PATH"\n')
    return root


def launch(root, **env):
    clean = {k: v for k, v in os.environ.items() if k not in CONTROL}
    # VLLM_PY: no vLLM environment, also on a server that has one at the places gen_backend.py looks
    clean.update(PATH=SYSTEM_PATH, POLL_S="1", FAKE_GPUS="0 1 2 3", VLLM_PY="/nonexistent/vllm/python")
    clean.update(env)
    out = subprocess.run([BASH, str(root / "train_teachers.sh")], env=clean, capture_output=True, text=True, timeout=180)
    out.text = out.stdout + out.stderr
    return out


def calls(root):
    path = root / "fake_torchrun_calls.jsonl"
    return [json.loads(line) for line in open(path)] if path.exists() else []


def value(call, flag):
    """the last value of a flag in a recorded torchrun command"""
    return [call["args"][i + 1] for i, a in enumerate(call["args"][:-1]) if a == flag][-1]


def queue_lines(out):
    return [line for line in out.stdout.splitlines() if re.match(r"gpu\d+ \(", line)]


def planned(lines):
    return sorted(name for line in lines for name in line.split(":")[1].split())


def rows(out, word):
    """the summary lines that start with `word`: {teacher: rest of the line}"""
    found = {}
    for line in out.stdout.splitlines():
        if line.startswith(word + " "):
            name, _, rest = line[len(word):].strip().partition(" ")
            found[name] = rest.strip()
    return found


# ---- the plan ----

def test_plan_for_four_gpus(repo):
    out = launch(repo, PLAN="1", GPUS="0 1 2 3")
    assert out.returncode == 0, out.text
    lines = queue_lines(out)
    assert lines[0] == "gpu0 (3.1 h): ontonotes"
    assert [line.split(":")[0] for line in lines[1:]] == ["gpu1 (2.2 h)", "gpu2 (2.2 h)", "gpu3 (2.2 h)"]
    assert planned(lines) == sorted(NAMES)
    assert not (repo / "logs").exists() and not (repo / "results").exists() and calls(repo) == []


def test_plan_reads_nvidia_smi(repo):
    out = launch(repo, PLAN="1", FAKE_GPUS="0 1 2 3 4 5 6 7")
    lines = queue_lines(out)
    assert [line.split(" ")[0] for line in lines] == [f"gpu{g}" for g in range(8)]
    assert planned(lines) == sorted(NAMES)


@pytest.mark.skipif(REAL_NVIDIA_SMI is not None, reason="this machine has an nvidia-smi")
def test_without_nvidia_smi_the_eight_gpus_of_the_authors(repo):
    (repo / ".venv" / "bin" / "nvidia-smi").unlink()
    out = launch(repo, PLAN="1")
    assert [line.split(" ")[0] for line in queue_lines(out)] == [f"gpu{g}" for g in range(8)]


def test_gpus_with_commas_and_repeats(repo):
    lines = queue_lines(launch(repo, PLAN="1", GPUS="0,1,1,2,3"))
    assert len(lines) == 4
    assert lines == queue_lines(launch(repo, PLAN="1", GPUS="0 1 2 3"))


def test_gpus_keep_their_own_indices(repo):
    lines = queue_lines(launch(repo, PLAN="1", GPUS="2 5"))
    assert [line.split(" ")[0] for line in lines] == ["gpu2", "gpu5"]
    assert planned(lines) == sorted(NAMES)


@pytest.mark.parametrize("env", [dict(FAKE_GPUS=""), dict(GPUS="a b"), dict(GPUS=",")])
def test_no_usable_gpu_list_is_an_error(repo, env):
    out = launch(repo, PLAN="1", **env)
    assert out.returncode == 1
    assert "GPUS=" in out.text
    assert queue_lines(out) == []


def test_a_broken_driver_is_not_blamed_on_the_gpus_variable(repo):
    out = launch(repo, PLAN="1", FAKE_SMI_SAYS="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.")
    assert out.returncode == 1
    assert "nvidia-smi lists none" in out.text and "GPUS=" in out.text    # what happened, and the way around it
    assert "takes GPU indices" not in out.text                             # nobody set GPUS


# ---- training ----

def test_full_run_then_rerun(repo):
    out = launch(repo, GPUS="0 1")
    assert out.returncode == 0, out.text
    done = rows(out, "done")
    assert sorted(done) == sorted(NAMES)
    for name, rest in done.items():
        score, lora = re.fullmatch(r"dev (\S+)\s+(\S+)", rest).groups()
        assert score == "54.00"                       # the fake's best epoch is its last
        assert (repo / lora / "adapter_config.json").exists(), name
    started = calls(repo)
    assert len(started) == 14
    for call in started:                              # each job on its queue's GPU and port, with the scripts' own sizes
        assert call["gpu"] in ("0", "1")
        assert value(call, "--master_port") == str(29600 + 10 * int(call["gpu"]))
        assert value(call, "--batch-size") == "8" and value(call, "--gradient-accumulation-steps") == "4"
        assert "--gen-backend" not in call["args"] and call["vllm_timeout"] is None
    assert {call["gpu"] for call in started} == {"0", "1"}

    status = launch(repo, STATUS="1")
    assert status.returncode == 0 and sorted(rows(status, "done")) == sorted(NAMES)

    again = launch(repo, GPUS="0 1")
    assert again.returncode == 0
    assert "every teacher is already trained" in again.text
    assert len(calls(repo)) == 14

    forced = launch(repo, GPUS="0 1", FORCE="1")
    assert forced.returncode == 0 and len(calls(repo)) == 28


def test_fewer_teachers_than_gpus(repo):
    assert launch(repo, GPUS="0 1").returncode == 0
    shutil.rmtree(repo / "results/qwen3/general_domain/sft_4B_ee_v2_ace")
    shutil.rmtree(repo / "results/qwen3/vietnamese/sft_4B_re_vlsp2020")
    out = launch(repo, GPUS="0 1 2 3")
    assert out.returncode == 0, out.text
    assert len([line for line in out.stdout.splitlines() if line.startswith("started gpu")]) == 2
    assert sorted(rows(out, "done")) == ["ace", "vlsp2020"]
    assert sorted(call["name"] for call in calls(repo)[14:]) == ["sft_4B_ee_v2_ace", "sft_4B_re_vlsp2020"]


def test_out_of_memory_falls_back(repo):
    out = launch(repo, GPUS="0 1", H200="1", BATCH_SIZE="16", GRAD_ACC="2", EVAL_BATCH_SIZE="128", FAKE_OOM_ABOVE="8")
    assert out.returncode == 0, out.text
    done = rows(out, "done")
    assert sorted(done) == sorted(NAMES)
    assert "sft_4B_ee_v2_ace/e5-bs8-lr0.0001-G4-" in done["ace"]
    assert "logs/sft_teacher_4B_ee_v2_ace.oom.log" in done["ace"]         # the summary says which teachers fell back
    assert "out of memory" in (repo / "logs/sft_teacher_4B_ee_v2_ace.oom.log").read_text()
    first, second = [call for call in calls(repo) if call["name"] == "sft_4B_ee_v2_ace"]
    assert (value(first, "--batch-size"), value(first, "--eval-batch-size")) == ("16", "128")
    assert [value(second, f) for f in ("--batch-size", "--gradient-accumulation-steps", "--eval-batch-size")] == ["8", "4", "64"]
    assert len(calls(repo)) == 28


def test_another_error_is_not_retried(repo):
    out = launch(repo, GPUS="0 1", H200="1", FAKE_FAIL="tacred")
    assert out.returncode == 1
    assert len([call for call in calls(repo) if call["name"] == "sft_4B_re_tacred"]) == 1
    assert not (repo / "logs/sft_teacher_4B_re_tacred.oom.log").exists()


def test_failure_is_reported(repo):
    out = launch(repo, GPUS="0 1", FAKE_FAIL="tacred")
    assert out.returncode == 1
    assert "FAILED   tacred" in out.stdout
    assert rows(out, "FAILED") == {"tacred": "logs/sft_teacher_4B_re_tacred.log"}
    assert "boom" in (repo / "logs/sft_teacher_4B_re_tacred.log").read_text()
    assert sorted(rows(out, "done")) == sorted(set(NAMES) - {"tacred"})   # the queue went on after the failure


def test_half_trained_teacher_is_retrained(repo):
    first = launch(repo, GPUS="0 1", FAKE_EPOCHS_DONE="2")
    assert first.returncode == 1
    assert sorted(rows(first, "FAILED")) == sorted(NAMES)
    status = launch(repo, STATUS="1")
    assert status.returncode == 1 and "2 of 5 epochs" in rows(status, "not done")["ontonotes"]

    second = launch(repo, GPUS="0 1")
    assert second.returncode == 0, second.text
    assert "stopped after 2 of 5 epochs" in second.stdout                 # says why a teacher with results is trained again
    assert sorted(rows(second, "done")) == sorted(NAMES)
    assert len(calls(repo)) == 28


# ---- the switches for a larger card ----

def test_h200_sets_the_defaults(repo):
    out = launch(repo, GPUS="0 1", H200="1")
    assert out.returncode == 0, out.text
    assert len(calls(repo)) == 14
    for call in calls(repo):
        # micro-batch and evaluation batch stay the scripts' own: measured on an H200, a larger one of either
        # takes the same time per step (16 x 2, 32 x 1) or per row (128, 256) and only more memory
        assert [value(call, f) for f in ("--batch-size", "--gradient-accumulation-steps", "--eval-batch-size", "--gen-backend",
                                         "--vllm-min-rows", "--pad-multiple")] == ["8", "4", "64", "auto", "2000", "8"]
        assert call["vllm_timeout"] == "1500"         # a vLLM that hangs costs minutes, not hours, before generate() takes over
    assert "sft_4B_ner_v2_ontonotes/e5-bs8-lr0.0001-G4-" in rows(out, "done")["ontonotes"]
    assert "micro-batch 8 x 4, batches padded to a multiple of 8, evaluation batch 64" in out.stdout
    assert "no vLLM environment" in out.stdout        # this machine has none: the launcher says so before it starts


def test_h200_values_can_be_set_by_hand(repo):
    out = launch(repo, PLAN="1", H200="1", BATCH_SIZE="16", GRAD_ACC="2", EVAL_BATCH_SIZE="128", PAD_MULTIPLE="64", GEN_BACKEND="hf")
    assert "micro-batch 16 x 2, batches padded to a multiple of 64, evaluation batch 128" in out.stdout
    assert "no vLLM environment" not in out.stdout


def test_a_plan_writes_nothing_also_when_it_looks_for_vllm(repo):
    out = launch(repo, PLAN="1", H200="1")
    assert out.returncode == 0 and "no vLLM environment" in out.stdout
    assert sorted(os.listdir(repo)) == [".venv", "data", "gen_backend.py", "processed_data", "scripts", "tools", "train_teachers.sh"]


def test_an_effective_batch_other_than_32_is_called_out(repo):
    assert "WARNING" in launch(repo, PLAN="1", BATCH_SIZE="16").text      # 16 x 4
    assert "WARNING" not in launch(repo, PLAN="1", H200="1").text


def test_strict_vllm_without_an_environment_does_not_start(repo):
    out = launch(repo, GPUS="0 1", GEN_BACKEND="vllm")
    assert out.returncode == 1
    assert "GEN_BACKEND=auto" in out.text and calls(repo) == []


def test_smoke_with_h200(repo):
    out = launch(repo, GPUS="0 1", H200="1", SMOKE="1")
    assert out.returncode == 0, out.text
    assert sorted(rows(out, "done")) == sorted(NAMES)
    assert len(calls(repo)) == 14
    for call in calls(repo):
        assert value(call, "--vllm-min-rows") == "0"   # 16 rows per split: without this the smoke run would never start vLLM
        assert value(call, "--epochs") == "1" and value(call, "--train-num") == "64"
        assert value(call, "--save").startswith("./results_smoke/qwen3/")
        assert value(call, "--master_port") == str(29601 + 10 * int(call["gpu"]))
    assert not list((repo / "results").rglob("log.txt"))                  # the scripts make their results dir, nothing is in it
    assert launch(repo, GPUS="0 1").stdout.count("started gpu") == 2      # a smoke run does not count as trained


# ---- what stops a launch before it starts ----

def test_missing_venv_explains(repo, tmp_path):
    shutil.rmtree(repo / ".venv")
    executable(tmp_path / "bin" / "python", f'#!/bin/bash\nexec {sys.executable} "$@"\n')    # has no peft
    out = launch(repo, GPUS="0 1", PATH=f"{tmp_path / 'bin'}:/bin:/usr/bin:/usr/sbin:/sbin")
    assert out.returncode == 1
    assert "uv venv" in out.text
    assert calls(repo) == [] and not (repo / "logs").exists()


def test_plan_and_status_need_no_venv(repo, tmp_path):
    shutil.rmtree(repo / ".venv")
    executable(tmp_path / "bin" / "python3", f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    path = f"{tmp_path / 'bin'}:/bin:/usr/bin:/usr/sbin:/sbin"
    plan = launch(repo, PLAN="1", GPUS="0 1 2 3", PATH=path)
    assert plan.returncode == 0 and planned(queue_lines(plan)) == sorted(NAMES)
    status = launch(repo, STATUS="1", PATH=path)
    assert status.returncode == 1 and sorted(rows(status, "not done")) == sorted(NAMES)


def test_venv_variable_wins(repo, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    shutil.move(repo / ".venv", elsewhere)
    (elsewhere / "bin" / "activate").write_text(f'export PATH="{elsewhere}/bin:$PATH"\n')
    assert launch(repo, GPUS="0 1").returncode == 1                       # nothing at the default places
    out = launch(repo, GPUS="0 1", VENV=str(elsewhere))
    assert out.returncode == 0, out.text
    assert sorted(rows(out, "done")) == sorted(NAMES)
    wrong = launch(repo, PLAN="1", GPUS="0 1", VENV=str(tmp_path / "nowhere"))
    assert wrong.returncode == 1 and "nowhere" in wrong.text


def test_the_current_python_is_used_when_it_has_the_packages(repo, tmp_path):
    shutil.move(repo / ".venv" / "bin", tmp_path / "bin")
    shutil.rmtree(repo / ".venv")
    for module in ("peft", "deepspeed"):
        (tmp_path / "site" / module).mkdir(parents=True)
        (tmp_path / "site" / module / "__init__.py").touch()
    out = launch(repo, GPUS="0 1", PATH=f"{tmp_path / 'bin'}:/bin:/usr/bin:/usr/sbin:/sbin", PYTHONPATH=str(tmp_path / "site"))
    assert out.returncode == 0, out.text
    assert sorted(rows(out, "done")) == sorted(NAMES)


def test_status_lists_teachers(repo):
    out = launch(repo, STATUS="1")
    assert out.returncode == 1
    assert sorted(rows(out, "not done")) == sorted(NAMES)
    assert calls(repo) == [] and not (repo / "logs").exists()


def test_busy_gpu_is_refused(repo):
    out = launch(repo, GPUS="0 1", FAKE_GPU_USED="130000")
    assert out.returncode == 1
    assert "gpu0" in out.text and "BUSY_OK=1" in out.text
    assert calls(repo) == []
    assert launch(repo, GPUS="0 1", FAKE_GPU_USED="130000", BUSY_OK="1").returncode == 0
    assert len(calls(repo)) == 14


def test_second_launch_while_the_first_runs_is_refused(repo):
    assert launch(repo, GPUS="0 1").returncode == 0
    shutil.rmtree(repo / "results/qwen3/general_domain/sft_4B_ee_v2_ace")
    env = {k: v for k, v in os.environ.items() if k not in CONTROL}
    env.update(PATH="/bin:/usr/bin:/usr/sbin:/sbin", POLL_S="1", GPUS="0", FAKE_SLEEP="5")
    first = subprocess.Popen([BASH, str(repo / "train_teachers.sh")], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 20
        while len(calls(repo)) < 15 and time.time() < deadline:
            time.sleep(0.1)
        assert len(calls(repo)) == 15                 # ACE is training
        second = launch(repo, GPUS="1", FAKE_GPU_USED="130000")     # the first launch's own job fills the card
        assert second.returncode == 1
        assert "still running" in second.text
        assert "BUSY_OK" not in second.text and "free these GPUs" not in second.text
        status = launch(repo, STATUS="1")
        assert "still running" in status.text
        assert len(calls(repo)) == 15
    finally:
        output, _ = first.communicate(timeout=60)
    assert first.returncode == 0, output
    assert launch(repo, STATUS="1").returncode == 0


# ---- what the summary says about this launch ----

def test_a_job_that_failed_now_is_not_hidden_by_an_earlier_run(repo):
    assert launch(repo, GPUS="0 1").returncode == 0
    forced = launch(repo, GPUS="0 1", FORCE="1", FAKE_FAIL="tacred")
    assert forced.returncode == 1
    assert rows(forced, "FAILED") == {"tacred": "logs/sft_teacher_4B_re_tacred.log"}
    assert launch(repo, STATUS="1").returncode == 0                       # on disk the earlier teacher is still there

    assert launch(repo, GPUS="0 1", SMOKE="1").returncode == 0
    smoke = launch(repo, GPUS="0 1", SMOKE="1", FAKE_FAIL="tacred")       # smoke is never skipped: the same dirs again
    assert smoke.returncode == 1
    assert rows(smoke, "FAILED") == {"tacred": "logs/smoke_sft_teacher_4B_re_tacred.log"}


def test_summary_names_the_lora_the_students_take(repo):
    early = launch(repo, GPUS="0 1", BATCH_SIZE="16", GRAD_ACC="2", FAKE_EPOCHS_DONE="2", FAKE_SCORE_BASE="90")
    assert early.returncode == 1
    out = launch(repo, GPUS="0 1")                    # 8 x 4 in its own <settings> dir, finished, best dev 54
    assert out.returncode == 0, out.text
    ace = rows(out, "done")["ace"]
    # tools/best_lora.py without the flag, as the KD scripts call it: the best dev score of every run
    assert ace.startswith("dev 91.00  results/qwen3/general_domain/sft_4B_ee_v2_ace/e5-bs16-lr0.0001-G2-N1-NN1-lora-32-64-0.1/200")
    assert "stopped early" in ace
    assert "sft_4B_ee_v2_ace/e5-bs8-lr0.0001-G4-N1-NN1-lora-32-64-0.1/500" in ace and "54.00" in ace


def test_summary_says_what_vllm_did(repo):
    failed = launch(repo, GPUS="0 1", H200="1", FAKE_VLLM="failed")
    assert failed.returncode == 0, failed.text        # the teacher is trained: generate() answered
    assert all("vLLM failed" in rest for rest in rows(failed, "done").values())
    answered = launch(repo, GPUS="0 1", H200="1", FORCE="1", FAKE_VLLM="answered")
    assert all("(vLLM answered 1 evaluation)" in rest and "vLLM failed" not in rest for rest in rows(answered, "done").values())
    plain = launch(repo, GPUS="0 1", FORCE="1")
    assert all("vLLM" not in rest for rest in rows(plain, "done").values())


@pytest.mark.parametrize("sent", [signal.SIGHUP, signal.SIGINT], ids=["console closed", "ctrl-c"])
def test_training_goes_on_when_the_console_goes_away(repo, sent):
    assert launch(repo, GPUS="0 1").returncode == 0
    shutil.rmtree(repo / "results/qwen3/general_domain/sft_4B_ee_v2_ace")
    env = {k: v for k, v in os.environ.items() if k not in CONTROL}
    env.update(PATH=SYSTEM_PATH, POLL_S="1", GPUS="0", FAKE_SLEEP="4")
    # the launcher as a terminal runs it: leader of its own process group, which gets the terminal's signals
    console = subprocess.Popen([BASH, str(repo / "train_teachers.sh")], env=env, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.time() + 20
    while len(calls(repo)) < 15 and time.time() < deadline:
        time.sleep(0.1)
    assert len(calls(repo)) == 15                     # ACE is training
    time.sleep(0.5)
    os.killpg(console.pid, sent)
    console.wait(timeout=30)
    deadline = time.time() + 30
    while launch(repo, STATUS="1").returncode != 0 and time.time() < deadline:
        time.sleep(0.5)
    log = (repo / "logs/sft_teacher_4B_ee_v2_ace.log").read_text()
    assert "got signal" not in log
    assert launch(repo, STATUS="1").returncode == 0   # ACE finished although its console is gone
