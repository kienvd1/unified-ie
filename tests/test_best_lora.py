"""tools/best_lora.py: which LoRA folder of a teacher run it prints, and when it calls a run finished."""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(REPO, "tools", "best_lora.py")


def make_run(run, settings, epochs_done, best, append=False):
    """One training run in <run>/<settings>, as finetune.py leaves it: a log with a header, a dev line per
    finished epoch and the BEST line at epoch best[0], and a LoRA folder per finished epoch (100, 200, ...)."""
    folder = os.path.join(run, settings)
    os.makedirs(folder, exist_ok=True)
    lines = ["", "", "=" * 30 + " EXP at 2026-12-03 10:00:00 " + "=" * 30]
    for epoch in range(epochs_done):
        lines.append("dev | avg_loss: 0.1 | {}")
        if epoch == best[0]:
            lines.append(f"BEST dev epoch {epoch} | score {best[1]:.2f}")
        lines.append("test | avg_loss: 0.2 | {}")
        step = os.path.join(folder, str(100 * (epoch + 1)))
        os.makedirs(step, exist_ok=True)
        open(os.path.join(step, "adapter_config.json"), "w").close()
    with open(os.path.join(folder, "log.txt"), "a" if append else "w") as f:
        f.write("\n".join(lines) + "\n")
    return folder


def best_lora(run, *flags):
    return subprocess.run([sys.executable, TOOL, *flags, str(run)], capture_output=True, text=True)


def test_finished_run_is_picked(tmp_path):
    folder = make_run(tmp_path, "e5-bs8-lr0.0001-G4-N1-NN1-lora-32-64-0.1", 5, best=(3, 75.45))
    for flags in ((), ("--require-complete",)):
        out = best_lora(tmp_path, *flags)
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == os.path.join(folder, "400")
        assert "WARNING" not in out.stderr


def test_half_trained_run_is_refused(tmp_path):
    folder = make_run(tmp_path, "e5-bs8-lr0.0001-G4-N1-NN1-lora-32-64-0.1", 2, best=(1, 60.0))
    strict = best_lora(tmp_path, "--require-complete")
    assert strict.returncode == 1
    assert strict.stdout.strip() == ""
    assert "no finished run" in strict.stderr
    loose = best_lora(tmp_path)
    assert loose.returncode == 0
    assert loose.stdout.strip() == os.path.join(folder, "200")
    assert "stopped after 2 of 5 epochs" in loose.stderr


def test_flag_prefers_the_finished_run(tmp_path):
    unfinished = make_run(tmp_path, "e5-bs16-lr0.0001-G2-N1-NN1-lora-32-64-0.1", 2, best=(1, 90.0))
    finished = make_run(tmp_path, "e5-bs8-lr0.0001-G4-N1-NN1-lora-32-64-0.1", 5, best=(2, 80.0))
    assert best_lora(tmp_path, "--require-complete").stdout.strip() == os.path.join(finished, "300")
    assert best_lora(tmp_path).stdout.strip() == os.path.join(unfinished, "200")


def test_only_the_last_run_in_the_log_counts(tmp_path):
    settings = "e5-bs8-lr0.0001-G4-N1-NN1-lora-32-64-0.1"
    make_run(tmp_path, settings, 5, best=(3, 75.45))
    make_run(tmp_path, settings, 1, best=(0, 50.0), append=True)
    out = best_lora(tmp_path, "--require-complete")
    assert out.returncode == 1
    assert "no finished run" in out.stderr


def test_other_settings_names_keep_todays_rule(tmp_path):
    folder = make_run(tmp_path, "custom", 1, best=(0, 55.0))
    out = best_lora(tmp_path, "--require-complete")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == os.path.join(folder, "100")
