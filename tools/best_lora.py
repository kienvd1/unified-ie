"""Prints the LoRA dir with the best dev score of an SFT run, e.g.
    python tools/best_lora.py results/qwen3/general_domain/sft_4B_ee_v1_maven
-> results/qwen3/general_domain/sft_4B_ee_v1_maven/<settings>/<step>

finetune.py saves the LoRA at the end of every epoch into <settings>/<global step> and writes a
"BEST dev epoch <e> | score <s>" line to <settings>/log.txt whenever the dev score improves. Save and
evaluation run at the same step, so epoch e is the (e+1)-th step dir. log.txt is appended by every rerun:
only the lines after the last "EXP at" header count. A run continued with PEFT_PATH has its own
<settings>-from<step> dir (same dev set), so every <settings> dir competes on its best score.

A run that stopped early (crash, server reset) still has a BEST line for the epochs it did finish, so its
LoRA is printed like any other, with a warning on stderr. With --require-complete only finished runs compete
and the exit code is 1 when there is none: train_teachers.sh uses that to train such a teacher again instead
of handing a one-epoch teacher to the students. A run is finished when its last "EXP at" section scores dev
for every epoch and every epoch's LoRA dir is there; the epochs come from the <settings> name (e5-bs8-...).
A <settings> dir not named that way is finished as soon as it has a BEST line, as before."""
import glob
import os
import re
import sys


def finished(settings, text):
    """(finished?, epochs with a dev score, epochs planned or None) of the last run logged in <settings>;
    text is its log.txt from the last "EXP at" header on"""
    scored = len(re.findall(r"^dev \| avg_loss", text, re.M))
    name = re.match(r"e(\d+)-", os.path.basename(settings))
    if name is None:
        return True, scored, None
    planned = int(name.group(1))
    saved = len([d for d in os.listdir(settings) if d.isdigit()])
    return scored >= planned and saved >= planned, scored, planned


args = sys.argv[1:]
require_complete = "--require-complete" in args
run = [a for a in args if a != "--require-complete"][0].rstrip("/")
logs = sorted(glob.glob(os.path.join(run, "*", "log.txt")))
assert logs, f"{run}: no <settings>/log.txt"

best = None
for log in logs:
    text = open(log, encoding="utf-8").read()
    text = text[text.rfind(" EXP at "):]
    lines = re.findall(r"^BEST dev epoch (\d+) \| score ([\d.]+)", text, re.M)
    if not lines:
        print(f"skip {log}: no BEST dev line in its last run", file=sys.stderr)
        continue
    epoch, score = int(lines[-1][0]), float(lines[-1][1])
    settings = os.path.dirname(log)
    done, scored, planned = finished(settings, text)
    if require_complete and not done:
        print(f"skip {log}: stopped after {scored} of {planned} epochs", file=sys.stderr)
        continue
    steps = sorted((d for d in os.listdir(settings) if d.isdigit()), key=int)
    assert epoch < len(steps), f"{settings}: best epoch {epoch} but only step dirs {steps}"
    if best is None or score > best[0]:
        best = (score, os.path.join(settings, steps[epoch]), None if done else (settings, scored, planned))

if best is None and require_complete:
    sys.exit(f"{run}: no finished run (dev scored for every epoch) in any <settings>/log.txt")
assert best is not None, f"{run}: no finished epoch in any <settings>/log.txt"
assert os.path.exists(os.path.join(best[1], "adapter_config.json")), f"{best[1]}: no adapter_config.json"
if best[2] is not None:
    print("WARNING: {} stopped after {} of {} epochs".format(*best[2]), file=sys.stderr)
print(best[1])
