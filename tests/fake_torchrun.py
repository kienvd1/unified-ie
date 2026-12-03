"""Stands in for torchrun in tests/test_train_teachers.py: no model, no GPU. It reads the arguments the
teacher script built (the last value of a repeated flag counts, as in argparse), records them in
./fake_torchrun_calls.jsonl, and leaves in --save what finetune.py leaves after training: <settings>/log.txt
with a dev line and a BEST line per epoch, and one LoRA folder per epoch.
Switches, from the environment:
  FAKE_OOM_ABOVE=<n>     dies of a CUDA out-of-memory error when the micro-batch is larger than n
  FAKE_FAIL=<dataset>    that dataset's job dies
  FAKE_EPOCHS_DONE=<k>   every job stops after k epochs
  FAKE_SLEEP=<seconds>   every job takes that long
  FAKE_SCORE_BASE=<n>    dev score of epoch e is n + e (default 50)
  FAKE_VLLM=answered|failed   prints the line eval_loop.py logs when vLLM answered a split, or gave up
Like torchrun it handles SIGINT and SIGHUP itself (torch.distributed.elastic), so being started under nohup
or in the background does not protect it from either."""
import json
import os
import signal
import sys
import time

args = sys.argv[1:]


def got_signal(number, frame):
    sys.exit(f"SignalException: Process {os.getpid()} got signal: {number}")


signal.signal(signal.SIGINT, got_signal)
signal.signal(signal.SIGHUP, got_signal)


def last(flag):
    return [args[i + 1] for i, a in enumerate(args[:-1]) if a == flag][-1]


save, epochs, batch = last("--save").rstrip("/"), int(last("--epochs")), int(last("--batch-size"))
name = os.path.basename(save)
with open("fake_torchrun_calls.jsonl", "a") as f:
    f.write(json.dumps({"name": name, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "args": args,
                        "vllm_timeout": os.environ.get("VLLM_TIMEOUT_S")}) + "\n")
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
if batch > int(os.environ.get("FAKE_OOM_ABOVE", "1000000")):
    sys.exit("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 GiB. GPU 0 has a total capacity of 139.72 GiB")
if os.environ.get("FAKE_FAIL") and name.endswith("_" + os.environ["FAKE_FAIL"]):
    sys.exit("RuntimeError: boom")

# the <settings> name of arguments.py for --type lm
settings = f"e{epochs}-bs{batch}-lr{last('--lr')}-G{last('--gradient-accumulation-steps')}-N1-NN1-lora-32-64-0.1"
folder = os.path.join(save, settings)
os.makedirs(folder, exist_ok=True)
done = min(epochs, int(os.environ.get("FAKE_EPOCHS_DONE", epochs)))
with open(os.path.join(folder, "log.txt"), "a") as log:
    log.write("\n\n" + "=" * 30 + " EXP at 2026-12-03 10:00:00 " + "=" * 30 + "\n")
    for epoch in range(done):
        step = os.path.join(folder, str(100 * (epoch + 1)))
        os.makedirs(step, exist_ok=True)
        open(os.path.join(step, "adapter_config.json"), "w").close()
        log.write("dev | avg_loss: 0.1 | {}\n")
        log.write(f"BEST dev epoch {epoch} | score {float(os.environ.get('FAKE_SCORE_BASE', 50)) + epoch:.2f}\n")
        log.write("test | avg_loss: 0.2 | {}\n")
if os.environ.get("FAKE_VLLM") == "answered":
    print("vLLM answered test epoch 0: 8262 rows in 95 s")
if os.environ.get("FAKE_VLLM") == "failed":
    print("vLLM generation failed at test epoch 0, model.generate() answers from here on | RuntimeError: boom")
sys.exit(0 if done == epochs else "killed after epoch %d" % done)
