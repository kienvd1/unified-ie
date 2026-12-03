#! /bin/bash
# Trains only the Qwen3-4B LoRA teachers, one per source dataset: the 8 general_domain teachers of run7.sh and
# the 6 biomedical / Vietnamese teachers of run9.sh, same scripts and settings (5 epochs; the KD runs read the
# best dev epoch with tools/best_lora.py). Test is scored after every epoch.
# GPUs: one queue per GPU, one job at a time. GPUS="0 1 2 3" names them; default: every GPU nvidia-smi lists
# (0-7 without nvidia-smi, the server this was written on). The teachers still to train are taken longest
# first, each to the GPU with the fewest train hours so far (TEACHERS below). From 4 GPUs up OntoNotes alone
# sets the finish time: ~4.5 h with test after every epoch on the 80GB B200s of the run7.sh logs, +-30%.
# A teacher with a finished run (tools/best_lora.py --require-complete: dev scored for every epoch) is skipped,
# so the KD baselines keep the teachers they were trained with. A teacher whose last run stopped early is
# trained again: after a crash or a stopped server, run this again. FORCE=1 trains every teacher again (same
# dirs). Run it before run13.sh on a fresh server; both use all the GPUs, so not at the same time. Teachers
# stay on the server (no HF upload from here).
#   PLAN=1     print the queues and exit: nothing is started, nothing is written
#   STATUS=1   print which teachers are done (best dev score, LoRA dir) and which queues still run, and exit
#   H200=1     what measurably helped on a 4x H200 box (141 GB each), each still settable by hand:
#              PAD_MULTIPLE=8 (a batch is padded to its longest row rounded up to 8, not 64: the same loss,
#              about 3% less time per step), GEN_BACKEND=auto VLLM_MIN_ROWS=500 (a test set of 500 rows or
#              more is answered by vLLM when a vLLM environment works here, see gen_backend.py: 4788 rows took
#              1 min against 7 min, and model.generate() needed 3-5 min per epoch for test sets of 930-1649
#              rows; dev, ACE's 284 test rows and everything where vLLM fails are answered by model.generate()),
#              VLLM_TIMEOUT_S=1500 (a vLLM that hangs is given up after 25 min per try; gen_backend.py's own
#              limit is 1.5 h for OntoNotes). Micro-batch and evaluation batch stay the scripts' own (8 x 4,
#              64): the card is busy 99% of the time at those, so BATCH_SIZE=16 GRAD_ACC=2 or 32 x 1, and
#              EVAL_BATCH_SIZE=128 or 256, took the same time and only more memory (41, 93 and 133 GB at
#              micro-batch 8, 16, 32 on OntoNotes), and two jobs on one card each ran at half speed. A job
#              that dies of out-of-memory at a size set by hand runs again at the scripts' own
#              (tools/teacher_job.sh).
#   VENV=<dir> the environment with peft, deepspeed and torchrun; default: the first of
#              /mnt/local/uvenvs/unified-ie, ./.venv, the python already on PATH
#   SMOKE=1    every job trains 2 optimizer steps on 64 rows, saves, scores 16 dev and 16 test rows, into
#              results_smoke/ and logs/smoke_*.log on port +1 (never skipped). With H200=1 its 16-row splits
#              go to vLLM too (VLLM_MIN_ROWS=0), so the smoke run tries what the real run will use.
#   BUSY_OK=1  start although a GPU already holds more than 20 GB (default: stop; a job next to another
#              process's memory runs out of its own)
# Needs, after a fresh clone: the environment (requirements.txt) and bash download.sh (models,
# processed_data.zip, mt_v2.zip, specific_domain.zip, vietnamese.zip).
# Console output: logs/{sft,bio,vn}_teacher_*.log; training logs: results/qwen3/<domain>/sft_4B_*/<settings>/log.txt
# The queues run in sessions of their own: Ctrl-C or a closed console stops this script's copy of the logs,
# not the training. STATUS=1 shows where it is; the last lines printed at the start say how to stop it.
cd "$(dirname "$0")"
PLAN=${PLAN:-0} STATUS=${STATUS:-0}

# <dataset>:<train hours x 10 on one 80GB B200, from the run7.sh / run9.sh logs>, longest first
TEACHERS="ontonotes:31 fewrel:16 maven:15 conll03:7 bkee:6 rams:4 ddi:3 vlsp2021:3 tacred:3 ace:2 geneva:2 phee:2 bc5cdr:2 vlsp2020:1"

EE="bash scripts/general_domain/ee/sft_teacher_4B_ee_v2.sh"
NER="bash scripts/general_domain/ner/sft_teacher_4B_ner.sh"
T="bash scripts/domains/sft_teacher_4B.sh"
teacher () {  # $1 = dataset; sets log (console log name), dir (under results/qwen3) and cmd of its teacher
    local ds=$1
    case ${ds} in
        ace|geneva|maven|rams) log=sft_teacher_4B_ee_v2_${ds} dir=general_domain/sft_4B_ee_v2_${ds} cmd="${EE} ${ds}";;
        conll03|ontonotes)     log=sft_teacher_4B_ner_${ds} dir=general_domain/sft_4B_ner_v2_${ds} cmd="${NER} ${ds}";;
        tacred|fewrel)         log=sft_teacher_4B_re_${ds} dir=general_domain/sft_4B_re_${ds}
                               cmd="bash scripts/general_domain/re/sft_teacher_4B_re_${ds}.sh";;
        bc5cdr)                log=bio_teacher_ner_${ds} dir=specific_domain/sft_4B_ner_${ds} cmd="${T} specific_domain ner ${ds}";;
        ddi)                   log=bio_teacher_re_${ds} dir=specific_domain/sft_4B_re_${ds} cmd="${T} specific_domain re ${ds}";;
        phee)                  log=bio_teacher_ee_${ds} dir=specific_domain/sft_4B_ee_${ds} cmd="${T} specific_domain ee ${ds}";;
        vlsp2021)              log=vn_teacher_ner_${ds} dir=vietnamese/sft_4B_ner_${ds} cmd="${T} vietnamese ner ${ds}";;
        vlsp2020)              log=vn_teacher_re_${ds} dir=vietnamese/sft_4B_re_${ds} cmd="${T} vietnamese re ${ds}";;
        bkee)                  log=vn_teacher_ee_${ds} dir=vietnamese/sft_4B_ee_${ds} cmd="${T} vietnamese ee ${ds}";;
        *) echo "unknown dataset ${ds}"; exit 1;;
    esac
}

# every run needs an environment with peft, deepspeed and torchrun (a server image's own python has no peft)
AUTHORS_VENV=/mnt/local/uvenvs/unified-ie
has_packages () {
    command -v python > /dev/null && command -v torchrun > /dev/null && python -c "
import importlib.util as u, sys
sys.exit(0 if u.find_spec('peft') and u.find_spec('deepspeed') else 1)" 2> /dev/null
}
PY=python
if [ -n "${VENV:-}" ]; then
    [ -f "${VENV}/bin/activate" ] || { echo "ERROR: VENV=${VENV} has no bin/activate" >&2; exit 1; }
    source "${VENV}/bin/activate"
elif [ -f ${AUTHORS_VENV}/bin/activate ]; then
    source ${AUTHORS_VENV}/bin/activate
elif [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif has_packages; then
    :
elif { [ "${PLAN}" = 1 ] || [ "${STATUS}" = 1 ]; } && PY=$(command -v python || command -v python3); then
    :   # reading the results needs no package
else
    cat >&2 <<EOF
ERROR: no Python environment with peft, deepspeed and torchrun: VENV is not set, there is no
${AUTHORS_VENV} and no ./.venv, and the python on PATH does not have them. Create one in the repo:
    uv venv .venv --python 3.12 && uv pip install --python .venv -r requirements.txt
or name an existing one: VENV=<dir> bash train_teachers.sh
EOF
    exit 1
fi

# the pod's PET_* rendezvous variables would override --master_port (see run.sh)
for v in $(compgen -e | grep '^PET_' || true); do unset "${v}"; done

# stops a launch: the queues first (no next job), then the trainers (not span_finetune.py) and a vLLM run
STOP="pkill -f '[t]eacher_job'; pkill -f '[.]/finetune.py'; pkill -f '[v]llm_generate'"
RESULTS=results/qwen3 PREFIX="" PORT_OFFSET=0 SMOKE_WORD=""
if [ "${SMOKE:-0}" = 1 ]; then
    RESULTS=results_smoke/qwen3 PREFIX="smoke_" PORT_OFFSET=1 SMOKE_WORD="SMOKE=1 "
    export VLLM_MIN_ROWS=${VLLM_MIN_ROWS:-0}
fi

is_queue () {  # is pid $1 a teacher queue that still runs? (the command line: a pid can be another process after a reboot)
    kill -0 "$1" 2> /dev/null || return 1
    command -v ps > /dev/null || return 0
    ps -ww -o command= -p "$1" 2> /dev/null | grep -q teacher_job
}
running () {  # the queues of any launch (smoke too) that still run, one "gpu<g> (pid <p>)" per line
    local mark pid
    for mark in logs/.*teachers_gpu*_started; do
        [ -s "${mark}" ] || continue
        pid=$(cat "${mark}")
        is_queue "${pid}" && echo "$(basename "${mark}" | sed 's/.*teachers_\(gpu[0-9]*\)_started/\1/') (pid ${pid})"
    done
}
dev_score () { grep '^BEST dev epoch' "$(dirname "$1")/log.txt" | tail -n 1 | sed 's/.*score //'; }
report () {  # $1 = FAILED (after a launch) or "not done" (STATUS=1), then dataset names; 1 if any is not done.
    # Done: a finished run on disk and, after a launch, an exit code 0 of this launch's job. Results of an
    # earlier run alone do not make a job that just died "done" (FORCE=1, and smoke runs are never skipped).
    local word=$1 bad=0 ds log dir cmd job finished lora note n
    shift
    for ds in "$@"; do
        teacher ${ds}
        job=logs/${PREFIX}${log}
        finished=$(${PY} tools/best_lora.py --require-complete ${RESULTS}/${dir} 2> /dev/null) || finished=""
        if [ -n "${finished}" ] && { [ "${word}" != FAILED ] || [ "$(cat ${job}.exit 2> /dev/null)" = 0 ]; }; then
            # the LoRA the KD scripts will take: tools/best_lora.py as they call it, the best dev score of every run
            lora=$(${PY} tools/best_lora.py ${RESULTS}/${dir} 2> /dev/null)
            note=""
            [ "${lora}" != "${finished}" ] && \
                note="  (from a run that stopped early, it has the best dev score; the finished run: dev $(dev_score "${finished}") ${finished})"
            [ -f ${job}.oom.log ] && \
                note="${note}  (second try, at micro-batch 8 x 4, after out of memory: ${job}.oom.log)"
            if grep -q '^vLLM generation failed' ${job}.log 2> /dev/null; then
                note="${note}  (vLLM failed, model.generate() answered: ${job}.log)"
            elif n=$(grep -c '^vLLM answered' ${job}.log 2> /dev/null) && [ "${n}" -gt 0 ]; then
                note="${note}  (vLLM answered ${n} evaluation$([ ${n} = 1 ] || echo s))"
            fi
            printf '%-8s %-10s dev %s  %s%s\n' done ${ds} "$(dev_score "${lora}")" "${lora}" "${note}"
        else
            bad=1
            note=${job}.log
            [ "${word}" = FAILED ] || note=$(${PY} tools/best_lora.py --require-complete ${RESULTS}/${dir} 2>&1 > /dev/null \
                | sed -n 's/.*stopped after \([0-9]*\) of \([0-9]*\) epochs.*/\1 of \2 epochs scored/p' | tail -n 1)
            printf '%-8s %-10s %s\n' "${word}" ${ds} "${note}"
        fi
    done
    return ${bad}
}

if [ "${STATUS}" = 1 ]; then
    names=""
    for item in ${TEACHERS}; do names="${names} ${item%%:*}"; done
    report "not done" ${names}
    rc=$?
    live=$(running)
    [ -n "${live}" ] && echo "still running: $(echo "${live}" | tr '\n' ' ')"
    exit ${rc}
fi

# GPUs: "<index>:<MiB in use>" for each one nvidia-smi lists
USED=""
if command -v nvidia-smi > /dev/null; then
    # only its "<index>, <MiB>" lines: with a broken driver it prints an error text instead, on stdout
    USED=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2> /dev/null | tr -d ' ' | grep '^[0-9][0-9]*,' | tr ',\n' ': ')
fi
if [ -n "${GPUS:-}" ]; then
    list=${GPUS//,/ }
elif command -v nvidia-smi > /dev/null; then
    list=""
    for item in ${USED}; do list="${list} ${item%%:*}"; done
else
    list="0 1 2 3 4 5 6 7"   # no nvidia-smi: the server this script was written on
fi
GPU_LIST=()
for g in ${list}; do
    case ${g} in *[!0-9]*) echo "ERROR: GPUS= takes GPU indices, e.g. GPUS=\"0 1 2 3\"; got '${g}'" >&2; exit 1;; esac
    case " ${GPU_LIST[*]} " in *" ${g} "*) ;; *) GPU_LIST+=(${g});; esac
done
if [ ${#GPU_LIST[@]} = 0 ]; then
    echo "ERROR: no GPU to train on: nvidia-smi lists none (driver not loaded?). Name them: GPUS=\"0 1 2 3\" bash train_teachers.sh" >&2
    exit 1
fi
if [ "${PLAN}" != 1 ]; then
    # before the memory check below: the jobs of a launch that still runs are what fills the cards
    live=$(running)
    if [ -n "${live}" ]; then
        echo "ERROR: teacher queues of an earlier launch are still running: $(echo "${live}" | tr '\n' ' ')" >&2
        echo "wait for them (STATUS=1 bash train_teachers.sh) or stop them: ${STOP}" >&2
        exit 1
    fi
fi
busy=""
for item in ${USED}; do
    case " ${GPU_LIST[*]} " in *" ${item%%:*} "*) ;; *) continue;; esac
    case ${item##*:} in ''|*[!0-9]*) continue;; esac
    [ ${item##*:} -gt 20000 ] && busy="${busy} gpu${item%%:*} (${item##*:} MiB)"
done
if [ -n "${busy}" ] && [ "${BUSY_OK:-0}" != 1 ]; then
    echo "memory already in use on:${busy}. nvidia-smi shows by what; a teacher next to it runs out of memory."
    [ "${PLAN}" = 1 ] || { echo "ERROR: free these GPUs, name others with GPUS=, or start anyway with BUSY_OK=1" >&2; exit 1; }
fi

if [ "${H200:-0}" = 1 ]; then
    export PAD_MULTIPLE=${PAD_MULTIPLE:-8}
    export GEN_BACKEND=${GEN_BACKEND:-auto} VLLM_MIN_ROWS=${VLLM_MIN_ROWS:-500} VLLM_TIMEOUT_S=${VLLM_TIMEOUT_S:-1500}
fi
echo "settings: micro-batch ${BATCH_SIZE:-8} x ${GRAD_ACC:-4}, batches padded to a multiple of ${PAD_MULTIPLE:-64}, evaluation batch ${EVAL_BATCH_SIZE:-64}, answers from ${GEN_BACKEND:-hf}"
if [ $(( ${BATCH_SIZE:-8} * ${GRAD_ACC:-4} )) != 32 ]; then
    echo "WARNING: effective batch $(( ${BATCH_SIZE:-8} * ${GRAD_ACC:-4} )), the teachers of the KD runs were trained at 32 (BATCH_SIZE x GRAD_ACC)"
fi
if [ "${GEN_BACKEND:-hf}" != hf ]; then
    # what every job will find when it picks its backend, said once here instead of an hour into the logs
    picked=$(${PY} -B -c "import gen_backend; print(' | '.join(gen_backend.pick_backend(1)))" 2> /dev/null | tail -n 1)
    case "${picked}" in
        "vllm | "*) echo "vLLM: ${picked#vllm | } answers splits of ${VLLM_MIN_ROWS:-0} rows or more";;
        *)  if [ "${GEN_BACKEND}" = vllm ]; then
                echo "ERROR: GEN_BACKEND=vllm, but ${picked#hf | }. GEN_BACKEND=auto trains anyway, with model.generate()" >&2
                exit 1
            fi
            echo "vLLM: not used, model.generate() answers every split (slower on the large test sets): ${picked#hf | }"
            echo "      to use it: uv venv .venv-vllm --python 3.12 && uv pip install --python .venv-vllm vllm==0.27.1, or VLLM_PY=<its python>";;
    esac
fi

if [ "${PLAN}" != 1 ]; then
    mkdir -p logs

    # data: general_domain folders + label maps from processed_data.zip, mt_v2 from mt_v2.zip; <domain>.zip holds data/<domain>/label_map.tsv
    # and processed_data/<domain>/*/qwen (all via download.sh). Python's zipfile: the image has no unzip binary.
    if [ ! -f data/general_domain/ner_label_map.tsv ] || [ ! -f processed_data/general_domain/ner_v2/qwen/train_0.bin ]; then
        [ -f processed_data.zip ] || { echo "missing processed_data.zip: fetch it with bash download.sh first"; exit 1; }
        echo "unpacking processed_data.zip"
        python -c "import zipfile; zipfile.ZipFile('processed_data.zip').extractall('.')" || exit 1
    fi
    # mt_v2 (from mt_v2.zip) is for the students, unpacked here too so one script readies all the data
    if [ ! -f processed_data/general_domain/mt_v2/qwen/train_0.bin ]; then
        python tools/unpack_data.py mt_v2 || exit 1
    fi
    for d in specific_domain vietnamese; do
        if [ ! -f data/${d}/label_map.tsv ] || [ ! -f processed_data/${d}/all/qwen/train_0.bin ]; then
            [ -f ${d}.zip ] || { echo "missing ${d}.zip: fetch it with bash download.sh first"; exit 1; }
            echo "unpacking ${d}.zip"
            python -c "import zipfile; zipfile.ZipFile('${d}.zip').extractall('.')" || exit 1
        fi
    done
    for f in processed_data/general_domain/{ee_v2,ner_v2,re_tacred,re_fewrel}/qwen/train_0.bin \
             processed_data/{specific_domain,vietnamese}/{ner,re,ee}/qwen/train_0.bin \
             data/general_domain/ee_label_map.tsv data/general_domain/ner_label_map.tsv; do
        [ -f ${f} ] || { echo "missing ${f} after unpacking"; exit 1; }
    done
fi

# the queues: LOAD[i] and QUEUE[i] belong to GPU_LIST[i]
LOAD=() QUEUE=() NAMES=""
for g in "${GPU_LIST[@]}"; do LOAD+=(0); QUEUE+=(""); done
for item in ${TEACHERS}; do
    ds=${item%%:*}
    teacher ${ds}
    if [ "${SMOKE:-0}" != 1 ] && [ "${FORCE:-0}" != 1 ]; then
        if lora=$(${PY} tools/best_lora.py --require-complete ${RESULTS}/${dir} 2> /dev/null); then
            echo "skip ${ds}: already trained (${lora}); FORCE=1 trains it again"
            continue
        fi
        early=$(${PY} tools/best_lora.py --require-complete ${RESULTS}/${dir} 2>&1 > /dev/null \
                | grep -o 'stopped after [0-9]* of [0-9]* epochs' | tail -n 1)
        [ -n "${early}" ] && echo "train ${ds} again: its last run ${early}"
    fi
    best=0
    for i in "${!LOAD[@]}"; do [ ${LOAD[i]} -lt ${LOAD[best]} ] && best=${i}; done
    LOAD[best]=$((LOAD[best] + ${item##*:}))
    QUEUE[best]="${QUEUE[best]} ${ds}"
    NAMES="${NAMES} ${ds}"
done
if [ -z "${NAMES}" ]; then
    echo "every teacher is already trained; FORCE=1 trains them again"
    exit 0
fi
echo "queues (train hours as logged on 80GB B200s, evaluation not included):"
for i in "${!GPU_LIST[@]}"; do
    [ -n "${QUEUE[i]}" ] && echo "gpu${GPU_LIST[i]} ($((LOAD[i] / 10)).$((LOAD[i] % 10)) h):${QUEUE[i]}"
done
[ "${PLAN}" = 1 ] && exit 0

if [ "${SMOKE:-0}" = 1 ]; then
    # a torchrun wrapper appends the smoke flags (argparse keeps the last value) and moves the --save dir
    # to results_smoke/
    mkdir -p logs/smoke_bin
    cat > logs/smoke_bin/torchrun <<EOF
#!/bin/bash
args=() prev=""
for a in "\$@"; do
    [ "\${prev}" = "--save" ] && a="\${a/results\/qwen3/results_smoke/qwen3}"
    args+=("\${a}") prev="\${a}"
done
exec $(command -v torchrun) "\${args[@]}" --train-num 64 --dev-num 16 --epochs 1
EOF
    chmod +x logs/smoke_bin/torchrun
    export PATH="${PWD}/logs/smoke_bin:${PATH}"
fi

QUEUE_LOGS=() QUEUE_PIDS=()
start () {  # $1 = index into GPU_LIST: the teachers of QUEUE[$1], one after the other on that GPU
    local gpu=${GPU_LIST[$1]} ds log dir cmd
    local mark=logs/.${PREFIX}teachers_gpu${gpu}_started
    # the queue writes its pid there: proof that it started, and how a later launch sees that it still runs
    local queue="echo \$\$ > ${mark}; "
    for ds in ${QUEUE[$1]}; do
        teacher ${ds}
        log=logs/${PREFIX}${log}.log
        queue+="GPU=${gpu} PORT=$((29600 + 10 * gpu + PORT_OFFSET)) bash tools/teacher_job.sh ${log} ${cmd}; "
        QUEUE_LOGS+=("${log}")
        rm -f ${log} ${log%.log}.oom.log ${log%.log}.exit
    done
    rm -f ${mark}
    # In a session of its own (fork, setsid): torchrun handles SIGINT and SIGHUP itself, so neither nohup nor
    # "&" keeps a Ctrl-C or a closed console of this script away from the job that is training.
    python -c 'import os, sys
if os.fork():
    os._exit(0)
os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])' bash -c "${queue}" < /dev/null > /dev/null 2>&1
    # the runner hangs up the session as soon as this script exits; a queue still starting up dies then
    # without a log (see run.sh). Wait until the queue's own bash runs.
    for i in $(seq 50); do [ -s ${mark} ] && break; sleep 0.2; done
    if [ -s ${mark} ]; then
        QUEUE_PIDS+=($(cat ${mark}))
        echo "started gpu${gpu} (pid $(cat ${mark})):${QUEUE[$1]}"
    else
        echo "gpu${gpu} queue did not start within 10 s"
    fi
}
for q in "${!GPU_LIST[@]}"; do
    [ -n "${QUEUE[q]}" ] && start ${q}
done

echo "follow: tail -f ${QUEUE_LOGS[*]}"
echo "results: grep -rh 'RESULT test' ${RESULTS}/*/sft_4B_* --include=log.txt"
echo "status: ${SMOKE_WORD}STATUS=1 bash train_teachers.sh"
echo "stop:   ${STOP}"

# the logs also go to this console until every queue ends; if the runner stops this script (Ctrl-C, a closed
# console), only the console copy and the summary below stop, the training goes on
tail -n +1 -F "${QUEUE_LOGS[@]}" 2> /dev/null &
TAIL=$!
alive () { for p in "${QUEUE_PIDS[@]}"; do kill -0 ${p} 2> /dev/null && return 0; done; return 1; }
while alive; do sleep ${POLL_S:-60}; done
sleep 1   # the console copy's last lines
kill ${TAIL} 2> /dev/null
wait ${TAIL} 2> /dev/null
echo "teacher queues finished"
report FAILED ${NAMES}
