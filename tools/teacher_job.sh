#! /bin/bash
# Runs one teacher job of train_teachers.sh, its console output in a log:
#   bash tools/teacher_job.sh <log> <command ...>
# A job on a larger micro-batch or evaluation batch than the teacher scripts' own (BATCH_SIZE, EVAL_BATCH_SIZE
# set by hand) that dies of a CUDA out-of-memory error runs once more with the scripts' own sizes (8 x 4,
# evaluation batch 64): a teacher lost to a size that does not fit costs more than the size saves (on an H200
# it saved nothing). The run goes to its own <settings> dir (the name carries the sizes); the first console log is
# kept as <log minus .log>.oom.log. Exit code: the last run's, also written to <log minus .log>.exit, where
# train_teachers.sh reads whether the job of this launch ended well (results of an earlier run do not say).
log=$1; shift
"$@" > "${log}" 2>&1
rc=$?
if [ ${rc} != 0 ] && { [ "${BATCH_SIZE:-8}" -gt 8 ] || [ "${EVAL_BATCH_SIZE:-64}" -gt 64 ]; } \
   && grep -qi "out of memory" "${log}"; then
    mv "${log}" "${log%.log}.oom.log"
    echo "out of memory at micro-batch ${BATCH_SIZE:-8}, evaluation batch ${EVAL_BATCH_SIZE:-64}" \
         "(${log%.log}.oom.log): training again at 8 x 4, evaluation batch 64" > "${log}"
    BATCH_SIZE=8 GRAD_ACC=4 EVAL_BATCH_SIZE=64 "$@" >> "${log}" 2>&1
    rc=$?
fi
echo ${rc} > "${log%.log}.exit"
exit ${rc}
