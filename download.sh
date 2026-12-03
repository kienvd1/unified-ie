#! /bin/bash
# Fetches what download.txt lists into this folder, on a server without the downloader download.txt was
# written for (its paths start with /mnt/local/@PROJECT@/unified-ie/, which is this folder here):
#   --url <url> <path>   with curl; a zip that is already whole is kept, a cut-off or broken one is fetched again
#   --hf <repo> <path>   a Hugging Face model, with huggingface_hub (it skips the files it already has)
# The zips are fetched without a token, so they have to be publicly readable. The models need huggingface_hub: create the training
# environment first (requirements.txt); it is taken from VENV=<dir>, /mnt/local/uvenvs/unified-ie or ./.venv,
# else the python on PATH is used.
#   DRY=1        print what would be fetched and where, fetch nothing
#   ONLY=<text>  only the lines of download.txt that contain <text>: ONLY=.zip (the data), ONLY=4B (the teacher's base)
cd "$(dirname "$0")"
THEIRS=/mnt/local/@PROJECT@/unified-ie/

for v in "${VENV:-}" /mnt/local/uvenvs/unified-ie .venv; do
    if [ -n "${v}" ] && [ -f "${v}/bin/activate" ]; then source "${v}/bin/activate"; break; fi
done
PY=$(command -v python || command -v python3) || { echo "ERROR: no python on PATH" >&2; exit 1; }

whole_zip () { ${PY} -I -c "import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)" "$1" 2> /dev/null; }
fetch () { curl -L --fail --silent --show-error --retry 5 --retry-delay 3 "$@"; }

failed=0
while read -r kind source path; do
    case ${kind} in --url|--hf) ;; *) continue;; esac
    if [ -n "${ONLY:-}" ]; then case "${kind} ${source} ${path}" in *"${ONLY}"*) ;; *) continue;; esac; fi
    path=${path#${THEIRS}}
    if [ "${kind}" = --url ]; then
        if [ "${DRY:-0}" = 1 ]; then echo "fetch ${source} -> ${path}"; continue; fi
        if [ -f "${path}" ] && whole_zip "${path}"; then echo "have ${path}"; continue; fi
        echo "fetch ${source} -> ${path}"
        mkdir -p "$(dirname "${path}")"
        # first go on from what is there (a download that was cut off); if that does not give a whole zip, from the start
        if { fetch -C - -o "${path}" "${source}" 2> /dev/null && whole_zip "${path}"; } || \
           { rm -f "${path}"; fetch -o "${path}" "${source}" && whole_zip "${path}"; }; then
            echo "done ${path} ($(du -h "${path}" | cut -f1 | tr -d ' '))"
        else
            rm -f "${path}"
            echo "FAILED ${source}"
            failed=1
        fi
    else
        if [ "${DRY:-0}" = 1 ]; then echo "model ${source} -> ${path}"; continue; fi
        echo "model ${source} -> ${path}"
        if ! ${PY} -c "import huggingface_hub" 2> /dev/null; then
            echo "FAILED ${source}: ${PY} has no huggingface_hub; create the training environment first (requirements.txt)"
            failed=1
        elif ${PY} -c "
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2])" "${source}" "${path}"; then
            echo "done ${path}"
        else
            echo "FAILED ${source}"
            failed=1
        fi
    fi
done < download.txt
exit ${failed}
