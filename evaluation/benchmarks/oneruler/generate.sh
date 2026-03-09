# The following script prepares the synthetic data benchmark for OneRuler (multilingual RULER).
# Before running this script, make sure the OneRuler repo is cloned and data files are present:
#   - OneRuler/OneRuler/data/books/{lang}/*.txt  (one book per language)
#   - OneRuler/OneRuler/data/prompt/{lang}/niah.txt
#   - OneRuler/OneRuler/data/prompt/{lang}/cwe.txt
#   - OneRuler/OneRuler/data/vocab/100_noun_list_translated.tsv
#   - OneRuler/OneRuler/data/vocab/dictionaries/{Language}/{Language}.csv
#
# Usage: bash generate.sh
# Run from the root of the kvpress repo (or adjust ONERULER_DIR accordingly).

ONERULER_DIR="/Users/cedriclaubacher/ETH/MT/OneRuler"
DATA_DIR="data/oneruler"
TOKENIZER_PATH="meta-llama/Meta-Llama-3.1-8B"

MAX_JOBS=8

export STANZA_RESOURCES_DIR="${ONERULER_DIR}/stanza_resources"

SEQ_LENGTHS=(
    4096
    8192
    16384
)

# All 26 languages present in the OneRuler data
LANGUAGES=(
    "en"
    "cs"
    "da"
    "de"
    "es"
    "fa"
    "fi"
    "fr"
    "hi"
    "hu"
    "it"
    "ja"
    "ko"
    "nl"
    "no"
    "pl"
    "pt"
    "ru"
    "sr"
    "st"
    "sv"
    "sw"
    "ta"
    "uk"
    "vi"
    "zh"
)

# Task names matching OneRuler's config/synthetic.yaml
TASKS=(
    "niah_single"
    "niah_none"
    "niah_multikey"
    "niah_multivalue"
    "niah_multiquery"
    "cwe"
    "cwe_easy"
)

# ---------------------------------------------------------------------------
# Job-pool helpers
# ---------------------------------------------------------------------------

# Wait until the number of background jobs drops below MAX_JOBS.
wait_for_slot() {
    while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do
        wait -n 2>/dev/null || sleep 0.5
    done
}

# Wait for all remaining background jobs and collect exit codes.
wait_all() {
    local failed=0
    for pid in $(jobs -rp); do
        wait "$pid" || (( failed++ ))
    done
    return "$failed"
}

# ---------------------------------------------------------------------------
# Log directory — one file per job so output doesn't interleave
# ---------------------------------------------------------------------------
LOG_DIR="${DATA_DIR}/logs"
mkdir -p "${LOG_DIR}"

echo "Starting generation: ${#LANGUAGES[@]} languages × ${#SEQ_LENGTHS[@]} seq lengths × ${#TASKS[@]} tasks"
echo "Concurrency: ${MAX_JOBS} parallel jobs"
echo "Logs: ${LOG_DIR}"
echo ""

TOTAL=0
SKIPPED=0

for LANGUAGE in "${LANGUAGES[@]}"; do
    for MAX_SEQ_LENGTH in "${SEQ_LENGTHS[@]}"; do
        SAVE_DIR="${DATA_DIR}/${LANGUAGE}/${MAX_SEQ_LENGTH}"
        mkdir -p "${SAVE_DIR}"

        for TASK in "${TASKS[@]}"; do
            # Skip if the output file already exists with the expected number of lines.
            OUTPUT_FILE="${SAVE_DIR}/${TASK}/validation.jsonl"
            if [[ -f "${OUTPUT_FILE}" ]] && (( $(wc -l < "${OUTPUT_FILE}") >= 500 )); then
                (( SKIPPED++ ))
                continue
            fi

            wait_for_slot

            LOG_FILE="${LOG_DIR}/${LANGUAGE}_${MAX_SEQ_LENGTH}_${TASK}.log"

            (
                cd "${ONERULER_DIR}" && \
                python OneRuler/prepare.py \
                    --save_dir "${OLDPWD}/${SAVE_DIR}" \
                    --benchmark synthetic \
                    --task "${TASK}" \
                    --tokenizer_path "${TOKENIZER_PATH}" \
                    --tokenizer_type hf \
                    --max_seq_length "${MAX_SEQ_LENGTH}" \
                    --model_template_type base \
                    --num_samples 500 \
                    --lang "${LANGUAGE}" \
                    > "${OLDPWD}/${LOG_FILE}" 2>&1
                EXIT_CODE=$?
                if (( EXIT_CODE != 0 )); then
                    echo "[FAILED] lang=${LANGUAGE} seq=${MAX_SEQ_LENGTH} task=${TASK} (see ${LOG_FILE})" >&2
                fi
                exit $EXIT_CODE
            ) &

            (( TOTAL++ ))
        done
    done
done

echo "Launched ${TOTAL} jobs (skipped ${SKIPPED} already-complete). Waiting for completion..."
wait_all
EXIT=$?

if (( EXIT == 0 )); then
    echo "All jobs completed successfully."
else
    echo "${EXIT} job(s) failed. Check logs in ${LOG_DIR}." >&2
    exit 1
fi
