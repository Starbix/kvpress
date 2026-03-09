#!/usr/bin/env bash
# =============================================================================
# slurm_launch.sh — SLURM launcher for kvpress evaluations
#
# Submits one sbatch job per (model, dataset/data_dir) combination.
# Each job requests 1 node with 4 GPUs (GH200).
#
# The --environment flag is passed to srun inside the generated job script,
# following the cluster convention (sbatch itself does not take --environment).
#
# Within each job, one evaluate.py process is launched per GPU in parallel,
# each with a different target_size value from TARGET_SIZES.
# The job waits for all four before exiting.
#
# Usage:
#   bash slurm_launch.sh            # submit all jobs
#   bash slurm_launch.sh --dry-run  # write job scripts + print commands, no submission
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# 0. Parse flags
# ---------------------------------------------------------------------------
DRY_RUN=false
for arg in "$@"; do
  [[ "$arg" == "--dry-run" ]] && DRY_RUN=true
done

# ---------------------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_SCRIPT="${SCRIPT_DIR}/evaluate.py"
OUTPUT_DIR="${SCRIPT_DIR}/results"
LOG_DIR="${SCRIPT_DIR}/logs/slurm"
JOB_SCRIPTS_DIR="${SCRIPT_DIR}/logs/job_scripts"

mkdir -p "${LOG_DIR}" "${JOB_SCRIPTS_DIR}"

# ---------------------------------------------------------------------------
# 2. SLURM resource settings
# ---------------------------------------------------------------------------
ACCOUNT="infra01"
ENVIRONMENT="default"          # passed to srun --environment inside the job
NODES=1
GPUS_PER_NODE=4                # GH200 nodes have 4 GPUs
NTASKS_PER_NODE=1
CPUS_PER_TASK=8               # adjust to cluster norms
MEM="256G"                     # adjust to cluster norms
TIME="04:00:00"

# ---------------------------------------------------------------------------
# 3. Models to evaluate
# ---------------------------------------------------------------------------
MODELS=(
  "Qwen/Qwen3-4B-Thinking-2507"
  "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
)

# ---------------------------------------------------------------------------
# 4. DecodingPress / press settings (fixed for this sweep)
# ---------------------------------------------------------------------------
PRESS_NAME="decoding_gkv"
COMPRESSION_RATIO=0.0          # DecodingPress does not use compression_ratio
COMPRESSION_INTERVAL=128
TARGET_SIZES=(256 512 1024 4096)  # one value per GPU — must match GPUS_PER_NODE
HIDDEN_STATES_BUFFER_SIZE=256
QUERY_AWARE=true               # set to false to disable --query_aware

# ---------------------------------------------------------------------------
# 5. Benchmark matrix
#    Each entry is "dataset:data_dir".
#    Use "null" as data_dir when the dataset has no sub-config.
#
#    oneruler data_dir format: {lang}_{context_length}
#    Available languages: cs da de en es fa fi fr hi hu it ja ko nl no pl pt
#                         ru sr st sv sw ta uk vi zh
#    Available context lengths: 4096  8192  16384
# ---------------------------------------------------------------------------
BENCHMARKS=(
  # --- OneRuler (multilingual, 4096 context) ---
  "oneruler:en_4096"
  "oneruler:de_4096"
  "oneruler:fr_4096"

  # --- LongBench v2 ---
  "longbench-v2:0shot"

  # --- AIME 2025 ---
  "aime25:null"
)

# ---------------------------------------------------------------------------
# 6. Helper: safe SLURM job name (no slashes, max 64 chars)
# ---------------------------------------------------------------------------
make_job_name() {
  local model="$1" dataset="$2" data_dir="$3"
  local name
  name="kvp__$(basename "${model}")__${dataset}"
  [[ "${data_dir}" != "null" ]] && name+="__${data_dir}"
  printf '%s' "${name:0:64}"
}

# ---------------------------------------------------------------------------
# 7. Helper: write the self-contained sbatch job script
#
#    Two files are written per job:
#      <job_name>.sh        — the sbatch script (SLURM directives + srun call)
#      <job_name>_worker.sh — the worker script executed inside srun
#                             --environment; runs one evaluate.py per GPU,
#                             each with a different target_size, and waits
#                             for all of them.
# ---------------------------------------------------------------------------
write_job_script() {
  local job_name="$1" model="$2" dataset="$3" data_dir="$4"
  local log_out="${LOG_DIR}/${job_name}.out"
  local script_path="${JOB_SCRIPTS_DIR}/${job_name}.sh"
  local worker_path="${JOB_SCRIPTS_DIR}/${job_name}_worker.sh"

  # Optional flags
  local data_dir_flag="--data_dir \"\""
  [[ "${data_dir}" != "null" ]] && data_dir_flag="--data_dir ${data_dir}"

  local query_aware_flag=""
  ${QUERY_AWARE} && query_aware_flag="--query_aware"

  # Common evaluate.py arguments (--device and --target_size appended per-worker)
  local common_args=(
    --model                     "${model}"
    --dataset                   "${dataset}"
    --press_name                "${PRESS_NAME}"
    --compression_ratio         "${COMPRESSION_RATIO}"
    --compression_interval      "${COMPRESSION_INTERVAL}"
    --hidden_states_buffer_size "${HIDDEN_STATES_BUFFER_SIZE}"
    --output_dir                "${OUTPUT_DIR}"
  )
  [[ -n "${data_dir_flag}" ]]    && common_args+=(${data_dir_flag})
  [[ -n "${query_aware_flag}" ]] && common_args+=("${query_aware_flag}")

  local common_args_str="${common_args[*]}"

  # ------------------------------------------------------------------
  # Write the worker script (executed inside srun --environment)
  # ------------------------------------------------------------------
  cat > "${worker_path}" <<WORKER_SCRIPT
#!/bin/bash
# Worker script for job: ${job_name}
# Fans out one evaluate.py per GPU and waits for all to finish.
set -euo pipefail

cd "${SCRIPT_DIR}"

declare -a PIDS=()

WORKER_SCRIPT

  for gpu_idx in $(seq 0 $(( GPUS_PER_NODE - 1 ))); do
    local target_size="${TARGET_SIZES[${gpu_idx}]}"
    cat >> "${worker_path}" <<GPU_BLOCK
echo "  [GPU ${gpu_idx}] target_size=${target_size} — Starting worker..."
python "${EVAL_SCRIPT}" ${common_args_str} --target_size ${target_size} --device "cuda:${gpu_idx}" \\
  > "${LOG_DIR}/${job_name}__gpu${gpu_idx}__ts${target_size}.out" \\
  2> "${LOG_DIR}/${job_name}__gpu${gpu_idx}__ts${target_size}.err" &
PIDS+=(\$!)

GPU_BLOCK
  done

  cat >> "${worker_path}" <<'WORKER_TAIL'
echo "Launched ${#PIDS[@]} worker(s). Waiting..."

FAILED=0
for pid in "${PIDS[@]}"; do
  wait "${pid}" || FAILED=$(( FAILED + 1 ))
done

echo ""
if (( FAILED > 0 )); then
  echo "ERROR: ${FAILED} / ${#PIDS[@]} worker(s) failed." >&2
  exit 1
fi
echo "All ${#PIDS[@]} workers completed successfully."
WORKER_TAIL

  chmod +x "${worker_path}"

  # ------------------------------------------------------------------
  # Write the outer sbatch script
  # ------------------------------------------------------------------
  cat > "${script_path}" <<SBATCH_SCRIPT
#!/bin/bash
# Auto-generated by slurm_launch.sh — do not edit by hand.
# Model   : ${model}
# Dataset : ${dataset}  (data_dir=${data_dir})
#SBATCH --account=${ACCOUNT}
#SBATCH --job-name=${job_name}
#SBATCH --time=${TIME}
#SBATCH --nodes=${NODES}
#SBATCH --ntasks-per-node=${NTASKS_PER_NODE}
#SBATCH --gpus-per-task=${GPUS_PER_NODE}
#SBATCH --cpus-per-task=${CPUS_PER_TASK}
#SBATCH --mem=${MEM}
#SBATCH --output=${log_out}

set -x
cat \$0

echo "===== Job started : \$(date) ====="
echo "Host    : \$(hostname)"
echo "Model   : ${model}"
echo "Dataset : ${dataset}  (data_dir=${data_dir})"
echo "Press   : ${PRESS_NAME}  target_sizes=${TARGET_SIZES[*]}"
echo ""

srun -ul --environment=${ENVIRONMENT} bash "${worker_path}"

echo ""
echo "===== Job finished: \$(date) ====="
SBATCH_SCRIPT

  chmod +x "${script_path}"
  printf '%s' "${script_path}"
}

# ---------------------------------------------------------------------------
# 8. Submission loop
# ---------------------------------------------------------------------------
TOTAL=0
SUBMITTED=0

echo "============================================================"
echo "  kvpress SLURM launcher"
printf  "  Models     : %d\n" "${#MODELS[@]}"
printf  "  Benchmarks : %d\n" "${#BENCHMARKS[@]}"
printf  "  Total jobs : %d\n" "$(( ${#MODELS[@]} * ${#BENCHMARKS[@]} ))"
echo "  DRY_RUN    : ${DRY_RUN}"
echo "============================================================"
echo ""

for model in "${MODELS[@]}"; do
  for bench in "${BENCHMARKS[@]}"; do
    dataset="${bench%%:*}"
    data_dir="${bench##*:}"
    TOTAL=$(( TOTAL + 1 ))

    job_name=$(make_job_name "${model}" "${dataset}" "${data_dir}")
    log_out="${LOG_DIR}/${job_name}.out"

    script_path=$(write_job_script "${job_name}" "${model}" "${dataset}" "${data_dir}")

    echo "--------------------------------------------------------------"
    echo "Job #${TOTAL}: ${job_name}"
    echo "  model     : ${model}"
    echo "  dataset   : ${dataset}  (data_dir=${data_dir})"
    echo "  script    : ${script_path}"
    echo "  slurm log : ${log_out}"

    if [[ "${DRY_RUN}" == "true" ]]; then
      echo ""
      echo "  [DRY-RUN] would run: sbatch ${script_path}"
      echo ""
      echo "  Generated job script:"
      echo "  ------------------------------------------"
      sed 's/^/  /' "${script_path}"
      echo "  ------------------------------------------"
      echo ""
    else
      JOB_ID=$(sbatch "${script_path}" | awk '{print $NF}')
      echo "  Submitted SLURM job ID: ${JOB_ID}"
      SUBMITTED=$(( SUBMITTED + 1 ))
    fi
  done
done

echo ""
echo "============================================================"
if [[ "${DRY_RUN}" == "true" ]]; then
  echo "  DRY-RUN complete."
  echo "  ${TOTAL} job script(s) written to: ${JOB_SCRIPTS_DIR}/"
  echo "  Re-run without --dry-run to submit."
else
  echo "  Submitted ${SUBMITTED} / ${TOTAL} job(s)."
  echo "  Monitor with : squeue -u \$USER"
  echo "  Logs in      : ${LOG_DIR}/"
fi
echo "============================================================"
