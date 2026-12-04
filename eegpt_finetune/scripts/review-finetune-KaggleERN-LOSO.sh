#!/bin/bash
# EEGPT KaggleERN subject-independent LOSO
# Usage: bash scripts/review-finetune-KaggleERN-LOSO.sh
set -e

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

gpu_id=0
data_root=/work/HHRI-AI/UCSD_EEG/eeg_data/EEG_data/EEGPT_Data/KaggleERN/s42_n56-eegpt-fixslice
fold_results_dir=./fold_results_eegpt_kaggleern
expected_subjects=16

# fill from select_kaggleern_hpo.py
lr=
wd=
bs=
if [ -z "${lr}" ] || [ -z "${wd}" ] || [ -z "${bs}" ]; then
    echo "ERROR: lr, wd and bs are empty. Run scripts/run_kaggleern_hpo_fixslice.sh and paste the three lines it prints."
    exit 1
fi

for split in train val test; do
    if [ ! -d "${data_root}/${split}" ]; then
        echo "ERROR: ${data_root}/${split} not found under $(pwd)."
        exit 1
    fi
done

SUBJECTS=()
while IFS= read -r subject; do
    SUBJECTS+=("${subject}")
done < <(
    for split in train val test; do
        ls "${data_root}/${split}"
    done | grep -E '^S[0-9]+_.*\.pickle$' | grep -oE '^S[0-9]+' | sort -u -t S -k2,2n
)
N=${#SUBJECTS[@]}

echo "===================================================="
echo "Discovered ${N} subjects: ${SUBJECTS[*]}"
echo "===================================================="

if [ "${N}" -lt 3 ]; then
    echo "ERROR: need at least 3 subjects for subject-independent LOSO, found ${N}"
    exit 1
fi
if [ "${N}" -ne "${expected_subjects}" ]; then
    echo "WARNING: expected ${expected_subjects} KaggleERN subjects, found ${N}"
fi

for (( i=0; i<N; i++ )); do
    test_subject=${SUBJECTS[$i]}
    val_idx=$(( (i + 1) % N ))
    val_subject=${SUBJECTS[$val_idx]}

    fold_tag=$(printf "fold%02d_test%s" "$i" "$test_subject")
    json_out="${fold_results_dir}/kaggleern_eegpt_fold$(printf "%02d" "$i").json"

    if [ -f "${json_out}" ]; then
        echo "=== [${fold_tag}] already completed (${json_out} exists), skipping ==="
        continue
    fi

    echo "=================================================================="
    echo "=== LOSO fold $((i+1))/${N}: ${fold_tag}  (val=${val_subject}, test=${test_subject}) ==="
    echo "=================================================================="

    CUDA_VISIBLE_DEVICES=${gpu_id} python linear_probe_EEGPT_KaggleERN.py \
        --split_mode subject_independent \
        --test_subject "${test_subject}" \
        --val_subject "${val_subject}" \
        --fold_idx "$i" \
        --fold_results_dir ${fold_results_dir} \
        --data_root ${data_root} \
        --task_name EEGPT_KaggleERN \
        --batch_size ${bs} \
        --max_lr ${lr} \
        --weight_decay ${wd} \
        --max_epochs 50
done

echo "All LOSO folds done. npz/json results under: ${fold_results_dir}"
