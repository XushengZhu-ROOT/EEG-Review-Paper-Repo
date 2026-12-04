#!/bin/bash
# KaggleERN LOSO, one fold/subject
# Usage: bash scripts/review-finetune-KaggleERN-LOSO.sh
set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

dataset=KaggleERN
dataset_path="/work/HHRI-AI/UCSD_EEG/eeg_data/EEG_data/EEGPT_Data/KaggleERN/s42_n56-neurogpt-fixslice"
gpu_id=0
sample_rate=250
pos_weight=0.413

num_chunks=2
window_size=2
chunk_len=$((window_size * sample_rate))
chunk_ovlp=250

# fill from select_kaggleern_hpo.py
lr=
wd=
bs=
if [ -z "${lr}" ] || [ -z "${wd}" ] || [ -z "${bs}" ]; then
    echo "ERROR: lr, wd and bs are empty. Run scripts/review-finetune-KaggleERN-HPO-fixslice.sh and paste the three lines it prints."
    exit 1
fi
seed=0

MAX_STEPS=10000
model_name=neurogpt
task_name=kaggleern

exp_name="LOSO_lr${lr}_wd${wd}_bs${bs}_seed${seed}"
fold_results_dir="../fold_results_neurogpt_kaggleern_LOSO/${exp_name}"

# Subjects, numeric order
SUBJECTS=($(
    for split in train val test; do
        ls "${dataset_path}/${split}"
    done | grep -E '^S[0-9]+_.*\.pickle$' | cut -d_ -f1 | sort -t S -k2,2n -u
))
N=${#SUBJECTS[@]}

echo "===================================================="
echo "Discovered ${N} subjects: ${SUBJECTS[*]}"
echo "===================================================="

if [ "${N}" -lt 3 ]; then
    echo "ERROR: need at least 3 subjects for subject-independent LOSO, found ${N}"
    exit 1
fi

for (( i=0; i<N; i++ )); do
    test_subject=${SUBJECTS[$i]}
    val_subject=${SUBJECTS[$(( (i + 1) % N ))]}

    fold_tag=$(printf "fold%02d_test%s" "$i" "$test_subject")
    json_out="${fold_results_dir}/${task_name}_${model_name}_fold$(printf "%02d" "$i").json"

    if [ -f "${json_out}" ]; then
        echo "=== [${fold_tag}] already completed (${json_out} exists), skipping ==="
        continue
    fi

    echo "=================================================================="
    echo "=== LOSO fold $((i+1))/${N}: ${fold_tag}  (val=${val_subject}, test=${test_subject}) ==="
    echo "=================================================================="

    CUDA_VISIBLE_DEVICES=${gpu_id} python3 ../src/train_gpt.py \
        --training-style='decoding' \
        --num-decoding-classes=2 \
        --training-steps=${MAX_STEPS} \
        --eval_every_n_steps=500 \
        --log-every-n-steps=500 \
        --num_chunks=${num_chunks} \
        --per-device-training-batch-size=${bs} \
        --per-device-validation-batch-size=${bs} \
        --chunk_len=${chunk_len} \
        --chunk_ovlp=${chunk_ovlp} \
        --run-name=${exp_name}_${fold_tag} \
        --ft-only-encoder='True' \
        --fold_i=$i \
        --num-encoder-layers=6 \
        --num-hidden-layers=6 \
        --learning-rate=${lr} \
        --weight-decay=${wd} \
        --use-encoder='True' \
        --embedding-dim=1024 \
        --pretrained-model='../pretrained_model/pytorch_model.bin' \
        --dataset-name=${dataset} \
        --dst-data-path=${dataset_path} \
        --seed=${seed} \
        --pos_weight=${pos_weight} \
        --log-dir="../results/${dataset}_LOSO" \
        --metric_for_best_model="eval_validation_bacc" \
        --split-mode=subject_independent \
        --test-subject=${test_subject} \
        --val-subject=${val_subject} \
        --fold-idx=$i \
        --model-name=${model_name} \
        --task-name=${task_name} \
        --fold-results-dir=${fold_results_dir}

    echo "--- fold ${fold_tag} done ---"
    echo ""
done

echo "All LOSO folds done. npz/json results under: ${fold_results_dir}"
echo "Aggregate with: cd .. && python3 aggregate_loso_results_stress.py --fold_results_dir ${fold_results_dir#../} --task ${task_name} --model ${model_name} --out loso_results_${model_name}_${task_name}_${exp_name}.csv --cm_out loso_confusion_matrix_${model_name}_${task_name}_${exp_name}.npy"
