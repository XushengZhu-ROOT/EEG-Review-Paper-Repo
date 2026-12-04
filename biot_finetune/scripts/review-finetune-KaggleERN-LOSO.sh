#!/bin/bash
# KaggleERN LOSO, BIOT, all folds
# Usage: bash scripts/review-finetune-KaggleERN-LOSO.sh
set -e

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

dataset=KaggleERN
data_root=/work/HHRI-AI/UCSD_EEG/eeg_data/EEG_data/EEGPT_Data/KaggleERN/s42_n56-biot
gpu_id=0

dataset_channels=56
sample_length=3
epochs=50
pretrain_model_channels=16
pretrain_path=pretrained-models/EEG-PREST-${pretrain_model_channels}-channels.ckpt
classifier_type=CBraMod_3lyStyle_LayerNorm-BIOT
pos_weight=0.413

model_name=biot
task_name=kaggleern

lr=5e-4
wd=1e-5
bs=256

freeze_type=all
if [ "${freeze_type}" = "linear_probe" ]; then
    FREEZE_ARG="--freeze_backbone"
else
    FREEZE_ARG=""
fi

fold_results_dir=./fold_results_biot_kaggleern_loso

mapfile -t SUBJECTS < <(
    for split in train val test; do
        ls "${data_root}/${split}" 2>/dev/null
    done | grep -oE '^S[0-9]+' | sort -u -t S -k2 -n
)
N=${#SUBJECTS[@]}

echo "===================================================="
echo "Discovered ${N} subjects: ${SUBJECTS[*]}"
echo "===================================================="

if [ "${N}" -lt 3 ]; then
    echo "ERROR: need at least 3 subjects for subject-independent LOSO, found ${N} under ${data_root}"
    exit 1
fi

for (( i=0; i<N; i++ )); do
    test_subject=${SUBJECTS[$i]}
    val_idx=$(( (i + 1) % N ))
    val_subject=${SUBJECTS[$val_idx]}

    fold_tag=$(printf "fold%02d_test%s" "$i" "$test_subject")
    json_out="${fold_results_dir}/${task_name}_${model_name}_fold$(printf "%02d" "$i").json"

    if [ -f "${json_out}" ]; then
        echo "=== [${fold_tag}] already completed (${json_out} exists), skipping ==="
        continue
    fi

    echo "=================================================================="
    echo "=== LOSO fold $((i+1))/${N}: ${fold_tag}  (val=${val_subject}, test=${test_subject}) ==="
    echo "=================================================================="

    CUDA_VISIBLE_DEVICES=${gpu_id} python run_binary_supervised.py \
        --exp_name "exp_loso_${fold_tag}" \
        --dataset ${dataset} \
        --dataset_dir ${data_root} \
        --n_classes 1 \
        --dataset_channels ${dataset_channels} \
        --in_channels ${pretrain_model_channels} \
        --sampling_rate 200 \
        --token_size 200 \
        --hop_length 100 \
        --sample_length ${sample_length} \
        --batch_size ${bs} \
        --lr ${lr} \
        --weight_decay ${wd} \
        --pos_weight ${pos_weight} \
        --epochs ${epochs} \
        --model ${classifier_type} \
        --pretrain_model_path ${pretrain_path} \
        --output_dir KaggleERNLOSO-${model_name} \
        --split_mode subject_independent \
        --test_subject ${test_subject} \
        --val_subject ${val_subject} \
        --fold_idx $i \
        --model_name ${model_name} \
        --task_name ${task_name} \
        --fold_results_dir ${fold_results_dir} \
        ${FREEZE_ARG}
done

echo "All LOSO folds done. npz/json results under: ${fold_results_dir}"
