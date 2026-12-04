#!/bin/bash
# KaggleERN 16-fold LOSO launcher
# Usage: bash scripts/review-finetune-KaggleERN-LOSO.sh
set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

dataset=KaggleERN
dataset_path=/work/HHRI-AI/UCSD_EEG/eeg_data/EEG_data/EEGPT_Data/KaggleERN/s42_n56-cbramod
foundation_dir=./pretrained_weights/pretrained_weights.pth
gpu_id=1
chan_size=56
window_size=3
epochs=50
lr=0.0001
wd=0.00002
bs=512
pos_weight=0.413
classifier=all_patch_reps
seed=0
freeze_type=all
model_name=cbramod
task_name=kaggleern
exp_name=exp_hpo_lr${lr}_wd${wd}_bs${bs}_seed${seed}_LOSO

SUBJECTS=(S02 S06 S07 S11 S12 S13 S14 S16 S17 S18 S20 S21 S22 S23 S24 S26)
N=${#SUBJECTS[@]}

if [ "${freeze_type}" = "linear_probe" ]; then
    FREEZE_ARG="--frozen"
else
    FREEZE_ARG=""
fi

parent_dir=./models_weights/${dataset}-posWeight${pos_weight}/${exp_name}-${classifier}-${freeze_type}-subject_independent
fold_results_dir=./fold_results_${task_name}_seed${seed}

for (( i=0; i<N; i++ )); do
    test_subject=${SUBJECTS[$i]}
    val_idx=$(( (i + 1) % N ))
    val_subject=${SUBJECTS[$val_idx]}

    fold_tag=$(printf "fold%02d_test%s" "$i" "$test_subject")
    model_dir=${parent_dir}/${fold_tag}
    fold_json=$(printf "%s/%s_%s_fold%02d.json" "${fold_results_dir}" "${task_name}" "${model_name}" "$i")

    if [ -f "${fold_json}" ]; then
        echo "=== [${fold_tag}] already completed, skipping (val=${val_subject}, test=${test_subject}) ==="
        continue
    fi

    echo "=================================================================="
    echo "=== LOSO fold $((i+1))/${N}: ${fold_tag}  (val=${val_subject}, test=${test_subject}) ==="
    echo "=================================================================="

    python finetune_main.py \
        --seed ${seed} \
        --epochs ${epochs} \
        --downstream_dataset ${dataset} \
        --datasets_dir ${dataset_path} \
        --pos_weight ${pos_weight} \
        --optimizer AdamW \
        --num_of_classes 2 \
        --channel_size ${chan_size} \
        --window_size ${window_size} \
        ${FREEZE_ARG} \
        --classifier ${classifier} \
        --use_pretrained_weights True \
        --foundation_dir ${foundation_dir} \
        --cuda ${gpu_id} \
        --model_dir ${model_dir} \
        --batch_size ${bs} \
        --lr ${lr} \
        --weight_decay ${wd} \
        --split_mode subject_independent \
        --val_subject ${val_subject} \
        --test_subject ${test_subject} \
        --fold_idx ${i} \
        --model_name ${model_name} \
        --task_name ${task_name} \
        --fold_results_dir ${fold_results_dir}
done

echo "All LOSO folds done. npz/json results under: ${fold_results_dir}"
echo "Aggregate with: python3 aggregate_loso_results_stress.py --fold_results_dir ${fold_results_dir} --task ${task_name} --model ${model_name} --out loso_results_${model_name}_${task_name}_seed${seed}.csv --cm_out loso_confusion_matrix_${model_name}_${task_name}_seed${seed}.npy"
