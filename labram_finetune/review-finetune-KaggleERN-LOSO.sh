#!/bin/bash
# KaggleERN leave-one-subject-out, LaBraM
set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

dataset=KaggleERN
dataset_path=/work/HHRI-AI/UCSD_EEG/eeg_data/EEG_data/EEGPT_Data/KaggleERN/s42_n56-labram-fixslice
finetune_ckpt=/work/HHRI-AI/YW/Yirong/LaBramFinetune/checkpoints/labram-base.pth
gpu_id=0
chan_size=56
epochs=50
seed=0
pos_weight=0.413
lr=9e-4
wd=5e-2
bs=512
freeze_type=all
model_type=3ly

if [ "${freeze_type}" = "linear_probe" ]; then
    FREEZE_ARG="--freeze_backbone"
else
    FREEZE_ARG=""
fi
if [ "${model_type}" = "3ly" ]; then
    MODEL_ARG="labram_base_patch200_200_cbramod3lyclassifier"
else
    MODEL_ARG="labram_base_patch200_200"
fi

model_name=labram
task_name=kaggleern
exp_name=loso_lr${lr}_wd${wd}_bs${bs}_seed${seed}
ckpt_parent=./new_ckpt/${dataset}-posWeight${pos_weight}-LOSO/${exp_name}-${model_type}-${freeze_type}
log_parent=./log/${dataset}-posWeight${pos_weight}-LOSO/${exp_name}-${model_type}-${freeze_type}
fold_results_dir=./fold_results_labram_kaggleern_loso_seed${seed}

SUBJECTS=($(for split in train val test; do ls "${dataset_path}/${split}" 2>/dev/null; done \
    | sed -nE 's/^(S[0-9]+)_.*\.pickle$/\1/p' | sort -u -t S -k2,2n))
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

    CUDA_VISIBLE_DEVICES=${gpu_id} python run_class_finetuning.py \
         --output_dir ${ckpt_parent}/${fold_tag} \
         --log_dir ${log_parent}/${fold_tag} \
         --dataset_path ${dataset_path} \
         --channel_size ${chan_size} \
         --pos_weight ${pos_weight} \
         ${FREEZE_ARG} \
         --finetune ${finetune_ckpt} \
         --model ${MODEL_ARG} \
         --classifier_window_size 3 \
         --abs_pos_emb \
         --dist_eval \
         --dataset ${dataset} \
         --seed ${seed} \
         --epochs ${epochs} \
         --lr ${lr} \
         --weight_decay ${wd} \
         --batch_size ${bs} \
         --min_lr 1e-6 \
         --layer_decay 0.65 \
         --drop_path 0.1 \
         --opt_betas 0.9 0.999 \
         --update_freq 1 \
         --warmup_epochs 3 \
         --save_ckpt_freq 5 \
         --disable_rel_pos_bias \
         --disable_qkv_bias \
         --no_save_ckpt \
         --split_mode subject_independent \
         --test_subject ${test_subject} \
         --val_subject ${val_subject} \
         --fold_idx ${i} \
         --model_name ${model_name} \
         --task_name ${task_name} \
         --fold_results_dir ${fold_results_dir}
done

echo "All LOSO folds done. npz/json results under: ${fold_results_dir}"
