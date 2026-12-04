#!/bin/bash
# NeuroGPT KaggleERN search, regenerated data
# Usage: bash scripts/review-finetune-KaggleERN-HPO-fixslice.sh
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
results_dir="../results/${dataset}_fixslice"

BS_LIST=(16 32 64)
LR_LIST=(3e-4 1e-4 6e-5)
WD_LIST=(0.0 0.1)

exp_count=1
for batch_size in "${BS_LIST[@]}"; do
    for lr in "${LR_LIST[@]}"; do
        for wd in "${WD_LIST[@]}"; do
            exp_name="hpo_exp${exp_count}_lr${lr}_wd${wd}_bs${batch_size}"
            if ls "${results_dir}/${exp_name}"/*_neurogpt.json >/dev/null 2>&1; then
                echo "=== ${exp_name} already done, skipping ==="
                exp_count=$((exp_count + 1))
                continue
            fi
            echo "=== ${exp_count}/18: ${exp_name} ==="
            CUDA_VISIBLE_DEVICES=${gpu_id} python3 ../src/train_gpt.py \
            --training-style='decoding' \
            --num-decoding-classes=2 \
            --training-steps=10000 \
            --eval_every_n_steps=500 \
            --log-every-n-steps=500 \
            --num_chunks=${num_chunks} \
            --per-device-training-batch-size=${batch_size} \
            --per-device-validation-batch-size=${batch_size} \
            --chunk_len=${chunk_len} \
            --chunk_ovlp=${chunk_ovlp} \
            --run-name=${exp_name} \
            --ft-only-encoder='True' \
            --fold_i=0 \
            --num-encoder-layers=6 \
            --num-hidden-layers=6 \
            --learning-rate=${lr} \
            --weight-decay=${wd} \
            --use-encoder='True' \
            --embedding-dim=1024 \
            --pretrained-model='../pretrained_model/pytorch_model.bin' \
            --dataset-name=${dataset} \
            --dst-data-path=${dataset_path} \
            --seed=0 \
            --pos_weight=${pos_weight} \
            --log-dir="${results_dir}" \
            --metric_for_best_model="eval_validation_bacc"
            exp_count=$((exp_count + 1))
        done
    done
done

python3 ../select_kaggleern_hpo.py --results_dir "${results_dir}"
