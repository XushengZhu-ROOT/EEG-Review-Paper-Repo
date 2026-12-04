#!/bin/bash
# EEGPT KaggleERN search, regenerated data
# Usage: bash scripts/run_kaggleern_hpo_fixslice.sh
set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

data_root=/work/HHRI-AI/UCSD_EEG/eeg_data/EEG_data/EEGPT_Data/KaggleERN/s42_n56-eegpt-fixslice
task_name=EEGPT_KaggleERN_fixslice
gpu_id=0

CUDA_VISIBLE_DEVICES=${gpu_id} python linear_probe_EEGPT_KaggleERN.py \
    --data_root ${data_root} \
    --task_name ${task_name}

python select_kaggleern_hpo.py --output_dir output --task_name ${task_name}
