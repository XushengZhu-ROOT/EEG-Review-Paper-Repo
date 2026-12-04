set -e
# KaggleERN 16-fold LOSO launcher
# Run from neurolm_finetune/
n_gpu=2
gpu_id=2,3

# ---- paths ----
dataset_dir=/work/HHRI-AI/UCSD_EEG/eeg_data/EEG_data/EEGPT_Data/KaggleERN/s42_n56-neurolm-fixslice
test_data_dir=/work/HHRI-AI/YW/Yirong/NeuroLM/data/text
NeuroLM_path=checkpoints/NeuroLM-B.pt

dataset=KaggleERN
model_name=NeuroLM
task_name=kaggleern

# ---- LOSO ----
N_FOLDS=16

# ---- hyperparameters ----
chan_size=56
epochs=5
lr=5e-5
wd=0.01
min_lr=5e-5
adamw_b1=0.9
adamw_b2=0.95
tbs=12
ibs=48
seed=1337

results_dir=results/${dataset}/loso_s${seed}_lr${lr}_wd${wd}

for (( fold=0; fold<N_FOLDS; fold++ )); do
    exp_name="loso_fold$(printf '%02d' ${fold})_s${seed}_lr${lr}_wd${wd}"
    out_dir=checkpoints/${dataset}/${exp_name}

    if [ -f "${results_dir}/${task_name}_${model_name}_fold$(printf '%02d' ${fold}).json" ]; then
        echo "=== [fold ${fold}] already completed, skipping ==="
        continue
    fi

    echo "--- [STARTING FOLD #${fold}] ---"
    echo "Exp Name: ${exp_name}"
    echo "Out dir: ${out_dir} | Results dir: ${results_dir}"
    echo "LR: ${lr}, WD: ${wd}, Text BS: ${tbs}, EEG BS: ${ibs}, Seed: ${seed}"
    echo "-----------------------------------"

    CUDA_VISIBLE_DEVICES=${gpu_id} MP_NUM_THREADS=1 torchrun --nnodes=1 --nproc_per_node=${n_gpu} train_instruction.py \
    --dataset_dir ${dataset_dir} \
    --text_data_dir ${test_data_dir} \
    --out_dir ${out_dir} \
    --results_dir ${results_dir} \
    --NeuroLM_path ${NeuroLM_path} \
    --chan_size ${chan_size} \
    --model_name ${model_name} \
    --task_name ${task_name} \
    --fold ${fold} \
    --n_folds ${N_FOLDS} \
    --seed ${seed} \
    --eeg_batch_size ${ibs} \
    --text_batch_size ${tbs} \
    --epochs ${epochs} \
    --learning_rate ${lr} \
    --min_lr ${min_lr} \
    --beta1 ${adamw_b1} \
    --beta2 ${adamw_b2} \
    --weight_decay ${wd}

    echo "--- [FOLD #${fold} FINISHED] ---"
    echo ""
done

echo "========================================"
echo "All ${N_FOLDS} LOSO folds completed."
echo "Results saved under: ${results_dir}"
echo "  ${task_name}_${model_name}_fold{00..$(printf '%02d' $((N_FOLDS-1)))}.npz / .json"
echo "========================================"
