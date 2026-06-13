#!/bin/bash
# FMNeRD Video DM Training

cuda_id=0
dst="miniUCF101"
net="ConvNet3D"
ipc=1
sh_file="run_video_DM.sh"
eval_mode="S"
data_path="./data"
save_path="./results"
frames=16

batch_syn=0
dipc=0
lr_nf=5e-5
lr_code=1e-3
preload="--preload"

CUDA_VISIBLE_DEVICES=${cuda_id} python video/main_DM.py \
    --method DM \
    --dataset ${dst} \
    --model ${net} \
    --ipc ${ipc} \
    --sh_file ${sh_file} \
    --eval_mode ${eval_mode} \
    --data_path ${data_path} \
    --save_path ${save_path} \
    --batch_syn ${batch_syn} \
    --dipc ${dipc} \
    --frames ${frames} \
    --lr_nf ${lr_nf} \
    --lr_code ${lr_code} \
    ${preload}
