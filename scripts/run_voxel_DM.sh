#!/bin/bash
# FMNeRD 3D Voxel DM Training

cuda_id=0
dst="ModelNet"
net="Conv3DNet"
ipc=1
res=32
sh_file="run_voxel_DM.sh"
eval_mode="S"
data_path="./data"
save_path="./results"

batch_syn=0
dipc=0
lr_nf=5e-5
lr_code=1e-3

CUDA_VISIBLE_DEVICES=${cuda_id} python voxel/main_DM.py \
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
    --res ${res} \
    --lr_nf ${lr_nf} \
    --lr_code ${lr_code}
