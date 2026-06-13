#!/bin/bash
# FMNeRD Image DM Training

cuda_id=0
dst="CIFAR10"
res=32
net="ConvNet"
ipc=1
sh_file="run_image_DM.sh"
eval_mode="S"
data_path="./data"
save_path="./results"

batch_syn=0
dipc=0
lr_nf=5e-5
lr_code=1e-3

CUDA_VISIBLE_DEVICES=${cuda_id} python image/main_DM.py \
    --method DM \
    --dataset ${dst} \
    --res ${res} \
    --model ${net} \
    --ipc ${ipc} \
    --sh_file ${sh_file} \
    --eval_mode ${eval_mode} \
    --data_path ${data_path} \
    --save_path ${save_path} \
    --batch_syn ${batch_syn} \
    --dipc ${dipc} \
    --lr_nf ${lr_nf} \
    --lr_code ${lr_code}
