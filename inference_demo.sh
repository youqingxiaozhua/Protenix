# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

export LAYERNORM_TYPE=fast_layernorm # fast_layernorm, torch
# Kernel options:
# - triangle_attention: supports 'triattention', 'cuequivariance', 'deepspeed', 'torch'
# - triangle_multiplicative: supports 'cuequivariance'(default), 'torch'
# export LAYERNORM_TYPE=fast_layernorm
# export USE_DEEPSPEED_EVO_ATTENTION=false

export LD_LIBRARY_PATH=/mnt/home/faxue/envs/py312/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH

export CUTLASS_PATH=/home/faxue/envs/libs/cutlass
export LAYERNORM_TYPE=fast_layernorm
export USE_DEEPSPEED_EVO_ATTENTION=true

N_sample=5
N_step=200
N_cycle=10
seed=101

input_json_path="examples/test_1k.json"
dump_dir="./output"
model_name="protenix_base_default_v0.5.0"

PYTHONPATH=../:$PYTHONPATH \
    /home/faxue/micromamba/envs/py312/bin/python runner/inference.py \
--seeds ${seed} \
--dump_dir ${dump_dir} \
--input_json_path ${input_json_path} \
--model.N_cycle ${N_cycle} \
--sample_diffusion.N_sample ${N_sample} \
--sample_diffusion.N_step ${N_step} \
--triangle_attention "triattention" \
--triangle_multiplicative "cuequivariance"

# The following is a demo to use DDP for inference
# torchrun \
#     --nproc_per_node $NPROC \
#     --master_addr $WORKER_0_HOST \
#     --master_port $WORKER_0_PORT \
#     --node_rank=$ID \
#     --nnodes=$WORKER_NUM \
#     runner/inference.py \
#     --seeds ${seed} \
#     --dump_dir ${dump_dir} \
#     --input_json_path ${input_json_path} \
#     --model.N_cycle ${N_cycle} \
#     --sample_diffusion.N_sample ${N_sample} \
#     --sample_diffusion.N_step ${N_step}