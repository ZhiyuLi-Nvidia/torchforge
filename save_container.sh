#!/bin/bash
# Build and save TorchForge container for Slurm enroot/pyxis
# Usage: sbatch save_container.sh
set -euo pipefail

ACCOUNT="coreai_dlalgo_nemorl"
# Configuration
REPO_DIR="/lustre/fs1/portfolios/coreai/projects/coreai_dlalgo_nemorl/users/zhiyul/benchmark-rl/torchforge"
CONTAINER_OUTPUT_DIR="/lustre/fs1/portfolios/coreai/users/zhiyul/containers"
CONTAINER_NAME="torchforge_grpo_v1.0_flash.sqsh"

# Base container - PyTorch 2.x with CUDA 12.8
# Choose based on what's available on your cluster:
# BASE_CONTAINER="nvcr.io#nvidia/pytorch:25.01-py3"  # Has PyTorch 2.7+
# BASE_CONTAINER="nvcr.io#nvidia/pytorch:25.11-py3"  # Latest
BASE_CONTAINER="nvcr.io#nvidia/pytorch:24.12-py3"     # Stable with PyTorch 2.5+

echo "================================================"
echo "Building TorchForge Container"
echo "Base: ${BASE_CONTAINER}"
echo "Output: ${CONTAINER_OUTPUT_DIR}/${CONTAINER_NAME}"
echo "================================================"

# Create output directory
mkdir -p ${CONTAINER_OUTPUT_DIR}

# Mounts for installation
MOUNTS="${REPO_DIR}:${REPO_DIR}"

# Run container with installation and save
srun -N1 -n1 \
    -A ${ACCOUNT} \
    -J torchforge-grpo \
    -t 1:00:00 \
    -p interactive \
    --gres=gpu:1 \
    --export=ALL \
    --container-image=${BASE_CONTAINER} \
    --container-save=${CONTAINER_OUTPUT_DIR}/${CONTAINER_NAME} \
    --container-mounts=${MOUNTS} \
     --container-writable \
    --container-workdir=${REPO_DIR} \
    bash -c "
set -euo pipefail

echo '================================================'
echo 'Step 1: Update base system'
echo '================================================'
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
    build-essential \
    git \
    wget \
    curl \
    vim \
    infiniband-diags \
    libibverbs-dev \
    librdmacm-dev \
    rdma-core \
    ibverbs-utils \
    ca-certificates

echo '================================================'
echo 'Step 2: Upgrade pip and install build tools'
echo '================================================'
pip install --no-cache-dir --upgrade pip setuptools wheel
pip install --no-cache-dir uv

echo '================================================'
echo 'Step 3: Install PyTorch 2.9.0 with CUDA 12.8'
echo '================================================'
# Install specific PyTorch version required by torchforge
pip uninstall -y torch torchvision torchaudio || true
pip install --no-cache-dir torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128

echo '================================================'
echo 'Step 4: Install torchstore'
echo '================================================'
pip install --no-cache-dir 'git+https://github.com/meta-pytorch/torchstore.git@no-monarch-2026.01.05'

echo '================================================'
echo 'Step 5: Install TorchForge and dependencies'
echo '================================================'
cd ${REPO_DIR}

# Install forge with all dependencies
pip install --no-cache-dir -e '.[dev]'

echo '================================================'
echo 'Step 6: Install additional dependencies'
echo '================================================'
# Flash attention: build from source so it matches PyTorch 2.9.0 ABI.
# Prebuilt wheels are built for older PyTorch and cause: undefined symbol _ZNK3c106SymInt6sym_neERKS0_
export TORCH_CUDA_ARCH_LIST=\"8.0;8.6;8.9;9.0\"
export MAX_JOBS=4
pip install --no-cache-dir --no-binary :all: 'flash-attn==2.8.3' --no-build-isolation

echo '================================================'
echo 'Step 7: Set environment variables'
echo '================================================'
# Create environment setup script that will be sourced
cat > /etc/profile.d/torchforge.sh << 'ENV_EOF'
# TorchForge environment
export CUDA_HOME=/usr/local/cuda
export PATH=\${CUDA_HOME}/bin:\${PATH}
export LD_LIBRARY_PATH=/usr/lib64:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}

# PyTorch settings
export TORCH_CUDA_ARCH_LIST=\"8.0;8.6;8.9;9.0\"
export TORCH_COMPILE_DISABLE=0

# vLLM settings
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# NCCL optimizations
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0

# Disable RDMA for torchstore (can enable if cluster supports it)
export TORCHSTORE_RDMA_ENABLED=0
ENV_EOF

chmod +x /etc/profile.d/torchforge.sh

echo '================================================'
echo 'Step 8: Verify installation'
echo '================================================'
python -c 'import torch; print(f\"PyTorch: {torch.__version__}\"); print(f\"CUDA available: {torch.cuda.is_available()}\"); print(f\"CUDA devices: {torch.cuda.device_count()}\")'
python -c 'import vllm; print(f\"vLLM: {vllm.__version__}\")'
python -c 'import forge; print(f\"Forge: {forge.__version__}\")'
python -c 'import torchtitan; print(\"TorchTitan: OK\")'
python -c 'import flash_attn; print(f\"flash_attn: {flash_attn.__version__}\")'

# Test CUDA
nvidia-smi || echo 'Note: nvidia-smi not available in build environment'

echo '================================================'
echo 'Container build completed successfully!'
echo '================================================'
"

# Check if container was saved successfully
if [ -f "${CONTAINER_OUTPUT_DIR}/${CONTAINER_NAME}" ]; then
    echo ""
    echo "SUCCESS! Container saved to:"
    echo "  ${CONTAINER_OUTPUT_DIR}/${CONTAINER_NAME}"
    echo ""
    echo "Size: $(du -h ${CONTAINER_OUTPUT_DIR}/${CONTAINER_NAME} | cut -f1)"
    echo ""
    echo "To use this container:"
    echo "  srun --container-image=${CONTAINER_OUTPUT_DIR}/${CONTAINER_NAME} \\"
    echo "       --container-mounts=/lustre:/lustre \\"
    echo "       python -m apps.grpo.main --config apps/grpo/qwen3_8b.yaml"
else
    echo "ERROR: Container file not created!"
    exit 1
fi
