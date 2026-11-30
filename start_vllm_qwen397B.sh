#!/bin/bash

# ============================================================
# Qwen VLLM 多机混合并行服务启动脚本
# 部署架构: 2节点×8GPU (TP=8, PP=2)
# ============================================================

# -------------------------- 核心配置 --------------------------
MODEL_PATH="/share/cuihongxi/Qwen3.5-397B-A17B"
HOST="0.0.0.0"
PORT="8000"
GPU_MEMORY_UTIL="0.85"
MAX_MODEL_LEN="262144 "
TENSOR_PARALLEL_SIZE="8"    # 每个节点的GPU数量
PIPELINE_PARALLEL_SIZE="2"  # 节点总数（新增）
DTYPE="auto"

# -------------------------- 高级配置 --------------------------
# 日志配置
LOG_DIR="/home/cuihongxi/Rec_SelEnhance/llm_logs"
LOG_FILE="${LOG_DIR}/vllm_qwen_$(date +%Y%m%d_%H%M%S).log"

# # 网络配置（根据你的实际网卡修改）
# NCCL_SOCKET_IFNAME="ib0"  # InfiniBand用ib0，以太网用eth0/enp*
# RAY_USAGE_STATS_ENABLED=0 # 禁用Ray使用统计

# -------------------------- 初始化 --------------------------
# 创建日志目录
mkdir -p ${LOG_DIR}

# 打印完整配置信息
echo "=========================================="
echo "VLLM Qwen 多机服务配置"
echo "=========================================="
echo "模型路径: ${MODEL_PATH}"
echo "服务地址: ${HOST}:${PORT}"
echo "GPU显存利用率: ${GPU_MEMORY_UTIL}"
echo "最大上下文长度: ${MAX_MODEL_LEN}"
echo "并行策略: 张量并行=${TENSOR_PARALLEL_SIZE}, 流水线并行=${PIPELINE_PARALLEL_SIZE}"
echo "总GPU需求: $((TENSOR_PARALLEL_SIZE * PIPELINE_PARALLEL_SIZE)) 个"
echo "日志文件: ${LOG_FILE}"
echo "=========================================="

# -------------------------- 前置检查 --------------------------
# 1. 检查模型路径是否存在
if [ ! -d "${MODEL_PATH}" ]; then
    echo "❌ 错误: 模型路径不存在: ${MODEL_PATH}"
    echo "   请确保所有节点都能访问该共享路径"
    exit 1
fi

# 2. 检查Ray集群状态
echo "🔍 检查Ray集群状态..."
if ! ray status > /dev/null 2>&1; then
    echo "❌ 错误: Ray集群未运行或无法连接"
    echo "   请先在头节点启动Ray集群:"
    echo "   ray stop --force && rm -rf /tmp/ray"
    echo "   ray start --head --port=6379 --include-dashboard=false --disable-usage-stats --block"
    echo "   然后在所有工作节点执行:"
    echo "   ray start --address=头节点IP:6379 --block"
    exit 1
fi

# # 3. 检查GPU资源是否足够
# REQUIRED_GPUS=$((TENSOR_PARALLEL_SIZE * PIPELINE_PARALLEL_SIZE))
# AVAILABLE_GPUS=$(ray status | grep -oP 'Total:.*?(\d+) GPUs' | awk '{print $3}')
# if [ "${AVAILABLE_GPUS}" -lt "${REQUIRED_GPUS}" ]; then
#     echo "⚠️  警告: Ray集群可用GPU不足"
#     echo "   需要: ${REQUIRED_GPUS} 个, 可用: ${AVAILABLE_GPUS} 个"
#     echo "   请检查所有工作节点是否已加入集群"
#     read -p "是否继续启动? (y/N) " -n 1 -r
#     echo
#     if [[ ! $REPLY =~ ^[Yy]$ ]]; then
#         exit 0
#     fi
# fi

# -------------------------- 设置环境变量 --------------------------
# 多机通信关键配置（所有节点必须一致）
# export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}
# export GLOO_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}
# export TP_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}
# export RAY_USAGE_STATS_ENABLED=${RAY_USAGE_STATS_ENABLED}
# export NCCL_TIMEOUT=1800  # 增大超时时间，避免大模型加载失败

# 启用InfiniBand RDMA（如有）
# export NCCL_IB_DISABLE=0
# export NCCL_IB_HCA=mlx5_0
# export NCCL_IB_GID_INDEX=3

# echo "✅ 环境变量已设置"
# echo "   通信网卡: ${NCCL_SOCKET_IFNAME}"

# -------------------------- 启动服务 --------------------------
echo "🚀 正在启动 VLLM 多机服务..."
echo "   这可能需要5-15分钟，请耐心等待..."
echo "   完整日志将输出到: ${LOG_FILE}"
echo "=========================================="
export VLLM_USE_FLASHINFER_SAMPLER=0

vllm serve ${MODEL_PATH} \
    --dtype ${DTYPE} \
    --host ${HOST} \
    --port ${PORT} \
    --gpu-memory-utilization ${GPU_MEMORY_UTIL} \
    --max-model-len ${MAX_MODEL_LEN} \
    --distributed-executor-backend ray \
    --tensor-parallel-size ${TENSOR_PARALLEL_SIZE} \
    --pipeline-parallel-size ${PIPELINE_PARALLEL_SIZE} \
    --trust-remote-code \
    2>&1 | tee ${LOG_FILE}

# -------------------------- 服务停止处理 --------------------------
EXIT_CODE=$?
echo "=========================================="
echo "VLLM 服务已停止，退出码: ${EXIT_CODE}"

if [ ${EXIT_CODE} -ne 0 ]; then
    echo "❌ 服务异常终止"
    echo "   排查建议:"
    echo "   1. 查看日志: tail -f ${LOG_FILE}"
    echo "   2. 检查所有节点环境是否一致"
    echo "   3. 清理Ray残留: ray stop --force && rm -rf /tmp/ray"
    echo "   4. 确认模型文件在所有节点可访问"
fi

exit ${EXIT_CODE}