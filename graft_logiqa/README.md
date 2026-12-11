# Conductor 接入 GLM-low 的适配实验

当前版本的远程工作目录为 `/mnt/shared-storage-user/solution/tangjia/gpfs2/fugu-ultra-repro/operations/graft-logiqa-glm-low-p0-v2`，默认结果目录为 `/mnt/shared-storage-user/solution/tangjia/gpfs2/fugu-ultra-repro/runs/graft-logiqa-glm-low-p0-v2`。实验可用 `GRAFT_RUN_DIR` 指定独立结果目录。在工作目录执行 `python status.py` 可查看实际调用数、标签数和预算点。训练和评测使用已有的 `ms-swift` Python 环境。

`prepare.py` 固定按材料去重的题集，并用生产请求验证历史回放。`plans.py` 用 step 50 或指定预算的 GRPO 权重生成调度。`adapt.py` 负责反事实采样、贝叶斯热启动和残差 RL。`grpo.py` 从第 50 步的完整训练状态恢复。各臂的 `requests.jsonl` 在每次发送前计数，单个成功响应按任务、分支、步骤、实际请求内容缓存。

`run_suite.sh` 负责衔接阶段。Graft 和 GRPO 分时使用同一批 worker。验证锁定的阈值与候选保存在 `evaluation/lock.json`。结果包括逐题输出 `evaluation/blind-paired.json`、检验与认证结果 `evaluation/results.json`、开销账本 `evaluation/accounting.json` 和学习曲线 `evaluation/adaptation-curve.png`。零次 GLM 使用或认证样本不足时，认证沿用原 base。

`gpu.sh` 在使用卡 0 前检查设备是否空闲，任务结束后释放设备。三个原 worker 各自使用卡 1 至 3。网关配置沿用节点已有的凭据文件。
