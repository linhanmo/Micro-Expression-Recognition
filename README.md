# 人脸细粒度信息驱动的微表情研究

## 创建虚拟环境

```powershell
uv venv .venv --python 3.11.13
.venv\Scripts\Activate.ps1
uv pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

## 构建 RCN-A 基线

```powershell
git clone https://github.com/xiazhaoqiang/ParameterFreeRCNs-MicroExpressionRec.git
python -B -m src.mer build
```

## 首折预跑

```powershell
New-Item -ItemType Directory -Force '.\assets\models' | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile '.\assets\models\face_landmarker.task'
# 数据核查与划分
python -B -m src.mer audit
python -B -m src.mer split
# 生成运动图
python -B -m src.mer prepare --dataset casme2
# P3 四组首折预跑：E3 自动比较 0.1、0.3、1.0 三个 AU 监督系数
python -B -m src.mer smoke --test-subject sub01 --seed 42 --models E0 E1 E2 E3
# 自动化测试
python -B -m pytest -q tests
```

## P4：CASME II 库内正式实验

在项目根目录打开 PowerShell，使用现有 `.venv` 和 P3 已生成的数据。新终端先激活环境。

```powershell
.venv\Scripts\Activate.ps1

# 1. 只读预检：检查划分、运动图、设备及已完成任务数，不训练
python -B -m src.mer loso --device cuda --dry-run

# 2. 正式训练、逐折选模和折外预测。首次启动与中断续跑使用同一条命令
python -B -m src.mer loso --device cuda --resume

# 3. 看到 LOSO finished 后，独立汇总结果；重复执行不会重新训练
python -B -m src.mer evaluate --protocol loso
```

本次配置为 21 折 × 3 个种子 × 6 个候选，共 378 次训练。每折每个种子从 E3 的 0.1、0.3、1.0 三个 AU 系数中按验证集选一个，与 E0–E2 一起用于折外预测。共选出 252 个模型，预计 1,416 条预测。

- 按 `Ctrl+C` 可暂停。第 1 轮、每 5 轮及训练结束时保存断点。保持数据、配置、代码和设备一致，重跑第 2 条命令即可。可在另一个终端用 `Get-Content .\runs\loso\progress.json` 查看进度。
- `runs/loso/` 保存权重、断点、全部候选 `candidates.csv`、入选记录 `selection.csv` 和无标签预测 `predictions.csv`。与 `runs/smoke/` 分开存放。
- 汇总后先看 `reports/loso_summary.md`。同目录的 `loso_predictions.csv` 为带真值的逐片段预测，`loso_metrics.csv` 和 `loso_summary.csv` 为逐种子及跨种子指标，`loso_paired.csv` 和 `loso_deltas.csv` 为配对差值，`loso_confusion.csv` 和 `loso_confusion.png` 为混淆矩阵。
