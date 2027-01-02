# 微表情识别

**[Windows（PowerShell）](#windows)** · **[Linux（Bash）](#linux)**

## Windows

### 创建虚拟环境

```powershell
uv venv .venv --python 3.11.13
.venv\Scripts\Activate.ps1
# 安装 PyTorch（CUDA 12.8）
uv pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# 安装其余依赖
uv pip install -r requirements.txt
uv pip check
```

### 下载人脸关键点模型

```powershell
New-Item -ItemType Directory -Force '.\assets\models' | Out-Null
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile '.\assets\models\face_landmarker.task'
```

### 构建 RCN-A 基线（仅在缺少 RCN-A 目录时执行）

```powershell
git clone https://github.com/xiazhaoqiang/ParameterFreeRCNs-MicroExpressionRec.git
```

### 预处理和划分

```powershell
# 构建RCN-A
python -B -m src.mer build
# 将 CASME Ⅱ 和 CAS(ME)^2 放在项目根目录
python -B -m src.mer audit
python -B -m src.mer split
# 生成运动图
python -B -m src.mer prepare --dataset casme2
python -B -m pytest -q tests
```

### 模型训练

```powershell
# CASME II 训练
python -B -m src.mer loso --device cuda --resume
python -B -m src.mer evaluate --protocol loso
# 全源库重训并冻结模型
python -B -m src.mer refit --device cuda --resume
```

### 跨库验证与局部运动分析

```powershell
# CAS(ME)² Part B 跨库验证
python -B -m src.mer prepare --dataset partb
python -B -m src.mer predict --protocol transfer --device cuda
python -B -m src.mer evaluate --protocol transfer
# 区域分析与结果对比
python -B -m src.mer analyze --protocol loso --device cuda
python -B -m src.mer compare
```

### CPU 测速与论文图表

```powershell
python -B -m src.mer benchmark --models E0 E3
python -B -m src.mer report
```

### 离线 Web 演示

```powershell
# 使用本机训练得到的模型
python -B -m src.mer web --open
```

浏览器访问 [http://127.0.0.1:8765](http://127.0.0.1:8765/)。导入片段，确认起止帧后点击播放，左右同步分析并自动估计峰值。

---

## Linux

### 创建虚拟环境

```bash
# 安装系统依赖（Ubuntu）
sudo apt update
sudo apt install -y git curl libgl1 libegl1 libgles2 libglib2.0-0 fonts-noto-cjk
uv venv .venv --python 3.11.13
source .venv/bin/activate
# 安装 PyTorch（CUDA 12.8）
uv pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# 安装其余依赖
uv pip install -r requirements.txt
uv pip check
```

### 下载人脸关键点模型

```bash
mkdir -p assets/models
curl -fL 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -o assets/models/face_landmarker.task
```

### 构建 RCN-A 基线（仅在缺少 RCN-A 目录时执行）

```bash
git clone https://github.com/xiazhaoqiang/ParameterFreeRCNs-MicroExpressionRec.git
```

### 预处理和划分

```bash
# 构建RCN-A
python -B -m src.mer build
# 将 CASME Ⅱ 和 CAS(ME)^2 放在项目根目录
python -B -m src.mer audit
python -B -m src.mer split
# 生成运动图
python -B -m src.mer prepare --dataset casme2
python -B -m pytest -q tests
```

### 模型训练

```bash
# CASME II 训练
python -B -m src.mer loso --device cuda --resume
python -B -m src.mer evaluate --protocol loso
# 全源库重训并冻结模型
python -B -m src.mer refit --device cuda --resume
```

### 跨库验证与局部运动分析

```bash
# CAS(ME)² Part B 跨库验证
python -B -m src.mer prepare --dataset partb
python -B -m src.mer predict --protocol transfer --device cuda
python -B -m src.mer evaluate --protocol transfer
# 区域分析与结果对比
python -B -m src.mer analyze --protocol loso --device cuda
python -B -m src.mer compare
```

### CPU 测速与论文图表

```bash
python -B -m src.mer benchmark --models E0 E3
python -B -m src.mer report
```

### 离线 Web 演示

```bash
# 使用本机训练得到的模型
python -B -m src.mer web --open
```

浏览器访问 [http://127.0.0.1:8765](http://127.0.0.1:8765/)。导入片段，确认起止帧后点击播放，左右同步分析并自动估计峰值。
