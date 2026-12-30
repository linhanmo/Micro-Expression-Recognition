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
# E0 首折预跑
python -B -m src.mer smoke --test-subject sub01 --seed 42 --models E0
# 自动化测试
python -B -m pytest -q tests
```
