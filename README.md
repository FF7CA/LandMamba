# LandMamba

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](https://pytorch.org/)
[![Task: Land Cover Classification](https://img.shields.io/badge/Task-Land%20Cover%20Classification-green.svg)](https://github.com/topics/remote-sensing)

---

## 📖 Introduction

1.  This is the code for our paper:  LandMamba: A high-precision land use segmentation framework integrating state space2
    models with frequency-space decoupling

**Performance Highlights:**

*   **LandCover.ai:** 95.89% OA | 89.61% mIoU 
*   **DeepGlobe Land Cover:** 91.09% OA | 78.57% mIoU 
*   **LoveDA:** 70.25% OA | 58.34% mIoU 

---

## 💻 System Requirements

This model is optimized for **accuracy-critical applications** in geosciences. Due to the sophisticated attention mechanisms and high-resolution inputs, it requires a robust hardware environment.

*   **OS:** Linux (Ubuntu 20.04/22.04 recommended).
*   **GPU:** NVIDIA GPU with **Compute Capability ≥ 8.0** (Ampere architecture or newer).
*   **VRAM:** 
    *   **Training:** ≥ 24GB (e.g., RTX 3090/4090/5090) is strongly recommended.
    *   **Inference:** ≥ 12GB.
*   **CUDA:** 12.4 (Strictly required for the provided installation steps).

---

## 🛠️ Installation

To ensure reproducibility, please follow these steps strictly to configure the Mamba environment.

### 1. Clone the repository
```bash
git clone https://github.com/FF7CA/LandMamba.git
cd LandMamba
```

### 2. Create Environment
```bash
conda create -n aerith python=3.12
conda activate aerith
```

### 3. Install PyTorch (CUDA 12.4)

Note: We use PyTorch 2.6.0 which is compatible with Mamba 2.2.4.
```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

### 4. Install Mamba-SSM & Dependencies
This step requires nvcc (CUDA compiler) to be available in your path.
```bash
# Install core libraries
pip install -r requirements.txt

# Install Mamba components
pip install causal-conv1d==1.6.0
pip install mamba-ssm==2.2.4
```
---

## ⚡ Usage

You can get the pre-trained model here: [FastNet]( https://github.com/JierunChen/FasterNet/releases/download/v1.0/fasternet_t0-epoch.281-val_acc1.71.9180.pth)

## :rocket:Training

```
python train_supervision.py -c ./config/LandCoverai/LandMamba.py
```

```
python train_supervision.py -c ./config/DeepGlobeLC/LandMamba.py
```

```
python train_supervision.py -c ./config/LoveDA/LandMamba.py
```

## :100: Testing

```
python LandCover_test.py -c ./config/LandCoverai/LandMamba.py -o /root/results/LandCoverai/LandMamba --rgb -t 'lr'
```

```
python DeepGlobeLC_test.py -c ./config/DeepGlobeLC/LandMamba.py -o /root/results/DeepGlobeLC/LandMamba --rgb -t 'lr'
```

```
python LoveDA_test.py -c ./config/LoveDA/LandMamba.py -o /root/results/LoveDA/LandMamba --rgb -t 'lr'
```

---

## 📂 Data Preparation

### Download the dataset

```
For LandCover.ai: https://landcover.ai.linuxpolska.com/

For DeepGlobe Land Cover: https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset

For LoveDA: https://github.com/Junjue-Wang/LoveDA
```

### Organize the data as follows:

```text
datasets/
├── LandCoverai/
│   ├── test/
│   ├── train/
│   ├── val/
└── DeepGlobeLC/
│   ├── test/
│   ├── train/
│   ├── val/
└── LoveDA/
│   ├── train/
│   ├── val/
```
## 🤝 Acknowledgement

Our training scripts comes from [GeoSeg](https://github.com/WangLibo1995/GeoSeg). Thanks for the author's open-sourcing code.

- [GeoSeg(UNetFormer)](https://github.com/WangLibo1995/GeoSeg)
- [pytorch lightning](https://www.pytorchlightning.ai/)
- [timm](https://github.com/rwightman/pytorch-image-models)
- [pytorch-toolbelt](https://github.com/BloodAxe/pytorch-toolbelt)
- [ttach](https://github.com/qubvel/ttach)
- [catalyst](https://github.com/catalyst-team/catalyst)
- [mmsegmentation](https://github.com/open-mmlab/mmsegmentation)

