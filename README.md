# FM-NeRD: Dataset Distillation via Frequency-Modulated Neural Representation

PyTorch implementation of **FM-NeRD** — disentangled dataset distillation using compact low-frequency DCT codes and a shared conditional neural field with FiLM modulation.

## Paper

### Abstract
Distilling a large-scale dataset into a small yet informative one represents a vital research endeavor, as it mitigates the substantial costs of data storage and model training. A crucial branch of research focuses on parameterizing the synthetic data via the neural field to balance storage efficiency and expressive capability. However, existing parameterization methods often face a challenging trade-off: some approaches are parameter-efficient but struggle to represent the high-frequency details critical for class discrimination, while others, employing a neural field to parameterize a synthetic instance, achieve high expressiveness at the cost of significant parameter redundancy and entangle shared structural priors with instance-specific features. To address these limitations, we propose FM-NeRD, a novel framework that disentangles data representation into macro-structure and micro-details. Specifically, FM-NeRD first encodes an instance’s macro-structure as a compact low-frequency code. This code then modulates a single neural field shared across all instances, which acts as a universal renderer for high-frequency micro-details. By combining the compactness of frequency-domain structural codes with the expressive power of a shared neural field, our design effectively eliminates parameter redundancy and representation entanglement. Extensive experiments demonstrate that our method achieves state-of-the-art performance across various benchmarks, outperforming baseline methods, particularly on high-resolution datasets.

### Introduction
The main contributions of our work are summarized as follows:
- We propose a disentangled and shared framework FM-NeRD for DD. By separating instance representation into a low-frequency structural code and using neural field as a detail renderer, FM-NeRD resolves the parameter redundancy and feature entanglement issues.
- We are the first to incorporate a generative prior into the parameterization process by training a latent diffusion model on the structural codes. This allows for the synthesis of more diverse and realistic structures by sampling from a learned continuous distribution.
- We design a conditional rendering mechanism that combines frequency modulation with positional encoding. This synergy allows the compact structural code to dynamically and precisely control the feature expression of the shared renderer, enabling the faithful synthesis of high-frequency details.
- We demonstrate that FM-NeRD achieves state-of-the-art (SOTA) performance through extensive experiments. Our method surpasses the previous SOTA method DDiF by up to 3.7\% at $128\times128$ resolution and 4.5\% at $256\times256$ resolution on ImageNette with IPC=1. It also establishes new SOTA results on low-resolution datasets, outperforming DDiF by up to 2.4\% on CIFAR-100 with IPC=50.

![method](./figure/method.png)

### Performance

![performance](./figure/Performance.png)

### Visualization of Synthetic Images
![Visualization](./figure/Visualization.png)

## Code 

### Architecture

```
fmnerd/                     # Core FM-NeRD engine
├── fmnerd.py               # Domain-generic FMNeRD class
├── siren_film.py           # Shared Conditional SIREN + FiLM + Positional Encoding
├── dct_utils.py            # DCT/IDCT, frequency-domain code extraction
├── diffusion.py            # Latent Diffusion Model for structural codes
└── hyper_params.py         # Default hyperparameters for all datasets

image/                      # Image domain
├── main_DC.py / main_DM.py # DC / DM training entry points
├── utils.py                # Dataset loaders, augmentations, matching losses
└── networks.py             # ConvNet, ResNet, AlexNet, VGG, LeNet

video/                      # Video domain
├── main_DM.py              # DM training entry point
├── utils.py                # Video loaders, NFDataloader, evaluation
├── networks.py             # ConvNet3D, VideoConvNet variants
└── data/                   # Video dataset classes (UCF101, HMDB51, ...)

voxel/                      # 3D Voxel domain
├── main_DC.py / main_DM.py # DC / DM training entry points
├── utils.py                # Voxel loaders, evaluation
├── networks.py             # Conv3DNet
└── datasets.py             # ModelNetDataset, ShapeNetDataset
```

### Getting Started

```bash
pip install -r requirements.txt
```

All commands are run from the project root.

---

### Image Domain

#### CIFAR-10 (32×32)

**Gradient Matching (DC)**
```bash
python image/main_DC.py \
    --method DC --dataset CIFAR10 --res 32 --model ConvNet --ipc 1 \
    --eval_mode S --data_path ./data --save_path ./results \
    --lr_nf 5e-5 --lr_code 1e-3
```

**Distribution Matching (DM)**
```bash
python image/main_DM.py \
    --method DM --dataset CIFAR10 --res 32 --model ConvNet --ipc 1 \
    --eval_mode S --data_path ./data --save_path ./results \
    --lr_nf 5e-5 --lr_code 1e-3
```

#### CIFAR-100 (32×32)

```bash
python image/main_DC.py \
    --method DC --dataset CIFAR100 --res 32 --model ConvNet --ipc 1 \
    --eval_mode S --data_path ./data --save_path ./results \
    --lr_nf 5e-5 --lr_code 1e-3

python image/main_DM.py \
    --method DM --dataset CIFAR100 --res 32 --model ConvNet --ipc 1 \
    --eval_mode S --data_path ./data --save_path ./results \
    --lr_nf 5e-5 --lr_code 1e-3
```

#### ImageNet Subsets (128×128, IPC=1)

Supported subsets: `nette`, `woof`, `fruits`, `yellow`, `cats` (via `--model ConvNetD5`)

```bash
python image/main_DC.py \
    --method DC --dataset ImageNet --subset nette --res 128 \
    --model ConvNetD5 --ipc 1 --eval_mode S \
    --data_path ./data --save_path ./results \
    --lr_nf 5e-5 --lr_code 1e-3

python image/main_DM.py \
    --method DM --dataset ImageNet --subset nette --res 128 \
    --model ConvNetD5 --ipc 1 --eval_mode S \
    --data_path ./data --save_path ./results \
    --lr_nf 5e-5 --lr_code 1e-3
```

#### ImageNet Subsets (256×256, IPC=1)

```bash
python image/main_DC.py \
    --method DC --dataset ImageNet --subset nette --res 256 \
    --model ConvNetD5 --ipc 1 --eval_mode S \
    --data_path ./data --save_path ./results \
    --lr_nf 5e-5 --lr_code 1e-3 --code_dim 128 --num_frequencies 14 --budget_beta 0.6
```

---

### Video Domain

#### miniUCF101 (16 frames, IPC=1)

```bash
python video/main_DM.py \
    --method DM --dataset miniUCF101 --model ConvNet3D --ipc 1 \
    --eval_mode S --data_path ./data --save_path ./results \
    --frames 16 --preload --lr_nf 5e-5 --lr_code 1e-3
```

---

### 3D Voxel Domain

#### ModelNet10/40 (32³, IPC=1)

**Gradient Matching (DC)**
```bash
python voxel/main_DC.py \
    --method DC --dataset ModelNet --model Conv3DNet --ipc 1 \
    --eval_mode S --data_path ./data --save_path ./results \
    --res 32 --lr_nf 5e-5 --lr_code 1e-3
```

**Distribution Matching (DM)**
```bash
python voxel/main_DM.py \
    --method DM --dataset ModelNet --model Conv3DNet --ipc 1 \
    --eval_mode S --data_path ./data --save_path ./results \
    --res 32 --lr_nf 5e-5 --lr_code 1e-3
```

#### ShapeNet (32³, IPC=1)

```bash
python voxel/main_DC.py \
    --method DC --dataset ShapeNet --model Conv3DNet --ipc 1 \
    --eval_mode S --data_path ./data --save_path ./results \
    --res 32 --lr_nf 5e-5 --lr_code 1e-3
```

---

### Key Hyperparameters

| Parameter | Description | Image | Video | Voxel |
|-----------|-------------|-------|-------|-------|
| `--dim_in` | Input coordinate dim | 2 | 3 | 3 |
| `--num_layers` | SIREN depth | 3-5 | 6 | 3 |
| `--layer_size` | SIREN hidden dim | 32-128 | 40 | 20 |
| `--dim_out` | Output channels | 3 | 3 | 1 |
| `--code_dim` | Structural code dim | 32-128 | 64 | 32 |
| `--num_frequencies` | Positional encoding freqs | 8-14 | 6 | 6 |
| `--budget_beta` | Renderer budget ratio | 0.3-0.6 | 0.5 | 0.3 |
| `--stage1_epochs` | Diffusion pre-train epochs | 2000-5000 | 2000 | 2000 |
| `--lr_nf` | SIREN learning rate | 5e-5 | 5e-5 | 5e-5 |
| `--lr_code` | Code learning rate | 1e-3 | 1e-3 | 1e-3 |

Defaults per dataset/IPC are in `fmnerd/hyper_params.py`.

### Evaluation Modes

| Flag | Behavior |
|------|----------|
| `S` | Same architecture (default) |
| `M` | Cross-architecture: ConvNet, AlexNet, VGG11, ResNet18 |
| `W` | Width ablation: ConvNetW32/64/128/256 |
| `D` | Depth ablation: ConvNetD1-D4 |

### References

- *SIREN: Implicit Neural Representations with Periodic Activation Functions*
- *Dataset Condensation with Gradient Matching (DC)*
- *Dataset Condensation with Distribution Matching (DM)*
- *Frequency Domain-based Dataset Distillation (FreD)*
- *Distilling Dataset into Neural Field (DDiF)*
