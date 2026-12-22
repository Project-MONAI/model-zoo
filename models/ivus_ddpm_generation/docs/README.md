# Porcine IVUS DDPM Image Generation

> **Research use only.** Generated images are synthetic. They are not clinical data and must not be used for diagnosis or clinical decision making. The model has not been clinically validated and has no regulatory clearance.

### **Authors**
Vikash Gupta

### **Tags**
Generative, Diffusion, DDPM, DDIM, Ultrasound, IVUS, Intravascular Ultrasound, 2D, Unconditional

## **Model Description**
This is an unconditional denoising diffusion probabilistic model (DDPM) that generates 256x256 single-channel intravascular ultrasound (IVUS) B-mode cross-sections. It was trained from scratch, with no pretrained weights, on porcine in-vivo frames from a 30 MHz rotational catheter.

- **Network:** pixel-space U-Net (`diffusers.UNet2DModel`, 113.7M parameters). There are 6 resolution levels with channels 128-128-256-256-512-512, 2 ResNet blocks per level, and self-attention at 16x16. The bundle wraps it in `scripts/net.IVUSDiffusionUNet` so that `monai.inferers.DiffusionInferer` can drive it.
- **Diffusion:** 1,000 training timesteps, a cosine noise schedule (Nichol & Dhariwal 2021; `schedule: cosine` in MONAI, `squaredcos_cap_v2` in diffusers) rescaled to **zero terminal SNR**, and **v-prediction** (Salimans & Ho 2022). Zero terminal SNR makes the last timestep pure noise, as it is at sampling time, which is what lets the model learn the dark image mean (Lin et al. 2024).
- **Sampling:** `monai.networks.schedulers.DDIMScheduler` with η = 0 and 100 steps by default, **trailing** timesteps (`[999, 989, ..., 9]`) and no sample clipping. MONAI's scheduler has no zero-terminal-SNR option, so `scripts/generate.py` applies the same rescaling to its noise schedule (`zero_terminal_snr: true`). These settings are part of the model: sampling with `leading` timesteps or without the rescaling gives wrong images.
- **Weights:** the exponential moving average (EMA, decay 0.9999) of the training weights.

![16 samples, DDIM 100 steps, seed 0](samples_ddim100.png)

## **Data**
The training data is the **mosaic-nuevosono** subset of [NVIDIA Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF) (CC BY 4.0). It has 9 porcine IVUS acquisitions and 1,010 frames, stored as zea-format HDF5.

| Split | Acquisitions | Frames |
|---|---|---|
| Train | 15_10_18_21, 15_10_50_19, 22_12_10_52, 22_12_29_46, 22_12_38_45, 22_13_10_16, 22_13_56_43 | 760 |
| Validation | 15_16_45_06 | 100 |
| Test | 22_14_29_54 | 150 |

The data is split **by acquisition**, not by frame. Neighbouring frames in a pullback are nearly identical, so a frame-level split would leak near-duplicates of training frames into evaluation.

#### **Preprocessing**
1. Read the B-mode frames from `tracks/*/data/image/values`. The dataset README gives `data/image/values`, which is wrong. The frames are Blosc/zstd-compressed, so reading them needs `hdf5plugin`. The raw RF data is not used.
2. Blank the 2-pixel white border outside the scan circle in the `15_*` acquisitions.
3. Zero-pad to a square centred on the catheter, then resize to 256x256 8-bit grayscale.
4. Scale intensities from [0, 255] to [-1, 1].
5. Training augmentation: the 8 lossless D4 transforms (90° rotations and mirroring). These suit rotationally symmetric IVUS and never interpolate the speckle.

The preprocessing code (steps 1-4) is not part of this bundle. The released weights were trained with a diffusers + PyTorch script on Amazon SageMaker. `configs/train.yaml` reproduces that recipe with MONAI's trainer (see [Training](#training)), but it was not the code that produced the released weights.

#### **Training configuration**
| | |
|---|---|
| Objective | v-prediction, zero-terminal-SNR cosine schedule |
| Steps | 40,000 at batch size 8 (~420 epochs) |
| Optimizer | AdamW, lr 1e-4, 500 warmup steps then cosine decay, weight decay 0, grad clip 1.0 |
| Regularisation | dropout 0.1, D4 augmentation |
| Precision | bf16 autocast |
| Hardware | 1x NVIDIA A10G 24 GB (ml.g5.2xlarge), ~7.3 h |

## **Performance**
**Image intensity.** Mean pixel value (0-255) of 16 generated frames (bundle defaults: DDIM 100 steps, seed 0), compared with real frames. The field of view is the circle inside 90% of the image radius, and the outside is the corners beyond 97%.

| | Whole image | Inside field of view | Outside field of view |
|---|---|---|---|
| Generated (16 frames) | 18.9 | 28.1 | 0.9 |
| Real training frames | 17.6 | | |
| Real test frames | 25.8 | | |
| Real test frames (first 16) | | 37.6 | 0.8 |

The generated background is black, as in real frames, and the overall brightness matches the training frames. The field of view is somewhat darker than in the real test frames (28.1 vs 37.6, 16 frames each).

**Memorisation check:** for each sample, the distance to its nearest training frame (64x64, zero-mean, unit-norm) was divided by the same distance for unseen real val frames. At step 40,000 (16 samples) this ratio was 0.90, and the minimum sample-to-training distance was 0.60. There is no sign of the model copying training frames, but the check uses few samples.

**FID and KID have not been computed for this checkpoint yet.** For reference, the real-vs-real floor measured with torch-fidelity 0.3.0 (Inception-v3 features, KID subset size 100) is:

| Comparison | n | FID | KID |
|---|---|---|---|
| Real train vs real test | 760 / 150 | 111.8 | 0.104 ± 0.008 |
| Real val vs real test | 100 / 150 | 145.2 | 0.132 ± 0.003 |

The floor is high because acquisitions differ from each other and the test set has only 150 frames, so FIDs from this setup are **not comparable to published FIDs**.

**Earlier checkpoint.** An ε-prediction model with the same architecture and data (not released) produced images that were about 5x too bright (mean 127.9) with grey static outside the scan circle, and its KID against the test set was 0.486. Changing the sampler or step count did not help. Switching to v-prediction with zero-terminal-SNR fixed the intensity.

## **MONAI Bundle Commands**
Install the dependencies listed in `configs/metadata.json`. The minimum versions there are the newest that install on Python 3.10. On Python 3.11 or newer, use Pillow 13.0.0 or newer, which fixes known vulnerabilities in earlier Pillow releases. `diffusers` provides the U-Net layers. Run all commands from the bundle root.

Generate 16 PNGs into `./output` (GPU if available, else CPU):
```
python -m monai.bundle run --config_file configs/inference.yaml
```

Override the number of samples, the step count, the seed or the output folder. The step count must divide 1,000 (for example 50, 100, 250 or 1000):
```
python -m monai.bundle run --config_file configs/inference.yaml --num_samples 64 --num_inference_steps 250 --seed 1000 --output_dir ./my_samples
```

Do not change `prediction_type`, `zero_terminal_snr` or `timestep_spacing`: they describe how the weights were trained. Only DDIM sampling has been checked with this model.

### Training
`configs/train.yaml` trains the same network from scratch with `monai.engines.SupervisedTrainer`, following the released recipe: v-prediction on the zero-terminal-SNR cosine schedule, AdamW (lr 1e-4) with 500 warmup steps then cosine decay, gradient clipping at 1.0, D4 augmentation, and an EMA of the weights (decay 0.9999). The pieces MONAI does not provide (the v-prediction target, the learning-rate schedule, gradient clipping and the EMA) are in `scripts/training.py`.

Prepare 256x256 8-bit grayscale PNG frames in `<dataset_dir>/train` and `<dataset_dir>/val` (preprocessing steps 1-3 above, so the pixels stay in [0, 255]; `train.yaml` does the scaling of step 4 and the augmentation of step 5), then run:
```
python -m monai.bundle run --config_file configs/train.yaml --dataset_dir /path/to/frames
```

The defaults (batch size 8, 421 epochs, about 40,000 steps on 760 frames) match the released model and need a GPU with about 24 GB of memory. Mixed precision is off because gradient clipping needs unscaled gradients. Lower `batch_size` if memory is short. Set `ckpt_path` to start from a checkpoint, for example `models/model.pt` to fine-tune the released weights.

Checkpoints are written to `output_dir`. Each holds the raw weights (`model`) and their EMA (`ema_model`). Sample from the EMA weights, as the released model does:
```
python -c "import torch; torch.save(torch.load('results/<run>/<checkpoint>.pt', weights_only=True)['ema_model'], 'models/model.pt')"
```

This config has been run end to end on a small network and a few frames, but has not been used to train a full model. Training with it gives a model of the same kind, not the released weights bit for bit.

Noise for each batch is drawn on the CPU from `torch.Generator().manual_seed(seed + i)`. The same seed and batch size therefore give the same images on CPU, CUDA and MPS, up to floating-point drift.

**TorchScript / TensorRT:** not supported. The network is a `diffusers.UNet2DModel`, which `torch.jit.script` cannot compile.

## **System Configuration**
Inference at batch size 16 with 100 DDIM steps takes about 60 s on one A10G and runs in fp32. Generation also works on CPU and Apple MPS, but more slowly.

## **Limitations**
- **Evaluation is incomplete.** FID/KID against real frames have not been computed for this checkpoint, and the intensity numbers above come from 16 generated frames. Inside the field of view, samples are somewhat darker than the real test frames.
- **The training config is untested at full scale.** `configs/train.yaml` reproduces the training recipe, but has only been run on a small network for 2 epochs.
- **Sampling settings are fixed.** The weights only work with v-prediction, the zero-terminal-SNR schedule and trailing timesteps. Other samplers, and ancestral DDPM sampling, have not been checked.
- **Little data diversity:** only 7 training acquisitions from porcine vessels and one device. The model has not been evaluated on human IVUS, other catheters or other frequencies.
- **Evaluation:** FID/KID rest on a single 150-frame test acquisition. No reader study has been done.
- **Unconditional only:** generation cannot be controlled by anatomy, pathology or segmentation.

## **References**
[1] Ho, J., Jain, A. and Abbeel, P. Denoising Diffusion Probabilistic Models. NeurIPS 2020. https://arxiv.org/abs/2006.11239

[2] Nichol, A. and Dhariwal, P. Improved Denoising Diffusion Probabilistic Models. ICML 2021. https://arxiv.org/abs/2102.09672

[3] Song, J., Meng, C. and Ermon, S. Denoising Diffusion Implicit Models. ICLR 2021. https://arxiv.org/abs/2010.02502

[4] NVIDIA Open-H-RF dataset, mosaic-nuevosono subset. https://huggingface.co/datasets/nvidia/Open-H-RF

[5] Salimans, T. and Ho, J. Progressive Distillation for Fast Sampling of Diffusion Models. ICLR 2022. https://arxiv.org/abs/2202.00512

[6] Lin, S., Liu, B., Li, J. and Yang, X. Common Diffusion Noise Schedules and Sample Steps are Flawed. WACV 2024. https://arxiv.org/abs/2305.08891

# License
The bundle code is released under the MIT License (see `LICENSE`). The model weights are released under the Apache License 2.0. The training data is licensed under CC BY 4.0 (see `docs/data_license.txt`).
