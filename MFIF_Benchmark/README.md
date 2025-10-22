# **MFIF_Benchmark**

This repository provides tools for benchmarking Multi-Focus Image Fusion (MFIF) methods using standard evaluation metrics. The toolkit includes scripts to generate fused samples, evaluate image quality metrics, and perform patch-wise metric evaluation.


## 🚀 Usage Instructions

### ✅ Sample Generation

The `sample_gen.py` script is used to generate fused images using different models defined in a config file. Below are the available command-line options:

### 📝 Command

```bash
python sample_gen.py --output_dir ./results --config ./config.yaml --folder dataset/data/test --batch_size 64 --device cuda:0
```

### 🔧 Options

| Argument        | Default                      | Description                                                                 |
|-----------------|------------------------------|-----------------------------------------------------------------------------|
| `--output_dir`  | `./results`                  | Directory where the generated fused images will be saved.                  |
| `--config`      | `./config.yaml`              | Path to the model configuration file (must exist).                         |
| `--folder`      | `dataset/data/test`          | Input folder containing multi-focus image pairs.                           |
| `--batch_size`  | `64`                         | Number of image pairs processed per batch.                                 |
| `--device`      | `cuda:0` or `cpu` (auto-detect) | Device used for computation. Automatically uses GPU if available.         |


---

### 📊 Evaluate Full-Image Metrics

Run this command to compute evaluation metrics for the generated images:

```bash
python metric_eval.py
```

### 🔧 Options

| Argument        | Default         | Description                                                                 |
|-----------------|-----------------|-----------------------------------------------------------------------------|
| `--folder`      | `./results`     | Folder containing the fused output images.                                 |
| `--gt_folder`   | `./GT`          | Folder containing the corresponding ground truth images.                   |
| `--device`      | `cuda:0` or `cpu` (auto-detect) | Device used for computation. Automatically uses GPU if available. |

---

### 🧩 Evaluate Patch-Wise Metrics

To compute metrics over smaller patches of each image (useful for detailed analysis), use:

```bash
python metric_eval_patches.py
```

---

### 📊 Metrics Overview

| Metric Name             | Description                                                                                                       |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------- |
| **SSIM**                | *Structural Similarity Index*             |
| **IW-SSIM**             | *Information Weighted SSIM*                  |
| **MS-SSIM**             | *Multi-Scale SSIM*                        |
| **DISTS**               | *Deep Image Structure and Texture Similarity*    |
| **PieAPP (Resized)**    | *PieAPP with resizing to 512×512*           |
| **PieAPP (Patch-wise)** | PieAPP computed on non-overlapping 512×512 patches.                          |
| **LPIPS (Resized)**     | *Learned Perceptual Image Patch Similarity*                          |
| **LPIPS (Patch-wise)**  | LPIPS computed on patches of size 512×512.                              |
| **HaarPSI**             | *Haar Wavelet-based Perceptual Similarity Index*           |
| **MDSI**                | *Mean Deviation Similarity Index*           |
| **VIF-p**               | *Visual Information Fidelity in pixel domain* |
| **MS-GMSD**             | *Multi-Scale Gradient Magnitude Similarity Deviation*                           |
| **PSNR**                | *Peak Signal-to-Noise Ratio*                  |
| **MSE**                 | *Mean Squared Error*                                     |

> ⚠️ Some metrics like LPIPS and PieAPP are calculated either by resizing the input images to 512×512 or by splitting them into non-overlapping 512×512 patches, depending on image size and evaluation mode.stall -r requirements.txt

---

## 📬 Contact

For questions or contributions, please open an issue or contact the repository maintainer.

---

Here’s a well-formatted and professional **Acknowledgments** section for your README based on the references and code sources you've provided:

---

## 🙏 Acknowledgments

This project leverages models and implementations from several excellent research works and open-source repositories. We gratefully acknowledge the authors and contributors of the following resources:

* **DB-MFIF**: [Zancelot/DB-MFIF](https://github.com/Zancelot/DB-MFIF)

* **GACN**: [Keep-Passion/GACN](https://github.com/Keep-Passion/GACN/tree/master)

* **MFIF-GAN**: [ycwang-libra/MFIF-GAN](https://github.com/ycwang-libra/MFIF-GAN/tree/main)

* **MSI-DTrans**[ouyangbaicai/MSI-DTrans](https://github.com/ouyangbaicai/MSI-DTrans/tree/master)

* **SESF-Fuse**: [Keep-Passion/SESF-Fuse](https://github.com/Keep-Passion/SESF-Fuse/tree/master)


* **SwinFusion**: [Linfeng-Tang/SwinFusion](https://github.com/Linfeng-Tang/SwinFusion)
  
We thank the authors and communities for their contributions to the field and for making their work publicly available.

