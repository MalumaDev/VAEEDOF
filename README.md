
# 🧠 VAEDOF: Extended Depth of Field with Variational Autoencoders

This repository contains code for training and evaluating **VAEEDOF**, a Variational Autoencoder-based model for generating extended depth of field (EDOF) images.

## 🚀 Running the Experiment (VAEEDOF)

To launch the experiment using multiple GPUs:

```bash
accelerate launch \
  --config_file accelerate_configs/2_gpus.config \
  --gpu_ids 1,2 \
  main.py --config configs/VAEEDOF.yaml
```

✅ You can modify any parameters — including model architecture, training settings, or dataset paths — directly in the YAML config file.

---


## 📦 Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

---

🤗 Pretrained Model on Hugging Face

You can download our model and models used for comparison at:

🔗 [https://huggingface.co/your-username/vaedof](https://huggingface.co/MalumaDev/VAEAEDOF)


---

📄 Citation

If you use VAEEDOF in your research, please cite the following paper:

```
@inproceedings{yourname2025vaedof,
  title     = {VAEEDOF: Extended Depth of Field with Variational Autoencoders},
  author    = {Your Name and Collaborator Name},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  doi       = {10.1234/cvpr.2025.vaedof}
}
```

---

## 📬 Contact

For questions or contributions, feel free to open an issue or a pull request.
