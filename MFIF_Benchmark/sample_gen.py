import gc
import math
from pathlib import Path

import click
import torch
import torchvision
import yaml
from PIL import Image
from torchvision.transforms import functional as F
from tqdm import tqdm, trange
from transformers import AutoModel

import models  # noqa: F401


def combine_image_patches_old(
    patches, n_cols, n_rows, height, width, patch_size=512, overlap=0, marge_pad=0
):
    """
    Combines image patches into the original image, handling overlap.

    Args:
        patches: A PyTorch tensor of shape (num_patches, channels, patch_size, patch_size) containing the image patches.
        n_cols: The number of columns in the original image.
        n_rows: The number of rows in the original image.
        patch_size: The size of each patch (assumed to be square).
        overlap: The amount of overlap between adjacent patches. If None, no overlap is assumed.

    Returns:
        A PyTorch tensor of shape (channels, height, width) containing the reconstructed original image.
    """

    num_patches, channels, _, _ = patches.shape

    # Create an empty tensor to store the reconstructed image
    image = torch.zeros(channels, height, width)

    # Iterate over the patches and combine them into the image, accounting for overlap
    for i in trange(num_patches, desc="Combining Patches", leave=False):
        x_start = (i % n_cols) * (patch_size - overlap)
        y_start = (i // n_cols) * (patch_size - overlap)
        x_end = x_start + patch_size
        y_end = y_start + patch_size

        # Handle edge cases where patches might extend beyond the image boundaries
        # x_max = patch_size - (x_end - width) if x_end > width else patch_size
        # y_max = patch_size - (y_end - height) if y_end > height else patch_size
        x_end = min(x_end, width)
        y_end = min(y_end, height)

        x_overlap = 0 if x_start == 0 else overlap
        y_overlap = 0 if y_start == 0 else overlap

        c_patch = patches[i]

        if (x_start == 0 and y_start == 0) or overlap == 0:
            image[:, y_start:y_end, x_start:x_end] = c_patch
            continue

        py_start = max(y_start - (patch_size - overlap), 0)
        px_start = max(x_start - (patch_size - overlap), 0)
        mask = torch.ones(3, y_end - py_start, x_end - px_start)
        new_image = torch.zeros_like(mask)
        new_image[:, y_start - py_start :, x_start - px_start :] = c_patch[
            :, : y_end - y_start, : x_end - x_start
        ]

        if x_overlap != 0:
            start = patch_size - x_overlap
            tmp = torch.linspace(0, 1, overlap - marge_pad).repeat((mask.shape[1], 1))
            mask[:, :, start : start + x_overlap - marge_pad] *= tmp
            mask[:, :, : patch_size - x_overlap] *= 0
        if y_overlap != 0:
            start = patch_size - y_overlap
            tmp = (
                torch.linspace(0, 1, y_overlap - marge_pad)
                .repeat((mask.shape[2], 1))
                .permute(1, 0)
            )
            y_max = patch_size
            if start + y_overlap - marge_pad > mask.size(1):
                y_max = mask.size(1) - start
            mask[:, start : start + y_overlap - marge_pad, :] *= tmp[
                : min(y_max, tmp.size(0)), :
            ]
            mask[:, : patch_size - y_overlap, :] *= 0

        new_image[:, : patch_size - y_overlap, : patch_size - x_overlap] = image[
            :,
            py_start : py_start + patch_size - y_overlap,
            px_start : px_start + patch_size - x_overlap,
        ]

        new_image = (
            image[
                :,
                py_start : min(y_start + patch_size, height),
                px_start : min(x_start + patch_size, width),
            ]
            * (1 - mask)
            + new_image * mask
        )

        image[:, py_start:y_end, px_start:x_end] = new_image

    return image


def combine_image_patches(
    patches, n_cols, n_rows, height, width, patch_size=512, overlap=0, marge_pad=0
):
    """
    Combines image patches into the original image, handling overlap.

    Args:
        patches: A PyTorch tensor of shape (num_patches, channels, patch_size, patch_size) containing the image patches.
        n_cols: The number of columns in the original image.
        n_rows: The number of rows in the original image.
        patch_size: The size of each patch (assumed to be square).
        overlap: The amount of overlap between adjacent patches. If None, no overlap is assumed.

    Returns:
        A PyTorch tensor of shape (channels, height, width) containing the reconstructed original image.
    """

    num_patches, channels, _, _ = patches.shape

    # Create an empty tensor to store the reconstructed image
    image = torch.zeros(channels, height, width)

    for r in range(n_rows):
        c_row = torch.zeros(channels, patch_size, width)

        for c in range(n_cols):
            c_image = patches[c + r * n_cols]

            if c == 0:
                c_row[:, :patch_size, :patch_size] = c_image
                continue

            mask = torch.ones(3, patch_size, patch_size)
            tmp = torch.linspace(0, 1, overlap).repeat((mask.shape[1], 1))
            mask[:, :, :overlap] *= tmp

            start = c * (patch_size - overlap)
            end = min(c * (patch_size - overlap) + patch_size, width)

            c_row[
                :,
                :,
                start:end,
            ] = (
                c_row[
                    :,
                    :,
                    start:end,
                ]
                * (1 - mask)[:, :, : end - start]
                + (c_image * mask)[:, :, : end - start]
            )

        if r == 0:
            image[:, :patch_size, :] = c_row
        else:
            mask = torch.ones_like(c_row)
            tmp = torch.linspace(0, 1, overlap).repeat(mask.shape[-1], 1).T
            mask[:, :overlap, :] *= tmp

            start = (patch_size - overlap) * r
            end = min(patch_size + ((patch_size - overlap) * r), height)

            image[
                :,
                start:end,
                :,
            ] = (
                image[
                    :,
                    start:end,
                    :,
                ]
                * (1 - mask[:, : end - start, :])
                + (c_row * mask)[:, : end - start, :]
            )

    return image


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform if transform is not None else F.to_tensor

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load the image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        # Apply any transformations if specified
        if self.transform:
            image = self.transform(image)

        return image


def to_patches(img, patch_width=512, overlap=0):
    B, C, H, W = img.shape

    n_rows = math.ceil(H / (patch_width - overlap))
    n_cols = math.ceil(W / (patch_width - overlap))

    # Create patches with overlap
    patches = torch.empty(n_rows, n_cols, B, C, patch_width, patch_width)
    for row in range(n_rows):
        for col in range(n_cols):
            start_h = row * (patch_width - overlap)
            end_h = min(start_h + patch_width, H)
            start_w = col * (patch_width - overlap)
            end_w = min(start_w + patch_width, W)
            patch = img[:, :, start_h:end_h, start_w:end_w]
            if patch.shape[1] != patch_width or patch.shape[2] != patch_width:
                patch = F.pad(
                    patch,
                    (
                        0,
                        0,
                        patch_width - patch.shape[-1],
                        patch_width - patch.shape[-2],
                    ),
                    padding_mode="edge",
                )
            patches[row, col] = patch

    new_shape = (n_cols * n_rows, B * C) + patches.shape[-2:]
    return (
        patches.reshape(new_shape),
        n_rows,
        n_cols,
    )


@torch.no_grad()
def generate_examples(
    output_dir,
    all_config,
    folder,
    batch_size,
    device,
):
    folder = Path(folder)
    assert folder.exists()
    output_dir = Path(output_dir) / folder.name
    output_dir.mkdir(exist_ok=True, parents=True)

    files = {}

    for f_image in tqdm(list(folder.glob("*"))):
        if not f_image.is_dir():
            continue
        name = f_image.stem
        images = []
        for image in list(f_image.glob("*")):
            if "GT" not in image.stem:
                images.append(image)

        files[name] = images

    model = None
    tasks = []
    for key in tqdm(all_config):
        del model
        gc.collect()
        torch.cuda.empty_cache()

        config = all_config[key]
        model = AutoModel.from_pretrained(config["model"]).to(
            device=device, non_blocking=True
        )
        model.eval()
        mean = config["mean"]
        std = config["std"]
        if isinstance(mean, float) or isinstance(mean, int):
            mean = (mean,) * 3
        if isinstance(std, float) or isinstance(std, int):
            std = (std,) * 3
        tfms = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean, std),
            ]
        )
        c_output_dir: Path = output_dir / key
        c_output_dir.mkdir(exist_ok=True, parents=True)

        for name in tqdm(files, leave=False, desc=f"Model: {key}"):
            out_path = c_output_dir / f"{name}.png"
            if out_path.exists():
                continue

            dataloader = torch.utils.data.DataLoader(
                ImageDataset(files[name], transform=tfms),
                batch_size=len(files[name]),
                shuffle=False,
            )

            image = next(iter(dataloader))
            b, c, h, w = image.shape
            pad_h = ((h // config["patch_size"]) + 1) * config["patch_size"] - h
            pad_w = ((w // config["patch_size"]) + 1) * config["patch_size"] - w

            image = F.pad(
                image,
                [0, 0, min(pad_w, w - 1), min(pad_h, h - 1)],
                padding_mode="reflect",
            )

            image = F.pad(
                image,
                [0, 0, max(0, pad_w - w + 1), max(0, pad_h - h + 1)],
                padding_mode="constant",
            )

            _, _, NH, NW = image.shape

            patches, n_rows, n_cols = to_patches(
                image,
                config["patch_size"],
                overlap=config["overlap"],
            )

            del image

            images = []

            c_batch_size = config.get("batch_size", batch_size)
            for i in trange(
                math.ceil(patches.shape[0] / c_batch_size),
                desc="Generating image",
                leave=False,
            ):
                img = model.predict(
                    patches[
                        i * c_batch_size : min((i + 1) * c_batch_size, patches.shape[0])
                    ].to(device=device, non_blocking=True)
                )

                img = img.detach().cpu()
                images.append(img)
            images = torch.concatenate(images)
            images = combine_image_patches(
                images,
                n_cols,
                n_rows,
                NH,
                NW,
                config["patch_size"],
                config["overlap"],
            )


            F.to_pil_image(images[:, :h, :w]).save(out_path)
            del images



@click.command()
@click.option(
    "--output_dir",
    default="./results",
    help="Output folder",
)
@click.option(
    "--config",
    default="./config.yaml",
    type=click.Path(exists=True),
    help="Config path",
)
@click.option(
    "--folder",
    default="dataset/data/test",
    type=click.Path(exists=True),
    help="Input folder",
)
@click.option("--batch_size", default=64, type=int, help="Batch size")
@click.option(
    "--device",
    default="cpu" if not torch.cuda.is_available() else "cuda:0",
    type=click.Choice(
        ["cpu"] + [f"cuda:{x}" for x in range(torch.cuda.device_count())]
    ),
    help="Device to use for computation",
)
def cli(
    output_dir,
    config,
    folder,
    batch_size,
    device,
):
    with open(config, "r") as file:
        config = yaml.load(file, Loader=yaml.FullLoader)

    # asyncio.run()
    generate_examples(output_dir, config, folder, batch_size, device)


if __name__ == "__main__":
    cli()  # pylint: disable=no-value-for-parameter
