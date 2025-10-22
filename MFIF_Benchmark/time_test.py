import gc
import math
from pathlib import Path
from time import time

import click
import pandas as pd
import torch
import yaml
from PIL import Image
from torchvision.transforms import functional as F
from tqdm import tqdm, trange
from transformers import AutoModel

import models  # noqa: F401


@torch.no_grad()
def generate_examples(
    all_config,
    batch_size,
    device,
):
    model = None
    df = pd.DataFrame()
    for n_images in [2, 3, 4, 5, 6, 7]:
        print(f"Number of images: {n_images}")

        for key in tqdm(all_config):
            del model
            gc.collect()
            torch.cuda.empty_cache()

            config = all_config[key]
            model = AutoModel.from_pretrained(config["model"]).to(
                device=device, non_blocking=True
            )
            model.eval()

            if hasattr(model, "num_images") and model.num_images < n_images:
                images = torch.rand((1, 3 * model.num_images, 512, 512)).to(
                    device=device, non_blocking=True
                )
            else:
                images = torch.rand((1, 3 * n_images, 512, 512)).to(
                    device=device, non_blocking=True
                )

            t = time()
            for i in trange(1000, leave=False, desc=f"Model: {key}"):
                _ = model.predict(images)
            tmp = time() - t
            df = df._append(
                {"model": key, "time": tmp, "n_images": n_images}, ignore_index=True
            )
            # print(f"Time: {tmp:.3f}s")

            df.to_csv("time_test.csv", index=False)


@click.command()
@click.option(
    "--config",
    default="./config.yaml",
    type=click.Path(exists=True),
    help="Config path",
)
@click.option("--batch_size", default=64, type=int, help="Batch size")
@click.option(
    "--device",
    default="cpu" if not torch.cuda.is_available() else "cuda:1",
    type=click.Choice(
        ["cpu"] + [f"cuda:{x}" for x in range(torch.cuda.device_count())]
    ),
    help="Device to use for computation",
)
def cli(
    config,
    batch_size,
    device,
):
    with open(config, "r") as file:
        config = yaml.load(file, Loader=yaml.FullLoader)

    # asyncio.run()
    generate_examples(config, batch_size, device)


if __name__ == "__main__":
    cli()  # pylint: disable=no-value-for-parameter
