import asyncio
import io
from pathlib import Path

import aiofiles
import click
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as F
from tqdm import tqdm

from metrics import Evaluator


class ImageDataset2(torch.utils.data.Dataset):
    def __init__(self, folder, gt_path, prev_results: pd.DataFrame, transform=None):
        self.folder = folder
        self.transform = transform if transform is not None else F.to_tensor
        self.GT = []
        for dataset in tqdm(folder.glob("*")):
            if not dataset.is_dir():
                continue

            c_gt = gt_path / dataset.stem
            if not c_gt.exists():
                print("WARNING: We cannot find GT")
                continue

            methods = [d for d in dataset.glob("*") if d.is_dir()]
            for f in c_gt.glob("*"):
                if not f.is_dir():
                    continue

                key = f.stem
                gt = next(f.glob("*GT*.*"))

                for m in methods:
                    if (
                        len(prev_results) == 0
                        or not prev_results.apply(
                            lambda row: row["method"] == m.stem
                            and row["dataset"] == dataset.stem
                            and row["filename"] == key,
                            axis=1,
                        ).any()
                    ):
                        self.GT.append(
                            {
                                "path": next(m.glob(f"{key}.*")),
                                "gt": gt,
                                "method": m.stem,
                                "dataset": dataset.stem,
                                "filename": key,
                            }
                        )

        self.GT = pd.DataFrame(self.GT)
        self.values = {}

    def __len__(self):
        return len(self.GT)

    def __getitem__(self, idx):
        # Load the image
        image, gt, m, dataset, name = self.GT.iloc[idx]
        image = Image.open(image).convert("RGB")
        gt = Image.open(gt).convert("RGB")

        # Apply any transformations if specified
        if self.transform:
            image = self.transform(image)
            gt = self.transform(gt)

        return image, gt, m, dataset, name


@click.command()
@click.option(
    "--folder",
    default="./results",
    help="Output folder",
)
@click.option(
    "--gt_folder",
    default="./GT",
    help="Output folder",
)
@click.option(
    "--device",
    default="cpu" if not torch.cuda.is_available() else "cuda:0",
    type=click.Choice(
        ["cpu"] + [f"cuda:{x}" for x in range(torch.cuda.device_count())]
    ),
    help="Device to use for computation",
)
def main(folder, gt_folder, device):
    folder = Path(folder)
    gt_folder = Path(gt_folder)
    assert folder.exists()

    out_results = Path("results.csv")

    evaluator = Evaluator().to(device, non_blocking=True)
    metrics = evaluator.get_metrics()

    if out_results.exists():
        results = pd.read_csv(out_results, dtype={"filename": str})
    else:
        results = pd.DataFrame()

    dataloader = DataLoader(
        ImageDataset2(folder, gt_folder, results), batch_size=4, num_workers=10
    )

    for sample, gt_image, method, dataset, name in tqdm(dataloader, desc="Samples"):
        sample, gt_image = (
            sample.to(device, non_blocking=True),
            gt_image.to(device, non_blocking=True),
        )
        pbar = tqdm(metrics, leave=False, desc="Metrics")
        for metric in pbar:
            pbar.set_description(f"Metric: {metric}")
            res = evaluator.eval(sample, gt_image, None, metric)
            results = pd.concat(
                [
                    results,
                    pd.DataFrame(
                        [
                            {
                                "res": res[i].item(),
                                "method": method[i],
                                "metric": metric,
                                "dataset": dataset[i],
                                "filename": name[i],
                            }
                            for i in range(len(method))
                        ]
                    ),
                ],
            )
            del res
            torch.cuda.empty_cache()

        results.to_csv("results.csv", index=False)


async def load_image(image_path):
    """Asynchronous function to load an image."""
    async with aiofiles.open(image_path, mode="rb") as f:
        image_data = await f.read()  # Read the image file asynchronously

    # Open the image using PIL (Pillow) from the byte data
    image = Image.open(io.BytesIO(image_data))
    return torchvision.transforms.functional.to_tensor(image)


async def load_images(files):
    tasks = [load_image(image_path) for image_path in files]
    images = await asyncio.gather(*tasks)  # Gather results when all tasks are done
    return images


if __name__ == "__main__":
    main()
