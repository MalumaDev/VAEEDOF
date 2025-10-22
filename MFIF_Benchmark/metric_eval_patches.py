from pathlib import Path

import click
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.io import read_image
from tqdm import tqdm, trange

from metrics import Evaluator


class ImageDataset2(torch.utils.data.Dataset):
    def __init__(self, folder, gt_path):
        self.folder = folder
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
                gt = None
                files = []
                for f in f.glob("*"):
                    if "GT" in f.stem:
                        gt = f
                    else:
                        files.append(f)

                for m in methods:
                    self.GT.append(
                        {
                            "path": next(m.glob(f"{key}.*")),
                            "gt": gt,
                            "method": m.stem,
                            "dataset": dataset.stem,
                            "filename": key,
                            "files": files,
                        }
                    )

        self.GT = pd.DataFrame(self.GT)
        self.values = {}

    def __len__(self):
        return len(self.GT)

    def __getitem__(self, idx):
        # Load the image
        image, gt, m, dataset, name, files = self.GT.iloc[idx]
        image = read_image(image) / 255
        gt = read_image(gt) / 255
        files = torch.stack([read_image(f) / 255 for f in files])

        return image, gt, m, dataset, name, files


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
    patch_size = 512
    folder = Path(folder)
    gt_folder = Path(gt_folder)
    assert folder.exists()

    out_results = Path("results_scores.csv")

    evaluator = Evaluator().to(device, non_blocking=True)
    metrics = evaluator.get_metrics()

    results = pd.DataFrame()

    dataloader = DataLoader(
        ImageDataset2(folder, gt_folder), batch_size=4, num_workers=10
    )

    for sample, gt_image, method, dataset, name, files in tqdm(
        dataloader, desc="Samples"
    ):
        b, n, channels, height, width = files.shape

        # Calculate the number of patches in both dimensions with stride
        num_patches_height = height // patch_size
        num_patches_width = width // patch_size

        sample = (
            sample.reshape(
                b,
                channels,
                num_patches_height,
                patch_size,
                num_patches_width,
                patch_size,
            )
            .reshape(
                b,
                channels,
                num_patches_height,
                patch_size,
                num_patches_width,
                patch_size,
            )
            .permute(0, 2, 4, 1, 3, 5)
        ).reshape(b, -1, channels, patch_size, patch_size)

        gt_image = (
            gt_image.reshape(
                b,
                channels,
                num_patches_height,
                patch_size,
                num_patches_width,
                patch_size,
            )
            .reshape(
                b,
                channels,
                num_patches_height,
                patch_size,
                num_patches_width,
                patch_size,
            )
            .permute(0, 2, 4, 1, 3, 5)
        ).reshape(b, -1, channels, patch_size, patch_size)

        files = files.reshape(
            b,
            n,
            channels,
            num_patches_height,
            patch_size,
            num_patches_width,
            patch_size,
        )

        files = files.permute(0, 1, 3, 5, 2, 4, 6)

        files = files.reshape(b, n, -1, 3, patch_size, patch_size)

        scores = torch.zeros(files.size(0), files.size(2), patch_size, patch_size)
        scores2 = (
            torch.ones(files.size(0), files.size(2), patch_size, patch_size) * 1000
        )
        for i in range(n):
            scores = torch.logical_or(scores, (files[:, i] - gt_image).mean(2) == 0)
            scores2 = torch.minimum(scores2, torch.abs(files[:, i] - gt_image).mean(2))

        scores = scores.to(torch.float).mean((2, 3))
        scores2 = scores2.to(torch.float).mean((2, 3))

        # sample, gt_image = (
        #     sample.to(device, non_blocking=True),
        #     gt_image.to(device, non_blocking=True),
        # )
        pbar = tqdm(metrics, leave=False, desc="Metrics")
        for metric in pbar:
            pbar.set_description(f"Metric: {metric}")
            for k in trange(scores.size(1), desc="Patches", leave=False):
                res = evaluator.eval(
                    sample[:, k].to(device, non_blocking=True),
                    gt_image[:, k].to(device, non_blocking=True),
                    None,
                    metric,
                )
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
                                    "scores": scores[i, k].item(),
                                    "scores2": scores2[i, k].item(),
                                }
                                for i in range(len(method))
                            ]
                        ),
                    ],
                )
                del res
            torch.cuda.empty_cache()

    results.to_csv(out_results, index=False)


if __name__ == "__main__":
    main()
