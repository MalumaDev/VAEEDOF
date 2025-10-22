import contextlib
import datetime
import logging
import os
import random
import warnings
from functools import partial
from pathlib import Path
from typing import List, Union

import click
import numpy as np
import requests
import torch
import yaml
from accelerate.logging import get_logger
from torch import nn
from urllib3.exceptions import InsecureRequestWarning

logger = get_logger(__name__, log_level="WARNING")


def exists(val):
    return val is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def disable_proxy():
    for x in ["http", "https", "ftp"]:
        key = f"{x}_proxy"
        if key in os.environ:
            del os.environ[key]
        key = key.upper()
        if key in os.environ:
            del os.environ[key]


class AttributeDict(dict):
    __slots__ = ()
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def option_callback(ctx, _, value):
    """Take an yaml file and edit the default value of click

    Args:
        ctx (_type_): click context obj
        _ (_): _
        value (str): path to yaml config

    Returns:
        Path: same as value (Path)
    """
    if value is None:
        return value
    config_file = Path(value)
    if not config_file.exists():
        logger.warning("The configuration file specified doesn't exist")
        return value

    ctx.default_map = ctx.default_map if ctx.default_map else {}
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        ctx.default_map.update(config)
    return config_file


def log_callback(ctx, _, log_file):
    log_file_path = Path(log_file)
    config = ctx.params["config"]
    if not log_file_path.is_file():
        log_file_path = (
            log_file_path
            / f"{config.stem if isinstance(config,Path) else ''}_{datetime.today().strftime('%Y%m%d%H%M')}"
        )
    elif log_file_path.exists():
        click.confirm("File already exists. Do you want to override?", abort=True)
    log_file_path.parent.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(format="", filename=log_file_path)

    # Define a custom log format with date and time formatting
    log_format = "%(asctime)s - %(levelname)s - %(module)s - %(lineno)d - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    # Configure logging with the custom format and date/time format
    logging.basicConfig(
        format=log_format,
        datefmt=date_format,
        level=logging.DEBUG,
        filename=log_file_path,
    )


def set_seed(seed: int = 42, beckends=False) -> None:
    """Set seed for all packages

    Args:
        seed (int, optional): Seed number. Defaults to 42.
        beckends (bool, optional): If also set option for cudnn. Defaults to False.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if beckends:
        # When running on the CuDNN backend, two further options must be set
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set as {seed}")


IMG_EXTENSIONS = [".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".tif"]
IMG_EXTENSIONS += [x.upper() for x in IMG_EXTENSIONS]


def get_img_paths(path: Union[str, Path]) -> List[Path]:
    """Retrieve all images in a folder and subfolders.

    Args:
        path (Union[str, Path]): Folder in which search for images

    Raises:
        ValueError: Path does not exists.

    Returns:
        List[Path]: List of images (path)
    """
    if not isinstance(path, Path):
        path = Path(path)
    if not path.exists():
        logging.warning("Path does not exists: %s", path)
        raise ValueError("Folder does not exists")

    images = list(path.rglob("(" + "|".join(IMG_EXTENSIONS) + ")"))

    assert images, f"{path} has no valid image file"
    return images


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def log_grad_norm(model, accelerator, global_step):
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads = param.grad.detach().data
            grad_norm = (grads.norm(p=2) / grads.numel()).item()
            accelerator.log({"grad_norm/" + name: grad_norm}, step=global_step)


def my_import(names):
    if isinstance(names, str):
        names = [names]
    for name in names:
        try:
            components = name.split(".")
            mod = __import__(".".join(components[:-1]))
            for comp in components[1:]:
                mod = getattr(mod, comp)
            return mod
        except Exception:
            pass
    raise ImportError(f"Module not find: {names}")


class LambdaModule(torch.nn.Module):
    request_norm = False

    def __init__(self, func, **kwargs):
        super().__init__()
        self.func = partial(func, **kwargs)

    def forward(self, x, y=None):
        return self.func(x, y)


def safe_div(numer, denom, eps=1e-8):
    return numer / (denom + eps)


class Histogram_Matching(torch.nn.Module):
    def __init__(self, differentiable=False):
        super(Histogram_Matching, self).__init__()
        self.differentiable = differentiable

    def forward(self, dst: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if len(dst.shape) == 3:
            dst = dst.unsqueeze(0)
        if len(ref.shape) == 3:
            ref = ref.unsqueeze(0)

        B, C, H, W = dst.size()

        hist_dst = self.cal_hist(dst)
        hist_ref = self.cal_hist(ref)

        tables = self.cal_trans_batch(hist_dst, hist_ref)
        rst = dst.clone()
        for b in range(B):
            for c in range(C):
                rst[b, c] = tables[b * c, (dst[b, c] * 255).long()]
        rst /= 255.0
        return rst

    def cal_hist(self, img):
        B, C, H, W = img.size()
        if self.differentiable:
            hists = self.soft_histc_batch(
                img * 255, bins=256, min=0, max=256, sigma=3 * 25
            )
        else:
            hists = torch.stack(
                [
                    torch.histc(img[b, c] * 255, bins=256, min=0, max=255)
                    for b in range(B)
                    for c in range(C)
                ]
            )
        hists = hists.float()
        hists = torch.nn.functional.normalize(hists, p=1)
        bc, n = hists.size()
        triu = torch.ones(bc, n, n, device=hists.device).triu()
        hists = torch.bmm(hists[:, None, :], triu)[:, 0, :]
        return hists

    def soft_histc_batch(self, x, bins=256, min=0, max=256, sigma=3 * 25):
        B, C, H, W = x.size()
        x = x.view(B * C, -1)
        delta = float(max - min) / float(bins)
        centers = float(min) + delta * (
            torch.arange(bins, device=x.device, dtype=torch.bfloat16) + 0.5
        )
        x = torch.unsqueeze(x, 1)
        centers = centers[None, :, None]
        x = x - centers
        x = x.type(torch.bfloat16)
        x = torch.sigmoid(sigma * (x + delta / 2)) - torch.sigmoid(
            sigma * (x - delta / 2)
        )
        x = x.sum(dim=2)
        x = x.type(torch.float32)
        return x

    def cal_trans_batch(self, hist_dst, hist_ref):
        hist_dst = hist_dst[:, None, :].repeat(1, 256, 1)
        hist_ref = hist_ref[:, :, None].repeat(1, 1, 256)
        table = hist_dst - hist_ref
        table = torch.where(table >= 0, 1.0, 0.0)
        table = torch.sum(table, dim=1) - 1
        table = torch.clamp(table, min=0, max=255)
        return table


class NormalizeAndInv(torch.nn.Module):
    def __init__(self, mean=[0, 0, 0], std=[1, 1, 1]):
        super().__init__()
        self.mean = torch.as_tensor(mean).view(-1, 1, 1)
        self.std = torch.as_tensor(std).view(-1, 1, 1)
        self.un_mean = torch.as_tensor([-m / s for m, s in zip(mean, std)]).view(
            -1, 1, 1
        )
        self.un_std = torch.as_tensor([1 / s for s in std]).view(-1, 1, 1)

    def to(self, *args, **kwargs):
        self.mean = self.mean.to(*args, **kwargs)
        self.std = self.std.to(*args, **kwargs)
        self.un_mean, self.un_std = (
            self.un_mean.to(*args, **kwargs),
            self.un_std.to(*args, **kwargs),
        )
        return super().to(*args, **kwargs)

    def forward(self, x: torch.Tensor, inverse=False) -> torch.Tensor:
        if not inverse:
            mean, std = self.mean, self.std
        else:
            mean, std = self.un_mean, self.un_std

        dim = len(x.shape) - 3

        return x.sub(mean.repeat(x.size(dim) // mean.size(0), 1, 1)).div(
            std.repeat(x.size(dim) // std.size(0), 1, 1)
        )


class Laplacian(nn.Module):
    def __init__(self):
        super(Laplacian, self).__init__()
        self.kernel = torch.tensor(
            [[[0, 1, 0], [1, -4, 1], [0, 1, 0]]], dtype=torch.float32
        ).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs = x.size(0)
        return (
            torch.nn.functional.conv2d(x.reshape(-1, 1, *x.shape[-2:]), self.kernel)
            .var((-2, -1))
            .reshape(bs, -1)
        )


old_merge_environment_settings = requests.Session.merge_environment_settings


@contextlib.contextmanager
def no_ssl_verification():
    opened_adapters = set()

    def merge_environment_settings(self, url, proxies, stream, verify, cert):
        # Verification happens only once per connection so we need to close
        # all the opened adapters once we're done. Otherwise, the effects of
        # verify=False persist beyond the end of this context manager.
        opened_adapters.add(self.get_adapter(url))

        settings = old_merge_environment_settings(
            self, url, proxies, stream, verify, cert
        )
        settings["verify"] = False

        return settings

    requests.Session.merge_environment_settings = merge_environment_settings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InsecureRequestWarning)
            yield
    finally:
        requests.Session.merge_environment_settings = old_merge_environment_settings

        for adapter in opened_adapters:
            try:
                adapter.close()
            except:
                pass

