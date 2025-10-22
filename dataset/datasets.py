import json
import math
import random
import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from random import shuffle
from typing import Any, Callable, Dict, List, Tuple

import cv2
import kornia
from kornia.io import ImageLoadType
import kornia.morphology as kmorph
import numpy as np
import skimage
import torch
from torch import nn
from torchvision.io import ImageReadMode, decode_image
import webdataset as wds
import yaml
from kornia.color import rgb_to_grayscale
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as TF
import kornia

from utils.utils import Laplacian


def checkerboard(rows, cols, square_size, invert=True):
    board = np.zeros((rows // square_size, cols // square_size), dtype=int)

    board[::2, ::2] = 1
    board[1::2, 1::2] = 1

    if invert:
        board = 1 - board

    return cv2.resize(
        board.astype("float32"), (rows, cols), interpolation=cv2.INTER_NEAREST
    )


def blur_random_region(
    oimg: np.ndarray,
    omask=None,
    seed=None,
    sigmaX=(1, 15),
    sigmaY=(1, 15),
    threshold=(100, 170),
    kernel=(9, 9),
):
    """
    Apply a blur to a random regions of the image.

    Args:
        img (np.array): Original image.

    Returns:
        numpy.ndarray: Immagine modificata.
    """
    img = oimg.copy()
    height, width, _ = img.shape

    # create random noise image
    if seed is not None:
        rng = np.random.RandomState(seed).randint
    else:
        rng = np.random.randint
    noise = rng(0, 255, (height, width), np.uint8)
    if omask is None:
        omask = np.zeros_like(noise)

    omask = 1 - (omask > 0)

    if rng(512) / 512 < 0.1:
        mask = checkerboard(height, width, width // rng(2, min(16, width)))
        mask = omask * mask
    else:
        # blur the noise image to control the size
        blur = cv2.GaussianBlur(
            noise, (0, 0), sigmaX=15, sigmaY=15, borderType=cv2.BORDER_DEFAULT
        )

        # stretch the blurred image to full dynamic range
        stretch = skimage.exposure.rescale_intensity(
            blur, in_range="image", out_range=(0, 255)
        ).astype(np.uint8)

        # threshold stretched image to control the size
        thresh = cv2.threshold(stretch, rng(*threshold), 255, cv2.THRESH_BINARY)[1]
        # apply morphology open and close to smooth out and make 3 channels
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = mask * omask.astype(mask.dtype)
        mask = (
            cv2.GaussianBlur(
                mask, (0, 0), sigmaX=15, sigmaY=15, borderType=cv2.BORDER_DEFAULT
            )
            / 255
        )
    mask = cv2.merge([mask, mask, mask])

    bimg = cv2.GaussianBlur(
        img,
        (0, 0),
        sigmaX=rng(*sigmaX),
        sigmaY=rng(*sigmaY),
        borderType=cv2.BORDER_DEFAULT,
    )
    # add mask to input
    result1 = (img * (1 - mask) + bimg * (mask)).astype(np.uint8)

    return result1, mask[:, :, 0]


@dataclass(match_args=False)
class DConfig:
    path: Path = None
    shuffle: bool = False
    mean: List[float] = None
    std: List[float] = None
    tfms: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    blur_sort: bool = False
    glob: str = "*.*"
    klass: str = "EDOFDataset"
    synt_path: Path = None
    max_n: int = 7
    exclude_files: Path = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.path is not None:
            # raise ValueError("'path' field is mandatory for the dataset")
            if isinstance(self.path, list):
                self.path = [Path(p) for p in self.path]
            else:
                self.path = Path(self.path)
                if not self.path.exists():
                    raise ValueError(f"Path doesn't exists: {self.path}")

        if self.synt_path is not None:
            self.synt_path = Path(self.synt_path)
            if not self.synt_path.exists():
                raise ValueError(f"Path doesn't exists: {self.synt_path}")
        if self.exclude_files is not None:
            self.exclude_files = Path(self.exclude_files)
            if not self.exclude_files.exists():
                raise ValueError(f"Path doesn't exists: {self.exclude_files}")

        if self.mean is None:
            self.mean = [0.0] * 3
        elif isinstance(self.mean, (int, float)):
            self.mean = [self.mean] * 3

        if self.std is None:
            self.std = [1.0] * 3
        elif isinstance(self.std, (int, float)):
            self.std = [self.std] * 3

        new_transform = [] #torch.nn.ModuleList()
        for key in self.tfms:
            values = self.tfms[key]
            if values is None:
                values = {}
            if values.pop("is_kornia",False):
                lib = "kornia.augmentation"
                values["same_on_batch"] = values.get("same_on_batch",True)
            else:
                lib = "TF"

            new_transform.append(eval(f"{lib}.{key}(**{values})"))

        self.tfms = TF.Compose(new_transform)


        # Capture any additional attributes that are not defined in the dataclass
        self.meta.update(
            {
                k: v
                for k, v in self.__dict__.items()
                if k not in self.__class__.__annotations__
            }
        )


def get_datasets(dataset_config):
    with open(dataset_config, "r") as f:
        dataset_config = yaml.safe_load(f)

    train_config = DConfig(**dataset_config["train"])
    eval_config = DConfig(**dataset_config["eval"])

    return (
        eval(train_config.klass)(train_config, is_eval=False),
        eval(eval_config.klass)(eval_config, is_eval=True),
    )


class RandomShortestSizeV2(TF.RandomShortestSize):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _get_params(self, flat_inputs: List[Any]) -> Dict[str, Any]:
        orig_height, orig_width = TF._geometry.query_size(flat_inputs)
        min_o_size = min(orig_height, orig_width)

        if len(self.min_size) == 1:
            min_size = self.min_size[0]
            min_size = (
                torch.empty(1).uniform_(min_size, max(min_o_size, min_size)).int()
            )
        else:
            min_size = self.min_size[int(torch.randint(len(self.min_size), ()))]
        r = min_size / min_o_size
        if self.max_size is not None:
            r = min(r, self.max_size / max(orig_height, orig_width))

        new_width = int(orig_width * r)
        new_height = int(orig_height * r)

        return dict(size=(new_height, new_width))
    

class RandomShortestSizeKornia(nn.Module):
    def __init__(self, min_size,*args, **kwargs):
        super().__init__()
        self.min_size = min_size

    def forward(self,x):
        max_s = min(x.shape[-2:])
        max_s = random.randint(self.min_size, max(max_s,self.min_size))
        return kornia.geometry.transform.resize(x,max_s)

    
kornia.augmentation.RandomShortestSizeKornia = RandomShortestSizeKornia


TF.RandomShortestSizeV2 = RandomShortestSizeV2


class ConditionalResize(TF.Resize):
    """
    Resize transform but only if the input is smaller than the resize dims
    """

    @property
    def resize_height(self):
        return self.size if isinstance(self.size, int) else self.size[0]

    @property
    def resize_width(self):
        return self.size if isinstance(self.size, int) else self.size[1]

    def forward(self, img):
        """
        Args:
            img (PIL Image or Tensor): Image to be scaled.

        Returns:
            PIL Image or Tensor: Rescaled image.
        """
        r_h, r_w = self.resize_height, self.resize_width
        if isinstance(img, torch.Tensor):
            h, w = img.shape[1:]
        else:  # PIL Image
            w, h = img.size
        if w < r_w or h < r_h:
            return super().forward(img)
        else:
            return img


class EDOFDataset(Dataset):
    def __init__(self, dataset_config: DConfig, is_eval: bool = False):
        self.dataset_config = dataset_config
        self.is_eval = is_eval
        self.images = [
            x
            for x in self.dataset_config.path.rglob(dataset_config.glob)
            if x.is_file()
        ]
        self.to_tensor = TF.ToTensor()
        self.laplacian = Laplacian()

        self.end_tfms = TF.Compose(
            [
                TF.Normalize(self.dataset_config.mean, self.dataset_config.std),
            ]
        )

    def __len__(self):
        return len(self.images)

    def additional_parameters(self):
        return [
            "discriminator",
            "",
        ]

    def __getitem__(self, index):
        image = Image.open(self.images[index]).convert("RGB")
        image = np.array(self.dataset_config.tfms(image))

        blured_image1, mask = blur_random_region(
            image,
            None,
            seed=None
            if not self.is_eval
            else index + 10,  # index 0 is not good for eval
        )
        blured_image2, _ = blur_random_region(
            image, mask, None if not self.is_eval else (index + 8) ** 2
        )

        blured_image1 = torch.stack(
            [self.to_tensor(blured_image1), self.to_tensor(blured_image2)]
        )

        if self.dataset_config.blur_sort:
            sorting = (
                (-self.laplacian(rgb_to_grayscale(blured_image1).squeeze()))
                .argsort(0)
                .reshape(-1)
            )
        else:
            tmp = [0, 1]
            shuffle(tmp)
            sorting = torch.Tensor(tmp).to(int)

        blured_image1 = self.end_tfms(blured_image1)
        image = self.end_tfms(self.to_tensor(image))

        blured_image1 = blured_image1[sorting].reshape(-1, *blured_image1.shape[-2:])

        return blured_image1, image


class EDOFFolderDataset(Dataset):
    def __init__(self, dataset_config: DConfig, is_eval: bool = False):
        self.dataset_config = dataset_config
        self.is_eval = is_eval
        files = [
            x
            for x in self.dataset_config.path.rglob(dataset_config.glob)
            if x.is_file()
        ]
        self.folders = {}
        for file in files:
            key = file.parent.stem
            if key not in self.folders:
                self.folders[key] = {"files": []}
            if "GT" in file.stem:
                self.folders[key]["GT"] = file
            else:
                self.folders[key]["files"].append(file)

        self.folders = [self.folders[key] for key in self.folders if "GT" in self.folders[key]]

        # self.to_tensor = TF.ToTensor()

        self.end_tfms = TF.Compose(
            [
                TF.ToImage(),
                TF.ToDtype(torch.float32, scale=True),
                TF.Normalize(self.dataset_config.mean, self.dataset_config.std),
            ]
        )

    def __len__(self):
        return len(self.folders)

    def additional_parameters(self):
        return [
            "discriminator",
            "",
        ]

    def __getitem__(self, index):
        folder = self.folders[index]
        files = folder["files"]
        if not self.is_eval:
            shuffle(files)
        files.append(folder["GT"])
        images = self.end_tfms(
            self.dataset_config.tfms([Image.open(f).convert("RGB") for f in files])
        )

        return torch.cat(images[:-1], 0), images[-1]


class EDOFPatchesDataset(Dataset):
    def __init__(self, dataset_config: DConfig, is_eval: bool = False):
        self.dataset_config = dataset_config
        self.is_eval = is_eval
        self.files = [
            x
            for x in self.dataset_config.path.rglob(dataset_config.glob)
            if x.is_file()
        ]

        # self.to_tensor = TF.ToTensor()

        self.end_tfms = TF.Compose(
            [
                TF.ToImage(),
                TF.ToDtype(torch.float32, scale=True),
                TF.Normalize(self.dataset_config.mean, self.dataset_config.std),
            ]
        )

    def __len__(self):
        return len(self.files)

    def additional_parameters(self):
        return [
            "discriminator",
            "",
        ]

    def __getitem__(self, index):
        img = Image.open(self.files[index]).convert("RGB")
        w, h = img.size
        n = w // h
        images = self.end_tfms(
            self.dataset_config.tfms(
                [img.crop((i * h, 0, h * (i + 1), h)) for i in range(n)]
            )
        )
        y = images[-1]
        images = torch.stack(images[:-1], 0)
        return images[torch.randperm(images.shape[0])].reshape(
            -1, *images.shape[-2:]
        ), y

    @staticmethod
    def collate_fn(batch):
        x, y = [], []
        max_shape = max([b[0].shape[0] for b in batch])
        for b in batch:
            diff = max_shape - b[0].shape[0]

            x.append(b[0] if diff == 0 else torch.cat([b[0], b[0][0:diff]]))
            y.append(b[1])

        return torch.stack(x, 0), torch.stack(y, 0)


def resize_max_lenght(image, max_side):
    # Get the original dimensions of the image
    height, width = image.shape[:2]
    # Calculate the scaling factor
    if height > width:
        scale_factor = max_side / height
    else:
        scale_factor = max_side / width

    # Calculate new dimensions while maintaining aspect ratio
    new_width = int(width * scale_factor)
    new_height = int(height * scale_factor)

    # Resize the image
    return cv2.resize(image, (new_width, new_height))


def merge_images(img1, img2, mask, position=None, random_padding=10):
    """
    Merges two images using a mask.

    Args:
        img1: The first image (could have different shape than img2).
        img2: The second image that has the same shape as the mask.
        mask: A binary mask image that has the same shape as img2.

    Returns:
        merged_image: The image after merging img1 and img2 using the mask.
        mask: The mask that was used for merging.
    """

    # Ensure mask is binary
    if (mask > 1).any():
        mask /= 255
    mask = np.clip(mask, 0, 1)  # If mask has values other than 0 and 1

    H, W, _ = img1.shape

    H2, W2, _ = img2.shape

    if position == "random":
        position = (
            int(random.uniform(-H2 + random_padding, H - random_padding)),
            int(random.uniform(-W2 + random_padding, W - random_padding)),
        )
    elif position is None:
        position = (H // 2 - H2 // 2, W // 2 - W2 // 2)

    start = [max(x, 0) for x in position]
    end = [min(position[0] + H2, H), min(position[1] + W2, W)]

    # start = [max(x, 0) for x in (center[0] - H2 // 2, center[1] - W2 // 2)]
    # end = (min(center[0] + H2 // 2, H), min(center[1] + W2 // 2, W))
    NH, NW = [end[i] - start[i] for i in range(len(start))]
    start2 = [-min(x, 0) for x in position]
    end2 = [H2 + H - max(position[0] + H2, H), W2 + W - max(position[1] + W2, W)]
    # end2 = [-(x +1) for x in end2]

    # start2 = [max(x, 0) for x in (H2 // 2 - NH // 2, W2 // 2 - NW // 2)]
    # end2 = (min(H2 // 2 + NH // 2, H2), min(W2 // 2 + NW // 2, W2))

    if len(mask.shape) == 3 and mask.shape[2] != 1:
        mask = mask[:, :, 0]

    # Create the merged image by applying the mask
    merged_image = img1
    merged_image[start[0] : end[0], start[1] : end[1]] = (
        merged_image[start[0] : end[0], start[1] : end[1]]
        * (1 - mask[start2[0] : end2[0], start2[1] : end2[1], None])
        + img2[start2[0] : end2[0], start2[1] : end2[1]]
        * mask[start2[0] : end2[0], start2[1] : end2[1], None]
    )
    mask2 = np.zeros_like(merged_image)
    mask2[start[0] : end[0], start[1] : end[1]] = mask[
        start2[0] : end2[0], start2[1] : end2[1], None
    ]

    return merged_image.astype(np.uint8), mask2.astype(np.uint8)


class EDOFCombinedDataset(Dataset):
    def __init__(self, dataset_config: DConfig, is_eval: bool = False):
        self.dataset_config = dataset_config
        self.is_eval = is_eval

        toberm = set()
        if self.dataset_config.exclude_files is not None:
            with open(self.dataset_config.exclude_files) as f:
                toberm = set([Path(x).absolute() for x in json.load(f)])

        if not isinstance(self.dataset_config.path, list):
            self.dataset_config.path = [self.dataset_config.path]

        if self.dataset_config.meta.get("random_DOF", 0) != 0:
            if "objs_folder" not in self.dataset_config.meta:
                raise ValueError("If random_DOF != 0 you should define objs_folder")

            path = Path(self.dataset_config.meta["objs_folder"])
            self.objs = list(path.glob("*.*"))
            assert len(self.objs) != 0

        self.files = set()

        for path in self.dataset_config.path:
            self.files.update(
                (x.absolute(), 0)
                for x in (path.rglob(dataset_config.glob) if path is not None else [])
            )

        self.files = list(self.files.difference(toberm))

        synt = set(
            [
                (x.absolute(), 1)
                for x in (
                    self.dataset_config.synt_path.rglob(dataset_config.glob)
                    if self.dataset_config.synt_path is not None
                    else []
                )
            ]
        )

        synt = list(synt.difference(toberm))

        if self.dataset_config.meta.get("same_lenght", False):
            n = len(synt) - len(self.files)
            if self.dataset_config.meta.get("lower", False):
                if n < 0:
                    synt = synt + random.sample(synt, k=-n)
                else:
                    self.files = self.files + random.choices(self.files, k=n)
            else:
                if n > 0:
                    synt = random.choices(synt, k=len(self.files))
                else:
                    self.files = random.choices(self.files, k=len(synt))

        self.files = self.files + synt

        self.files.sort(key=lambda x: x[0].stem)

        self.to_tensor: Callable[..., torch.Tensor] = TF.Compose(
            [
                TF.ToImage(),
                TF.ToDtype(torch.float32, scale=True),
            ]
        )
        self.end_tfms = TF.Compose(
            [
                TF.Normalize(self.dataset_config.mean, self.dataset_config.std),
            ]
        )

    def __len__(self):
        return len(self.files)

    def additional_parameters(self):
        return [
            "discriminator",
            "",
        ]
        res = []
        max_side = max(images[0].size)
        foreground = random.choice(self.objs)
        foreground = np.array(Image.open(foreground))
        mask = foreground[:, :, -1:]
        foreground = foreground[:, :, :-1]

        second_max = random.uniform(max_side // 2, max_side * 4 // 5)
        foreground = resize_max_lenght(foreground, second_max)
        mask = resize_max_lenght(mask, second_max) / 255
        kernel = np.ones((5, 5), np.uint8)
        # mask = cv2.morphologyEx(mask.astype(float), cv2.MORPH_OPEN, kernel)
        mask = cv2.erode(mask, kernel, iterations=1)
        for background in images:
            background = np.array(background)
            combined_image, new_mask = merge_images(
                background, foreground, mask, position="random"
            )
            res.append(combined_image)
        res.insert(0, res[0])

        sigma_max = random.uniform(4, 15)
        kernel_size = math.ceil(sigma_max * 1.25)
        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel_size_half = kernel_size // 2
        if kernel_size_half % 2 == 0:
            kernel_size_half += 1
        kernel = np.ones((kernel_size_half,) * 2, np.uint8)
        blured_mask = cv2.morphologyEx(new_mask.astype(float), cv2.MORPH_OPEN, kernel)
        blured_mask = cv2.dilate(blured_mask, kernel, iterations=2)
        blured_mask = cv2.GaussianBlur(blured_mask, (kernel_size_half,) * 2, sigma_max)
        blured_image = cv2.GaussianBlur(res[0], (kernel_size, kernel_size), sigma_max)
        for i, img in enumerate(res):
            res[i] = Image.fromarray(
                merge_images(
                    img, blured_image, blured_mask if i != 0 else (1 - new_mask)
                )[0]
            )

        return res

    def __getitem__(self, index):
        img, type = self.files[index]
        img = decode_image(img, ImageReadMode.RGB)
        if type == 0:
            h,w = img.shape[-2:]
            n = w // h

            # images = [img.crop((i * h, 0, h * (i + 1), h)) for i in range(n)]
            idxs = list(range(n -1 ))
            if not self.is_eval:
                shuffle(idxs)
            images = torch.stack([img[:,:,i * h : h * (i + 1)] for i in idxs +[n -1]])
            # images = images[
            # torch.cat([torch.randperm(n_images-1),torch.full((1,),n_images-1)])
            # ]
            # if self.is_eval:
            #     random.seed(index)
            # val = random.random()
            # if val < self.dataset_config.meta.get("random_DOF", 0):
            #     images = self.add_obj(images[:-1]) + [images[-1]]

            images = self.to_tensor(self.dataset_config.tfms(images))

            y = images[-1]
            images = images[:-1]
        else:
            y = self.to_tensor(self.dataset_config.tfms(img.unsqueeze(0)))[0]
            images = torch.zeros((0, *y.shape))

        all_mask = None
        n_images = max(self.dataset_config.max_n - images.size(0), 0)
        for i in range(n_images):
            if type == 0:
                if self.is_eval:
                    cimage = index % self.dataset_config.max_n
                else:
                    cimage = torch.randint(0, images.size(0), (1,)).item()
                cimage = images[cimage]
            else:
                cimage = y.clone()
            tmp, mask = blur_random_regionv2(
                cimage, omask=None #all_mask if i + 1 == n_images else None
            )
            if all_mask is None:
                all_mask = mask == 1
            else:
                all_mask = torch.logical_or(all_mask, mask == 1)
            images = torch.cat((images, tmp.unsqueeze(0)), 0)

            # if not self.is_eval:
            #     images = images[torch.randperm(images.shape[0])]

        # lab_y = kornia.color.rgb_to_lab(y)
        # masks = torch.concat([
        #     color_distance(lab_y, kornia.color.rgb_to_lab(images[i])) for i in range(images.size(0))
        #     ],0)
        return self.end_tfms(images).reshape(-1, *images.shape[-2:]), self.end_tfms(y) #, masks

    @staticmethod
    def collate_fn(batch):
        x, y = [], []
        max_shape = max([b[0].shape[0] for b in batch])
        for b in batch:
            diff = max_shape - b[0].shape[0]

            x.append(b[0] if diff == 0 else torch.cat([b[0], b[0][0:diff]]))
            y.append(b[1])

        return torch.stack(x, 0), torch.stack(y, 0)


def create_checkerboard(rows, cols, square_size, invert=True):
    """
    Generate a checkerboard pattern in PyTorch.

    Args:
        rows (int): Number of rows in the final image.
        cols (int): Number of columns in the final image.
        square_size (int): Size of each square in the checkerboard pattern.
        invert (bool): Whether to invert the pattern (default is True).

    Returns:
        torch.Tensor: A tensor representing the checkerboard pattern with shape (rows, cols).
    """
    # Create a small checkerboard pattern (1s and 0s)
    board = torch.zeros((rows // square_size, cols // square_size), dtype=torch.float32)
    board[::2, ::2] = 1
    board[1::2, 1::2] = 1

    # Optionally invert the pattern
    if invert:
        board = 1 - board

    # Resize the board to the full size using nearest neighbor interpolation
    board = torch.nn.functional.interpolate(
        board.unsqueeze(0).unsqueeze(0), size=(rows, cols), mode="nearest"
    ).squeeze()

    return board


def get_elliptical_kernel(size):
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, steps=size[0]), torch.linspace(-1, 1, steps=size[1])
    )
    return ((x**2 + y**2) <= 1).float()


def smooth_mask(mask, kernel_shape=(9, 9)):
    kernel = get_elliptical_kernel(kernel_shape)
    mask = mask.unsqueeze(0).unsqueeze(0).to(torch.float16)
    mask = kmorph.opening(mask, kernel)
    return kmorph.closing(mask, kernel).squeeze()


def blur_random_regionv2(
    oimg: torch.Tensor,
    omask=None,
    seed=None,
    sigmaX=(10, 15),
    sigmaY=(10, 15),
    threshold=(100, 120),
    kernel_size=(0, 0),
    to_tensor=TF.Compose(
        [
            TF.ToImage(),
            TF.ToDtype(torch.float32, scale=True),
        ]
    ),
    max_angle=45,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply a blur to a random region of the image using PyTorch.

    Args:
        oimg (torch.Tensor): Original image of shape (C, H, W) with values [0, 255].
        omask (torch.Tensor, optional): Optional binary mask of shape (H, W). Which part can be masked.
        seed (int, optional): Random seed for reproducibility.
        sigmaX (tuple): Range of sigma values for Gaussian blur in the x-direction.
        sigmaY (tuple): Range of sigma values for Gaussian blur in the y-direction.
        threshold (tuple): Threshold range for binary mask creation.
        kernel_size (tuple): Size of the kernel for morphological operations.

    Returns:
        tuple: (Modified image with blur applied, binary mask used for blurring)
    """
    # Set the random generator for reproducibility
    gen = None
    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(seed)

    # Apply Gaussian blur to the original image based on the mask
    img: torch.Tensor = to_tensor(
        oimg
    )  # Convert to (C, H, W) format with values [0, 1]
    img = (img * 255).to(torch.uint8)
    bimg = (
        to_tensor(
            cv2.GaussianBlur(
                img.permute(1, 2, 0).numpy(),
                kernel_size,
                sigmaX=torch.randint(*sigmaX, (1,), generator=gen).item(),
                sigmaY=torch.randint(*sigmaY, (1,), generator=gen).item(),
                borderType=cv2.BORDER_DEFAULT,
            )
        )
        * 255
    )
    height, width = img.shape[1], img.shape[2]

    # Create random noise image
    noise = torch.randint(0, 256, (height, width), dtype=torch.uint8, generator=gen)
    mask_transform = TF.Compose(
        [
            TF.RandomAffine(
                degrees=(-max_angle, max_angle),
                translate=(0.05, 0.05),
            ),
            TF.RandomResizedCrop(noise.shape[-2:], scale=(0.5, 1)),
        ]
    )

    # Initialize mask
    if omask is None:
        omask = torch.ones_like(noise, dtype=torch.uint8)
    # Randomly decide whether to use a checkerboard mask
    if torch.rand(1, generator=gen).item() < 0.14:
        mask = create_checkerboard(
            height,
            width,
            width // torch.randint(2, min(16, width), (1,), generator=gen),
        )
    else:
        blur = cv2.GaussianBlur(
            noise.numpy(),
            kernel_size,
            sigmaX=15,
            sigmaY=15,
            borderType=cv2.BORDER_DEFAULT,
        )

        # stretch the blurred image to full dynamic range
        stretch = skimage.exposure.rescale_intensity(
            blur, in_range="image", out_range=(0, 255)
        ).astype(np.uint8)

        # threshold stretched image to control the size
        thresh = cv2.threshold(
            stretch,
            torch.randint(*threshold, (1,), generator=gen).item(),
            255,
            cv2.THRESH_BINARY,
        )[1]
        # apply morphology open and close to smooth out and make 3 channels
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = (
            cv2.GaussianBlur(
                mask, kernel_size, sigmaX=8, sigmaY=8, borderType=cv2.BORDER_DEFAULT
            )
            / 255
        )
        mask = torch.tensor(mask)
    mask = mask_transform(mask.unsqueeze(0)).squeeze(0)
    mask = torch.where(omask == 1, mask, 0)
    # Convert mask to 3 channels
    mask = mask.repeat(3, 1, 1).to(torch.float32)
    # Combine the images based on the mask
    result = (img * (1 - mask) + bimg * mask) / 255

    return result, (1 - mask[0])  # Returning the mask as a 2D array


class EDOFWDSDataset(torch.utils.data.IterableDataset):
    def __init__(self, dataset_config: DConfig, is_eval: bool = False):
        self.dataset_config = dataset_config
        self.url = self.dataset_config.path
        if not isinstance(self.url, list):
            self.url = [self.url]
        self.url = [str(u) for u in self.url]
        self.is_eval = is_eval

        if is_eval:
            raise NotImplementedError("Eval mode not implemented for EDOFWDSDataset")

        self.to_tensor: Callable[..., torch.Tensor] = TF.Compose(
            [
                TF.ToImage(),
                TF.ToDtype(torch.float32, scale=True),
            ]
        )
        self.end_tfms = TF.Compose(
            [
                TF.Normalize(self.dataset_config.mean, self.dataset_config.std),
            ]
        )

    def __iter__(self):
        return iter(
            wds.WebDataset(
                self.url, shardshuffle=not self.is_eval, empty_check=False, cache_size=1
            )
            .shuffle(1000)
            .decode("pil")
            .rename(image="input.jpg;input.png")
            .map_dict(image=self.preprocess)
            .to_tuple("image")
        )

    def additional_parameters(self):
        return [
            "discriminator",
            "",
        ]

    def preprocess(self, img):
        w, h = img.size
        n = w // h
        images = self.to_tensor(
            self.dataset_config.tfms(
                [img.crop((i * h, 0, h * (i + 1), h)) for i in range(n)]
            )
        )

        y = images[-1]
        images = torch.stack(images[:-1], 0)

        all_mask = None
        n_images = self.dataset_config.max_n - images.size(0)
        for i in range(n_images):
            cimage = torch.randint(0, images.size(0), (1,)).item()
            cimage = images[cimage]

            tmp, mask = blur_random_regionv2(
                cimage, omask=all_mask if i + 1 == n_images else None
            )
            if all_mask is None:
                all_mask = mask == 1
            else:
                all_mask = torch.logical_or(all_mask, mask == 1)
            images = torch.cat((images, tmp.unsqueeze(0)), 0)

        if not self.is_eval:
            images = images[torch.randperm(images.shape[0])]
        return images.reshape(-1, *images.shape[-2:]), y

    @staticmethod
    def collate_fn(batch):
        batch = batch[0]
        x, y = [], []
        max_shape = max([b[0].shape[0] for b in batch])
        for b in batch:
            diff = max_shape - b[0].shape[0]

            x.append(b[0] if diff == 0 else torch.cat([b[0], b[0][0:diff]]))
            y.append(b[1])

        return torch.stack(x, 0), torch.stack(y, 0)


async def load_data_async(images):
    return torch.stack([kornia.io.load_image(img, ImageLoadType.RGB32) for img in images["files"]])


async def load_image_async(image_path):
    return kornia.io.load_image(image_path, ImageLoadType.RGB32) 

async def fetch_images_async(image_paths):
    tasks = [load_image_async(image_path) for image_path in image_paths]
    images = await asyncio.gather(*tasks)

    stacked_images = torch.stack(images, dim=0)
    return stacked_images


class EDOFFolder2Dataset(Dataset):
    def __init__(self, dataset_config: DConfig, is_eval: bool = False):
        self.dataset_config = dataset_config
        self.is_eval = is_eval


        if not isinstance(self.dataset_config.path, list):
            self.dataset_config.path = [self.dataset_config.path]

        self.files = []
        for path in self.dataset_config.path:
            files = [
                x
                for x in path.rglob(dataset_config.glob)
                if x.is_file()
            ]
            folders = {}
            for file in files:
                key = file.parent.stem
                if key not in folders:
                    folders[key] = {"files": []}
                if "GT" in file.stem:
                    folders[key]["GT"] = file
                else:
                    folders[key]["files"].append(file)
                
            self.files.extend([folders[key] for key in folders if "GT" in folders[key]])

        self.to_tensor: Callable[..., torch.Tensor] = TF.Compose(
            [
                TF.ToImage(),
                TF.ToDtype(torch.float32, scale=True),
            ]
        )
        self.end_tfms = TF.Compose(
            [
                TF.Normalize(self.dataset_config.mean, self.dataset_config.std),
            ]
        )

    def __len__(self):
        return len(self.files)

    def additional_parameters(self):
        return [
            "discriminator",
            "",
        ]
    
    def __getitem__(self, index):
        imgs = self.files[index]
        imgs["files"].append(imgs["GT"])

        # imgs = asyncio.run(fetch_images_async(imgs["files"]))  
        # imgs = torch.stack([kornia.io.load_image(img, ImageLoadType.RGB32) for img in imgs["files"]])
        imgs = torch.stack([decode_image(img, ImageReadMode.RGB) for img in imgs["files"]])

        images = self.to_tensor(self.dataset_config.tfms(imgs))

        n_images = max(self.dataset_config.max_n - (images.size(0)-1), 0)
        for i in range(n_images):

            if self.is_eval:
                    cimage = index % self.dataset_config.max_n
            else:
                    cimage = torch.randint(0, images.size(0), (1,)).item()
            cimage = images[cimage]
            tmp, _ = blur_random_regionv2(
                cimage
            )

            images = torch.cat((images, tmp.unsqueeze(0)), 0)

        y = images[-1]
        images = images[:-1]
        if not self.is_eval:
            images = images[torch.randperm(images.shape[0])]

        # lab_y = kornia.color.rgb_to_lab(y)
        # masks = torch.concat([
        #     color_distance(lab_y, kornia.color.rgb_to_lab(images[i])) for i in range(images.size(0))
        #     ],0)
        return self.end_tfms(images).reshape(-1, *images.shape[-2:]), self.end_tfms(y)

    @staticmethod
    def collate_fn(batch):
        x, y = [], []
        max_shape = max([b[0].shape[0] for b in batch])
        for b in batch:
            diff = max_shape - b[0].shape[0]

            x.append(b[0] if diff == 0 else torch.cat([b[0], b[0][0:diff]]))
            y.append(b[1])

        return torch.stack(x, 0), torch.stack(y, 0)


class CameraShakeCropTransform(nn.Module):
    def __init__(self, min_size, max_translation=10, max_rotation=5, crop_size=(256, 256), p=0.5):
        """
        :param min_size: Minimum size for scaling the shortest side of the image.
        :param max_translation: Maximum translation (in pixels) for shake effect.
        :param max_rotation: Maximum rotation (in degrees) for shake effect.
        :param crop_size: Size of the crop (height, width).
        :param p: Probability of applying the transformation.
        """
        super().__init__()
        self.to_short = RandomShortestSizeKornia(min_size)
        self.max_translation = max_translation
        self.max_rotation = max_rotation
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        self.crop_size = crop_size
        self.p = p
    

    def __call__(self, images):
        """
        Apply scaling, random crop, and shaking to a batch of images. Last is GT
        
        :param images: List of PIL images
        :return: List of transformed PIL images
        """
        assert isinstance(images,torch.Tensor)
        images = self.to_short(images/ 256).float()
        translate_rnd = torch.zeros(images.size(0), 2)
        if random.random() < self.p:
            translate_rnd = translate_rnd.uniform_(-self.max_translation, self.max_translation)
            # the first and the GT are aligned
            translate_rnd[0].fill_(0)
            translate_rnd[-1].fill_(0)

        height, width = images.shape[-2:]
        # pad the width if needed
        center = torch.zeros((images.size(0),2))
        if width > self.crop_size[1]:
            tmp = max((width - self.crop_size[1]) // 2, 1)
            center[:,1] = torch.randint(-tmp,tmp, (1,))

        if height > self.crop_size[0]:
            tmp = max((height - self.crop_size[0]) // 2, 1)
            center[:,0] = torch.randint(-tmp,tmp, (1,))

        images = kornia.geometry.transform.translate(images, center + translate_rnd,padding_mode ="reflection")

        angle_rnd = torch.zeros(images.size(0))
        if random.random() < self.p:
            angle_rnd =angle_rnd.uniform_(-self.max_rotation, self.max_rotation)
            angle_rnd[0] = 0
            angle_rnd[-1] = 0

        images = kornia.geometry.transform.rotate(images, angle_rnd, center = None,padding_mode ="reflection")

        images = kornia.geometry.transform.center_crop(images, self.crop_size, padding_mode ="reflection")


        return images


kornia.augmentation.CameraShakeCropTransform = CameraShakeCropTransform
TF.CameraShakeCropTransform = CameraShakeCropTransform