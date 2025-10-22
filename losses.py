from pathlib import Path
from types import FunctionType
from typing import Union

import kornia
import numpy as np
import torch
import torchmetrics  # type: ignore # noqa: F401
import yaml
from accelerate.logging import get_logger
from torch import nn
from torch.nn import functional as F

from utils.colors import rgb_to_lab
from utils.utils import LambdaModule, safe_div

logger = get_logger(__name__, log_level="WARNING")


def gather_fn(accelerator, batch_size: int) -> FunctionType:
    """Gathering function for accelerate"""

    def gather(loss):
        return accelerator.gather(loss.repeat(batch_size)).mean().item()

    return gather


def get_gen_loss_fn(
    y,
    yp,
    model,
    discriminator=None,
    accelerator=None,
    timm_model=None,
    timm_model_resolution=None,
    timm_model_normalization=None,
    gen_loss_upper=1e3,
) -> torch.Tensor:
    # perceptual loss. The high level feature mean squared error loss
    perceptual_loss = get_perceptual_loss(
        y,
        yp,
        timm_model,
        timm_model_resolution=timm_model_resolution,
        timm_model_normalization=timm_model_normalization,
    )
    # generator loss
    gen_loss = discriminator(yp).mean()
    last_dec_layer = accelerator.unwrap_model(model).get_last_layer().weight
    norm_grad_wrt_perceptual_loss = grad_layer_wrt_loss(
        perceptual_loss, last_dec_layer
    ).norm(p=2)
    norm_grad_wrt_gen_loss = grad_layer_wrt_loss(gen_loss, last_dec_layer).norm(p=2)

    adaptive_weight = safe_div(
        norm_grad_wrt_perceptual_loss, norm_grad_wrt_gen_loss
    ).clamp(max=1e4)

    return perceptual_loss, gen_loss_upper / (adaptive_weight * gen_loss)


def get_perceptual_loss(
    y, py, timm_model, timm_model_resolution, timm_model_normalization
):
    img_timm_model_input = timm_model_normalization(
        F.interpolate(y, timm_model_resolution)
    )
    py_timm_model_input = timm_model_normalization(
        F.interpolate(py, timm_model_resolution)
    )

    if y.shape[1] == 1:
        # handle grayscale for timm_model
        img_timm_model_input, py_timm_model_input = (
            t.repeat(1, 3, 1, 1) for t in (img_timm_model_input, py_timm_model_input)
        )

    img_timm_model_feats = timm_model(img_timm_model_input)
    recon_timm_model_feats = timm_model(py_timm_model_input)
    perceptual_loss = F.mse_loss(img_timm_model_feats[0], recon_timm_model_feats[0])
    for i in range(1, len(img_timm_model_feats)):
        perceptual_loss += F.mse_loss(
            img_timm_model_feats[i], recon_timm_model_feats[i]
        )
    perceptual_loss /= len(img_timm_model_feats)
    return perceptual_loss


def grad_layer_wrt_loss(loss, layer):
    return torch.autograd.grad(
        outputs=loss,
        inputs=layer,
        grad_outputs=torch.ones_like(loss),
        retain_graph=True,
    )[0].detach()


def gradient_penalty(images, output, weight=10):
    gradients = torch.autograd.grad(
        outputs=output,
        inputs=images,
        grad_outputs=torch.ones(output.size(), device=images.device),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    bsz = gradients.shape[0]
    gradients = torch.reshape(gradients, (bsz, -1))
    return weight * ((gradients.norm(2, dim=1) - 1) ** 2).mean()


def get_sobel_kernel(k=3):
    # get range
    range = np.linspace(-(k // 2), k // 2, k)
    # compute a grid the numerator and the axis-distances
    x, y = np.meshgrid(range, range)
    sobel_2D_numerator = x
    sobel_2D_denominator = x**2 + y**2
    sobel_2D_denominator[:, k // 2] = 1  # avoid division by zero
    sobel_2D = sobel_2D_numerator / sobel_2D_denominator
    return torch.from_numpy(sobel_2D).to(torch.float)


class LossWithNormalization(nn.Module):
    request_norm = True

    def __init__(self, **kwargs):
        super().__init__()
        if "norm_fn" in kwargs:
            self.norm_fn = kwargs["norm_fn"]
        else:
            logger.warning("No normalization function provided")
            self.norm_fn = lambda x: x

    def norm(self, x) -> torch.Tensor:
        return self.norm_fn(x, inverse=False)

    def un_norm(self, x) -> torch.Tensor:
        return self.norm_fn(x, inverse=True)


class SobelLoss(LossWithNormalization):
    def __init__(self, kernel_size=5, clip_value=(0, 1), loss=None, **kwargs):
        super().__init__(**kwargs)
        self.clip_value = clip_value if clip_value is not None else nn.L1Loss()
        self.kernel_size = kernel_size
        self.loss = loss
        self.sobel_2D = get_sobel_kernel(kernel_size).unsqueeze(0)
        self.sobel_2D = torch.stack([self.sobel_2D, self.sobel_2D.T])
        self.rgb_weights = torch.tensor([0.2989, 0.5870, 0.1140])

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        x, y = self.un_norm(x), self.un_norm(y)
        x = (
            torch.stack(
                (
                    self.rgb_weights * y.clip(*self.clip_value),
                    self.rgb_weights * x.clip(*self.clip_value),
                ),
                1,
            )
            .sum(-1)
            .permute(0, 2, 3, 1)
        )

        x = F.conv2d(x, self.sobel_2D, padding=self.kernel_size // 2)
        x = torch.mul(x, x).sum(x, dim=1, keepdim=True).sqrt()

        bs = x.size(0) // 2
        return self.loss(
            x[:bs],
            x[bs:],
            reduction="mean",
        )


class HFLoss(LossWithNormalization):
    def __init__(self, kernel_size=5, sigma=0.5, loss=None, **kwargs):
        super().__init__(**kwargs)
        self.loss = loss if loss is not None else nn.L1Loss()
        self.kernel_size = kernel_size
        # Create a 2D Gaussian kernel
        x, y = torch.meshgrid(
            torch.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1),
            torch.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1),
            indexing="ij",
        )
        self.mykernel = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
        self.mykernel /= self.mykernel.sum()
        self.mykernel = self.mykernel.expand(1, 3, -1, -1)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        x = torch.cat([y, x], 0)
        blurred = F.conv2d(x, self.mykernel, padding=self.kernel_size // 2)
        blurred = (blurred - x).abs()
        bs = x.size(0) // 2
        return self.loss(blurred[:bs], blurred[bs:])

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mykernel = self.mykernel.to(*args, **kwargs)
        return self


class LabLoss(LossWithNormalization):
    def __init__(self, clip_value=(0, 1), loss=None, **kwargs):
        super().__init__(**kwargs)
        self.clip_value = clip_value
        self.loss = loss if loss is not None else nn.L1Loss()

        self.norm_fn = kwargs["norm_fn"] if "norm_fn" in kwargs else None

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        x, y = self.un_norm(x), self.un_norm(y)

        x = rgb_to_lab(torch.cat([y, x], 0).clip(*self.clip_value))
        bs = x.size(0) // 2
        return self.loss(x[:bs], x[bs:])


class MS_SSIMLoss(LossWithNormalization):
    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(**kwargs)
        del kwargs["norm_fn"]
        self.criterion = kornia.losses.MS_SSIMLoss(*args, **kwargs)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        x, y = self.un_norm(x), self.un_norm(y)

        return self.criterion(x, y)


class TV_Loss(LossWithNormalization):
    def __init__(self, use_diff=False, **kwargs):
        super().__init__(**kwargs)
        self.use_diff = use_diff

    def tv(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute total variation loss.

        Inputs:
        - img: PyTorch Variable of shape (1, 3, H, W) holding an input image.

        Returns:
        - loss: PyTorch Variable holding a scalar giving the total variation loss
        for img weighted by tv_weight.
        """
        h_variance = x[..., 1:, :] - x[..., :-1, :]
        w_variance = x[..., :, 1:] - x[..., :, :-1]

        h_variance = h_variance.abs().mean([1, 2, 3])
        w_variance = w_variance.abs().mean([1, 2, 3])

        return h_variance + w_variance

    def forward(self, x, y):
        x = self.un_norm(x)
        x = self.tv(x * 255)
        if self.use_diff:
            y = self.un_norm(y)
            x = (x - self.tv(y * 255)).abs()
        return x.mean()


class HistogramLoss(LossWithNormalization):
    def __init__(self, bins=256, **kwargs):
        super(HistogramLoss, self).__init__(**kwargs)
        self.bins = bins

    def forward(self, x, y) -> torch.Tensor:
        x = (self.un_norm(x) * 255).to()
        y = self.un_norm(y) * 255


class LossList(nn.Module):
    def __init__(
        self, losses_config: Union[Path, dict], norm_fn=None, prev_name="loss/"
    ):
        super().__init__()
        if isinstance(losses_config, Path):
            with open(losses_config, "r", encoding="utf-8") as f:
                losses_config = yaml.safe_load(f)
        self.losses = losses_config
        self.prev_name = prev_name
        self.weights = {}
        if len(prev_name) != 0 and not self.prev_name.endswith("/"):
            self.prev_name = f"{self.prev_name}/"
        tmp = {}
        self.phases = {}
        for name, loss in self.losses.items():
            try:
                klass = eval(loss.pop("_class_name"))
                if isinstance(klass, FunctionType):

                    def fn(**kwargs):
                        return LambdaModule(klass, **kwargs)

                    klass = fn

            except Exception as e:
                logger.error(f"Error while loading loss {name}: {e}")
                logger.error("Only loss in losses.py, nn modules could be used")
            phases = loss.pop("phases", [])
            if isinstance(phases, str):
                phases = [phases]
            for phase in phases:
                if phase not in self.phases:
                    self.phases[phase] = []
                self.phases[phase].append(name)
            self.weights[name] = loss.pop("loss_weight", 1)
            if hasattr(klass, "request_norm") and klass.request_norm:
                loss["norm_fn"] = norm_fn
            tmp[name] = klass(**loss)
        self.losses = nn.ModuleDict(tmp)

    def __call__(self, x: torch.Tensor, y: torch.Tensor, gather=None, phase=None):
        tot_loss = 0
        logs = {}
        for name, loss in self.losses.items():
            if phase is not None and (
                phase in self.phases and name not in self.phases[phase]
            ):
                continue
            current = loss(x, y)
            tot_loss += current * self.weights[name]
            if gather is not None:
                logs[self.prev_name + name] = gather(current)
        return tot_loss, logs

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        for loss in self.losses.values():
            loss.to(*args, **kwargs)
        return self


class MeanStdLoss(LossWithNormalization):
    def __init__(self, **kwargs):
        super(MeanStdLoss, self).__init__(**kwargs)

    def forward(self, predicted, target):
        # Initialize total loss
        predicted = predicted.view(*predicted.shape[:2], -1)
        target = target.view(*predicted.shape[:2], -1)
        std_loss = ((predicted.std(-1) - target.std(-1)) ** 2).sum()
        mean_loss = ((predicted.mean(-1) - target.mean(-1)) ** 2).sum()

        return std_loss + mean_loss


def dice_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
    perform_softmax=False,
    is_one_hot: bool = True,
) -> torch.Tensor:
    r"""Criterion that computes Sørensen-Dice Coefficient loss.

    According to [1], we compute the Sørensen-Dice Coefficient as follows:

    .. math::

        \text{Dice}(x, class) = \frac{2 |X \cap Y|}{|X| + |Y|}

    Where:
       - :math:`X` expects to be the scores of each class.
       - :math:`Y` expects to be the one-hot tensor with the class labels.

    the loss, is finally computed as:

    .. math::

        \text{loss}(x, class) = 1 - \text{Dice}(x, class)

    Reference:
        [1] https://en.wikipedia.org/wiki/S%C3%B8rensen%E2%80%93Dice_coefficient

    Args:
        input: logits tensor with shape :math:`(N, C, H, W)` where C = number of classes.
        labels: labels tensor with shape :math:`(N, H, W)` where each value
          is :math:`0 ≤ targets[i] ≤ C−1`.
        eps: Scalar to enforce numerical stabiliy.

    Return:
        the computed loss.

    Example:
        >>> N = 5  # num_classes
        >>> input = torch.randn(1, N, 3, 5, requires_grad=True)
        >>> target = torch.empty(1, 3, 5, dtype=torch.long).random_(N)
        >>> output = dice_loss(input, target)
        >>> output.backward()
    """
    if not isinstance(input, torch.Tensor):
        raise TypeError(f"Input type is not a torch.Tensor. Got {type(input)}")

    if not len(input.shape) == 4:
        raise ValueError(f"Invalid input shape, we expect BxNxHxW. Got: {input.shape}")

    if not input.shape[-2:] == target.shape[-2:]:
        raise ValueError(
            f"input and target shapes must be the same. Got: {input.shape} and {target.shape}"
        )

    if not input.device == target.device:
        raise ValueError(
            f"input and target must be in the same device. Got: {input.device} and {target.device}"
        )

    # compute softmax over the classes axis
    if perform_softmax:
        input_soft: torch.Tensor = F.softmax(input, dim=1)
    else:
        input_soft = input

    # create the labels one hot tensor
    if not is_one_hot:
        target_one_hot: torch.Tensor = kornia.utils.one_hot(
            target, num_classes=input.shape[1], device=input.device, dtype=input.dtype
        )
    else:
        target_one_hot = target

    # compute the actual dice score
    dims = (1, 2, 3)
    intersection = torch.sum(input_soft * target_one_hot, dims)
    cardinality = torch.sum(input_soft + target_one_hot, dims)

    dice_score = 2.0 * intersection / (cardinality + eps)

    return torch.mean(-dice_score + 1.0)
