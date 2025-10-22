import importlib
import json
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from accelerate.logging import get_logger
from diffusers import (
    AutoencoderKL,
    AutoencoderTiny,
    ConfigMixin,
    ModelMixin,
)
from diffusers.configuration_utils import register_to_config
from safetensors import safe_open
from torch import nn
from torch.nn import Parameter
from transformers import AutoConfig, AutoModel, PretrainedConfig

from .utils import no_ssl_verification

unet_2d_blocks = importlib.import_module("diffusers.models.unets.unet_2d_blocks")

logger = get_logger(__name__, log_level="INFO")


class DiffusionBase:
    # @abc.abstractmethod
    # def state_dict() -> Dict[str, Any]:
    #     return

    def get_trainable_parameters() -> Iterator[Parameter]:
        raise NotImplementedError()

    @staticmethod
    def save_model_hook(models, weights, output_dir) -> None:
        raise NotImplementedError()

    def get_pipeline(self, scheduler=None):
        return None


class SimpleUNet2DModel(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(
        self,
        sample_size: Optional[Union[int, Tuple[int, int]]] = None,
        in_channels: int = 3,
        center_input_sample: bool = False,
        out_channels: int = 3,
        down_block_types: Tuple[str, ...] = (
            "DownBlock2D",
            "AttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types: Tuple[str, ...] = ("UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        block_out_channels: Tuple[int, ...] = (320, 640, 1280),
        layers_per_block: int = 2,
        mid_block_scale_factor: float = 1,
        downsample_padding: int = 1,
        downsample_type: str = "conv",
        upsample_type: str = "conv",
        dropout: float = 0.0,
        act_fn: str = "silu",
        attention_head_dim: Optional[int] = 8,
        norm_num_groups: int = 32,
        attn_norm_num_groups: Optional[int] = None,
        norm_eps: float = 1e-5,
        resnet_time_scale_shift: str = "default",
        add_attention: bool = True,
        **kwargs,
    ):
        super().__init__()

        self.sample_size = sample_size
        time_embed_dim = None  # block_out_channels[0] * 4

        # Check inputs
        if len(down_block_types) != len(up_block_types):
            raise ValueError(
                f"Must provide the same number of `down_block_types` as `up_block_types`. `down_block_types`: {down_block_types}. `up_block_types`: {up_block_types}."
            )

        if len(block_out_channels) != len(down_block_types):
            raise ValueError(
                f"Must provide the same number of `block_out_channels` as `down_block_types`. `block_out_channels`: {block_out_channels}. `down_block_types`: {down_block_types}."
            )

        # input
        self.conv_in = nn.Conv2d(
            in_channels, block_out_channels[0], kernel_size=3, padding=(1, 1)
        )

        self.down_blocks = nn.ModuleList([])
        self.mid_block = None
        self.up_blocks = nn.ModuleList([])

        # down
        output_channel = block_out_channels[0]
        for i, down_block_type in enumerate(down_block_types):
            input_channel = output_channel
            output_channel = block_out_channels[i]
            is_final_block = i == len(block_out_channels) - 1

            down_block = unet_2d_blocks.get_down_block(
                down_block_type,
                num_layers=layers_per_block,
                in_channels=input_channel,
                out_channels=output_channel,
                temb_channels=time_embed_dim,
                add_downsample=not is_final_block,
                resnet_eps=norm_eps,
                resnet_act_fn=act_fn,
                resnet_groups=norm_num_groups,
                attention_head_dim=attention_head_dim
                if attention_head_dim is not None
                else output_channel,
                downsample_padding=downsample_padding,
                resnet_time_scale_shift=resnet_time_scale_shift,
                downsample_type=downsample_type,
                dropout=dropout,
            )
            self.down_blocks.append(down_block)

        # mid
        self.mid_block = unet_2d_blocks.UNetMidBlock2D(
            in_channels=block_out_channels[-1],
            temb_channels=time_embed_dim,
            dropout=dropout,
            resnet_eps=norm_eps,
            resnet_act_fn=act_fn,
            output_scale_factor=mid_block_scale_factor,
            resnet_time_scale_shift=resnet_time_scale_shift,
            attention_head_dim=attention_head_dim
            if attention_head_dim is not None
            else block_out_channels[-1],
            resnet_groups=norm_num_groups,
            attn_groups=attn_norm_num_groups,
            add_attention=add_attention,
        )

        # up
        reversed_block_out_channels = list(reversed(block_out_channels))
        output_channel = reversed_block_out_channels[0]
        for i, up_block_type in enumerate(up_block_types):
            prev_output_channel = output_channel
            output_channel = reversed_block_out_channels[i]
            input_channel = reversed_block_out_channels[
                min(i + 1, len(block_out_channels) - 1)
            ]

            is_final_block = i == len(block_out_channels) - 1

            up_block = unet_2d_blocks.get_up_block(
                up_block_type,
                num_layers=layers_per_block + 1,
                in_channels=input_channel,
                out_channels=output_channel,
                prev_output_channel=prev_output_channel,
                temb_channels=time_embed_dim,
                add_upsample=not is_final_block,
                resnet_eps=norm_eps,
                resnet_act_fn=act_fn,
                resnet_groups=norm_num_groups,
                attention_head_dim=attention_head_dim
                if attention_head_dim is not None
                else output_channel,
                resnet_time_scale_shift=resnet_time_scale_shift,
                upsample_type=upsample_type,
                dropout=dropout,
            )
            self.up_blocks.append(up_block)
            prev_output_channel = output_channel

        # out
        num_groups_out = (
            norm_num_groups
            if norm_num_groups is not None
            else min(block_out_channels[0] // 4, 32)
        )
        self.conv_norm_out = nn.GroupNorm(
            num_channels=block_out_channels[0], num_groups=num_groups_out, eps=norm_eps
        )
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(
            block_out_channels[0], out_channels, kernel_size=3, padding=1
        )

    def forward(
        self,
        sample: torch.Tensor,
    ):
        if self.config.center_input_sample:
            sample = 2 * sample - 1.0

        skip_sample = sample
        sample = self.conv_in(sample)
        emb = None

        # 3. down
        down_block_res_samples = (sample,)
        for downsample_block in self.down_blocks:
            if hasattr(downsample_block, "skip_conv"):
                sample, res_samples, skip_sample = downsample_block(
                    hidden_states=sample, temb=emb, skip_sample=skip_sample
                )
            else:
                sample, res_samples = downsample_block(hidden_states=sample, temb=emb)

            down_block_res_samples += res_samples

        # 4. mid
        sample = self.mid_block(sample, emb)

        # 5. up
        skip_sample = None
        for upsample_block in self.up_blocks:
            res_samples = down_block_res_samples[-len(upsample_block.resnets) :]
            down_block_res_samples = down_block_res_samples[
                : -len(upsample_block.resnets)
            ]

            if hasattr(upsample_block, "skip_conv"):
                sample, skip_sample = upsample_block(
                    sample, res_samples, emb, skip_sample
                )
            else:
                sample = upsample_block(sample, res_samples, emb)

        # 6. post-process
        sample = self.conv_norm_out(sample)
        sample = self.conv_act(sample)
        sample = self.conv_out(sample)

        if skip_sample is not None:
            sample += skip_sample

        return sample


class VAEEDOFConfig(PretrainedConfig):
    model_type = "vae-edof"

    def __init__(
        self,
        n_images: int = 7,
        base_vae: Union[str, Path] = "madebyollin/taesd3",  # "ostris/vae-kl-f8-d16",
        is_tiny_vae: bool = True,
        unet_config: Union[str, Path] = "diffusion/unet2dtiny.json",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_images = n_images
        self.base_vae = base_vae
        self.is_tiny_vae = is_tiny_vae
        self.unet_config = unet_config


class VAEEDOF(ModelMixin):
    config_class = VAEEDOFConfig  # Link to the custom config class

    @property
    def num_images(self) -> int:
        return self.n_images

    def __init__(self, config: VAEEDOFConfig):
        super().__init__()
        self.fix_model_input = True
        self.config = config
        n_images = config.n_images
        base_vae = config.base_vae
        is_tiny_vae = config.is_tiny_vae
        unet_config = config.unet_config

        with (
            no_ssl_verification()
        ):  # TODO: Remove (Certificate signature problem in sede)
            kclass = AutoencoderTiny if is_tiny_vae else AutoencoderKL
            self.vae = kclass.from_pretrained(base_vae)

        self.vae.requires_grad_(False)

        if unet_config is not None:
            if not isinstance(unet_config, dict):
                with open(unet_config, "r") as f:
                    unet_config = json.load(f)

            unet_config["in_channels"] = n_images * self.vae.config.latent_channels
            unet_config["out_channels"] = self.vae.config.latent_channels

            self.unet = SimpleUNet2DModel(**unet_config)

    def get_trainable_parameters(self):
        return [param for param in self.parameters() if param.requires_grad]

    def save_pretrained(self, path):
        self.save_config(path)
        self.unet.save_pretrained(path / "unet")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        config = kwargs["config"]
        config.unet_config = None
        model = cls(config)
        model.unet = SimpleUNet2DModel.from_pretrained(
            pretrained_model_name_or_path, subfolder="unet"
        )
        return model

    def get_last_layer(self):
        return self.unet.conv_out

    @staticmethod
    def load_pretrained(path):
        path = Path(path)
        if path.is_dir():
            config = path / "config.json"
        else:
            config = path
            path = path.parent
        with open(config, "r") as f:
            model = VAEEDOF(**json.load(f))

        state_dict = {}
        with safe_open(
            path / "unet/diffusion_pytorch_model.safetensors", framework="pt", device=0
        ) as f:
            for k in f.keys():
                state_dict[k] = f.get_tensor(k)
        model.unet.load_state_dict(state_dict)

        return model

    def forward(self, x, y):
        assert x.size(1) / 3 == self.config.n_images, f"Shape is {x.shape}"
        B, N, _, _ = x.shape
        N = N // 3
        with torch.no_grad():
            x = x.reshape(-1, 3, *x.shape[-2:])
            if y is not None:
                x = torch.cat([x, y], 0)
            x = x * 2 - 1
            latents = self.vae.encode(x)
            if hasattr(latents, "latent_dist"):
                latents = latents.latent_dist.sample()
            else:
                latents = latents.latents

            latents = latents * self.vae.config.scaling_factor
            if y is not None:
                y = latents[-B:]
                latents = latents[:-B]

            latents = latents.reshape(B, -1, *latents.shape[-2:])
            # torch.cuda.empty_cache()

        pred = self.unet(latents)
        return (
            pred,
            F.mse_loss(pred.float(), y.float(), reduction="mean")
            if y is not None
            else None,
            y,
        )

    @torch.no_grad()
    def predict(self, x, **kwargs):
        assert x.min() >= 0 and x.max() <= 1
        # repeat_n = self.config.n_images - (x.size(1) // 3) % self.config.n_images
        # if repeat_n != 0:
        #     x = torch.cat(
        #         [x, x[:, :3].repeat(1, repeat_n, 1, 1)],
        #         dim=1,
        #     )

        n_steps = 0
        n_images = x.size(1) // 3
        # if n_images > self.config.n_images:
        while True:
            n_steps += 1
            n_images -= self.config.n_images
            if n_images <= 0:
                break
            n_images += 1

        for i in range(n_steps):
            inp = x[
                :, i * (self.config.n_images * 3) : (i + 1) * (self.config.n_images * 3)
            ]
            if inp.size(1) // 3 < self.config.n_images:
                repeat_n = self.config.n_images - inp.size(1) // 3
                inp = torch.cat(
                    [inp, x[:, : repeat_n * 3]],  # .repeat(1, repeat_n, 1, 1)],
                    dim=1,
                )
                if inp.size(1) // 3 < self.config.n_images:
                    repeat_n = self.config.n_images - inp.size(1) // 3
                    inp = torch.cat(
                        [inp, x[:, :3].repeat(1, repeat_n, 1, 1)],
                        dim=1,
                    )
            out = self.vae.decode(
                self(inp, None)[0] / self.vae.config.scaling_factor,
                return_dict=False,
            )[0]

            x = torch.cat([x, out], 1)

        return ((out + 1) / 2).clip(0, 1)


AutoConfig.register("vae-edof", VAEEDOFConfig)
AutoModel.register(VAEEDOFConfig, VAEEDOF)
