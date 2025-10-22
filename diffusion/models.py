import importlib
import inspect
import itertools
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import PIL
import torch
import torch.nn.functional as F
from accelerate.logging import get_logger
from diffusers import (
    AutoencoderDC,
    AutoencoderKL,
    AutoencoderTiny,
    ConfigMixin,
    DDPMScheduler,
    DiffusionPipeline,
    ModelMixin,
    StableDiffusionMixin,
    UNet2DConditionModel,
)
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.configuration_utils import FrozenDict, register_to_config
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.loaders.ip_adapter import IPAdapterMixin
from diffusers.loaders.lora_pipeline import StableDiffusionLoraLoaderMixin
from diffusers.loaders.single_file import FromSingleFileMixin
from diffusers.pipelines.stable_diffusion.pipeline_output import (
    StableDiffusionPipelineOutput,
)
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img import (
    retrieve_latents,
    retrieve_timesteps,
)
from diffusers.pipelines.stable_diffusion.safety_checker import (
    StableDiffusionSafetyChecker,
)
from diffusers.schedulers.scheduling_utils import KarrasDiffusionSchedulers
from diffusers.utils.deprecation_utils import deprecate
from diffusers.utils.torch_utils import randn_tensor
from packaging import version
from safetensors import safe_open
from torch import nn
from torch.nn import Parameter
from transformers import CLIPImageProcessor, CLIPVisionModel

from diffusion.ip_adapter.resampler import Resampler
from utils.utils import no_ssl_verification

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


class DiffusionModel(ModelMixin, ConfigMixin, DiffusionBase):
    def get_pipeline(self, scheduler=None):
        if scheduler is not None:
            scheduler = scheduler.from_config(self.noise_scheduler.config)
        else:
            scheduler = self.noise_scheduler
        return StableDiffusionImg2ImgPipeline(
            vae=self.vae,
            unet=self.unet,
            scheduler=scheduler,
            feature_extractor=self.feature_extractor,
            image_proj_model=self.image_proj_model,
            padding_tokens=self.padding_tokens,
            image_encoder=self.image_encoder,
        )

    @register_to_config
    def __init__(
        self,
        n_images: int = 7,
        base_diffusion: Union[str, Path] = "segmind/tiny-sd",
        image_encoder_path: Union[str, Path] = "openai/clip-vit-base-patch32",
        image_proj_config={},
        image_size=224,
        i_drop_rate=0.05,
        max_tokens=77,
    ):
        super().__init__()
        self.n_images = n_images

        self.image_size = image_size

        self.i_drop_rate = i_drop_rate

        # Load scheduler, tokenizer and models.
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            base_diffusion, subfolder="scheduler"
        )

        self.feature_extractor = CLIPImageProcessor.from_pretrained(image_encoder_path)

        image_mean, image_std = (
            self.feature_extractor.image_mean,
            self.feature_extractor.image_std,
        )
        # if image_mean is None:
        #     image_mean = [0.48145466, 0.4578275, 0.40821073]
        # if image_std is None:
        #     image_std = [0.26862954, 0.26130258, 0.27577711]

        self.register_buffer("image_mean", torch.as_tensor(image_mean).view(-1, 1, 1))
        self.register_buffer("image_std", torch.as_tensor(image_std).view(-1, 1, 1))
        # self.tokenizer = CLIPTokenizer.from_pretrained(
        #     base_diffusion, subfolder="tokenizer"
        # )
        # self.text_encoder = CLIPTextModel.from_pretrained(
        #     base_diffusion, subfolder="text_encoder"
        # )

        with no_ssl_verification():
            self.vae = AutoencoderKL.from_pretrained(base_diffusion, subfolder="vae")
            self.unet = UNet2DConditionModel.from_pretrained(
                base_diffusion, subfolder="unet"
            )
            self.image_encoder = CLIPVisionModel.from_pretrained(image_encoder_path)

        # self.unet.set_default_attn_processor()
        # self.vae.set_default_attn_processor()

        max_seq_len = (
            (
                self.image_encoder.config.image_size
                / self.image_encoder.config.patch_size
            )
            ** 2
        ) + 1

        padding_tokens = image_proj_config.get("padding_tokens", 0)

        self.image_proj_model = Resampler(
            dim=self.unet.config.cross_attention_dim,
            depth=image_proj_config.get("depth", 4),
            dim_head=image_proj_config.get("dim_head", 64),
            heads=image_proj_config.get("heads", 12),
            num_queries=image_proj_config.get(
                "num_tokens", max_tokens - padding_tokens
            ),
            embedding_dim=self.image_encoder.config.hidden_size,
            output_dim=self.unet.config.cross_attention_dim,
            ff_mult=image_proj_config.get("ff_mult", 4),
            max_seq_len=max_seq_len,
            apply_pos_emb=image_proj_config.get("apply_pos_emb", True),
        )
        # freeze parameters of models to save more memory
        # self.unet.requires_grad_(False)
        self.vae.requires_grad_(False)
        # self.text_encoder.requires_grad_(False)
        self.image_encoder.requires_grad_(False)

        self.padding_tokens = nn.Parameter(
            torch.randn(1, padding_tokens, self.image_encoder.config.hidden_size)
        )

        self.cross_attn_layers = set()
        for name in self.unet.attn_processors.keys():
            cross_attention_dim = (
                None
                if name.endswith("attn1.processor")
                else self.unet.config.cross_attention_dim
            )
            if cross_attention_dim is not None:
                self.cross_attn_layers.add(name.split(".processor")[0])

        for name, param in self.unet.named_parameters():
            # If the parameter is not in the list, freeze it
            if name not in self.cross_attn_layers:
                param.requires_grad = False
            else:
                param.requires_grad = True

    def get_trainable_parameters(self):
        return [param for param in self.parameters() if param.requires_grad]

    def save_pretrained(self, path):
        raise NotImplementedError()

    def forward(self, x, y):
        assert x.size(1) / 3 == self.n_images
        B, N, _, _ = x.shape
        N = N // 3

        with torch.no_grad():
            latents = self.vae.encode(y).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor

        # Sample noise that we'll add to the latents
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0,
            self.noise_scheduler.num_train_timesteps,
            (bsz,),
            device=latents.device,
        )
        timesteps = timesteps.long()

        with torch.no_grad():
            x = x.reshape(-1, 3, *x.shape[-2:])
            # TODO: T2I?
            image_embeds = self.image_encoder(
                self.feature_extractor.preprocess(
                    x.to(torch.float), do_rescale=False, return_tensors="pt"
                ).pixel_values.to(x.device),
                output_hidden_states=True,
            ).hidden_states[-2]

            image_embeds = image_embeds.reshape(B, N, *image_embeds.shape[1:])

        # Add noise to the latents according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        tokens = self.image_proj_model(image_embeds)

        encoder_hidden_states = torch.cat(
            [self.padding_tokens.expand(tokens.size(0), -1, -1), tokens], dim=1
        )
        # Predict the noise residual
        noise_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states).sample
        return noise_pred, F.mse_loss(
            noise_pred.float(), noise.float(), reduction="mean"
        )


class StableDiffusionImg2ImgPipeline(
    DiffusionPipeline,
    StableDiffusionMixin,
    IPAdapterMixin,
    StableDiffusionLoraLoaderMixin,
    FromSingleFileMixin,
):
    model_cpu_offload_seq = "text_encoder->image_encoder->unet->vae"
    _optional_components = ["safety_checker", "feature_extractor", "image_encoder"]
    _exclude_from_cpu_offload = ["safety_checker"]
    _callback_tensor_inputs = ["latents", "prompt_embeds", "negative_prompt_embeds"]

    def __init__(
        self,
        vae: AutoencoderKL,
        unet: UNet2DConditionModel,
        scheduler: KarrasDiffusionSchedulers,
        feature_extractor: CLIPImageProcessor,
        image_proj_model: nn.Module,
        padding_tokens: torch.Tensor,
        image_encoder: CLIPVisionModel = None,
        safety_checker: StableDiffusionSafetyChecker = None,
        requires_safety_checker: bool = False,
    ):
        super().__init__()

        if (
            hasattr(scheduler.config, "steps_offset")
            and scheduler.config.steps_offset != 1
        ):
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} is outdated. `steps_offset`"
                f" should be set to 1 instead of {scheduler.config.steps_offset}. Please make sure "
                "to update the config accordingly as leaving `steps_offset` might led to incorrect results"
                " in future versions. If you have downloaded this checkpoint from the Hugging Face Hub,"
                " it would be very nice if you could open a Pull request for the `scheduler/scheduler_config.json`"
                " file"
            )
            deprecate(
                "steps_offset!=1", "1.0.0", deprecation_message, standard_warn=False
            )
            new_config = dict(scheduler.config)
            new_config["steps_offset"] = 1
            scheduler._internal_dict = FrozenDict(new_config)

        if (
            hasattr(scheduler.config, "clip_sample")
            and scheduler.config.clip_sample is True
        ):
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} has not set the configuration `clip_sample`."
                " `clip_sample` should be set to False in the configuration file. Please make sure to update the"
                " config accordingly as not setting `clip_sample` in the config might lead to incorrect results in"
                " future versions. If you have downloaded this checkpoint from the Hugging Face Hub, it would be very"
                " nice if you could open a Pull request for the `scheduler/scheduler_config.json` file"
            )
            deprecate(
                "clip_sample not set", "1.0.0", deprecation_message, standard_warn=False
            )
            new_config = dict(scheduler.config)
            new_config["clip_sample"] = False
            scheduler._internal_dict = FrozenDict(new_config)

        if safety_checker is None and requires_safety_checker:
            logger.warning(
                f"You have disabled the safety checker for {self.__class__} by passing `safety_checker=None`. Ensure"
                " that you abide to the conditions of the Stable Diffusion license and do not expose unfiltered"
                " results in services or applications open to the public. Both the diffusers team and Hugging Face"
                " strongly recommend to keep the safety filter enabled in all public facing circumstances, disabling"
                " it only for use-cases that involve analyzing network behavior or auditing its results. For more"
                " information, please have a look at https://github.com/huggingface/diffusers/pull/254 ."
            )

        if safety_checker is not None and feature_extractor is None:
            raise ValueError(
                "Make sure to define a feature extractor when loading {self.__class__} if you want to use the safety"
                " checker. If you do not want to use the safety checker, you can pass `'safety_checker=None'` instead."
            )

        is_unet_version_less_0_9_0 = hasattr(
            unet.config, "_diffusers_version"
        ) and version.parse(
            version.parse(unet.config._diffusers_version).base_version
        ) < version.parse("0.9.0.dev0")
        is_unet_sample_size_less_64 = (
            hasattr(unet.config, "sample_size") and unet.config.sample_size < 64
        )
        if is_unet_version_less_0_9_0 and is_unet_sample_size_less_64:
            deprecation_message = (
                "The configuration file of the unet has set the default `sample_size` to smaller than"
                " 64 which seems highly unlikely. If your checkpoint is a fine-tuned version of any of the"
                " following: \n- CompVis/stable-diffusion-v1-4 \n- CompVis/stable-diffusion-v1-3 \n-"
                " CompVis/stable-diffusion-v1-2 \n- CompVis/stable-diffusion-v1-1 \n- runwayml/stable-diffusion-v1-5"
                " \n- runwayml/stable-diffusion-inpainting \n you should change 'sample_size' to 64 in the"
                " configuration file. Please make sure to update the config accordingly as leaving `sample_size=32`"
                " in the config might lead to incorrect results in future versions. If you have downloaded this"
                " checkpoint from the Hugging Face Hub, it would be very nice if you could open a Pull request for"
                " the `unet/config.json` file"
            )
            deprecate(
                "sample_size<64", "1.0.0", deprecation_message, standard_warn=False
            )
            new_config = dict(unet.config)
            new_config["sample_size"] = 64
            unet._internal_dict = FrozenDict(new_config)

        self.register_modules(
            vae=vae,
            unet=unet,
            scheduler=scheduler,
            image_proj_model=image_proj_model,
            padding_tokens=padding_tokens,
            safety_checker=safety_checker,
            feature_extractor=feature_extractor,
            image_encoder=image_encoder,
        )
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self.register_to_config(requires_safety_checker=requires_safety_checker)

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.encode_image
    def encode_image(self, image, device, batch_size, n_images):
        dtype = next(self.image_encoder.parameters()).dtype

        # if not isinstance(image, torch.Tensor):
        image = self.feature_extractor(
            image.to(torch.float), return_tensors="pt", do_rescale=image.max() > 1
        ).pixel_values.to(image.dtype)

        image = image.to(device=device, dtype=dtype)
        image_enc_hidden_states = self.image_encoder(
            image, output_hidden_states=True
        ).hidden_states[-2]
        image_enc_hidden_states = image_enc_hidden_states
        uncond_image_enc_hidden_states = self.image_encoder(
            torch.zeros_like(image), output_hidden_states=True
        ).hidden_states[-2]
        return self.image_proj_model(
            image_enc_hidden_states.reshape(
                batch_size, n_images, *image_enc_hidden_states.shape[1:]
            )
        ), self.image_proj_model(
            uncond_image_enc_hidden_states.reshape(
                batch_size, n_images, *uncond_image_enc_hidden_states.shape[1:]
            )
        )

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.prepare_ip_adapter_image_embeds
    def prepare_ip_adapter_image_embeds(
        self,
        ip_adapter_image,
        ip_adapter_image_embeds,
        device,
        num_images_per_prompt,
        do_classifier_free_guidance,
    ):
        image_embeds = []
        if do_classifier_free_guidance:
            negative_image_embeds = []
        if ip_adapter_image_embeds is None:
            if not isinstance(ip_adapter_image, list):
                ip_adapter_image = [ip_adapter_image]

            if len(ip_adapter_image) != len(
                self.unet.encoder_hid_proj.image_projection_layers
            ):
                raise ValueError(
                    f"`ip_adapter_image` must have same length as the number of IP Adapters. Got {len(ip_adapter_image)} images and {len(self.unet.encoder_hid_proj.image_projection_layers)} IP Adapters."
                )

            for single_ip_adapter_image, image_proj_layer in zip(
                ip_adapter_image, self.unet.encoder_hid_proj.image_projection_layers
            ):
                raise NotImplementedError()
                # output_hidden_state = not isinstance(image_proj_layer, ImageProjection)
                # single_image_embeds, single_negative_image_embeds = self.encode_image(
                #     single_ip_adapter_image, device, 1, output_hidden_state
                # )

                # image_embeds.append(single_image_embeds[None, :])
                # if do_classifier_free_guidance:
                #     negative_image_embeds.append(single_negative_image_embeds[None, :])
        else:
            for single_image_embeds in ip_adapter_image_embeds:
                if do_classifier_free_guidance:
                    single_negative_image_embeds, single_image_embeds = (
                        single_image_embeds.chunk(2)
                    )
                    negative_image_embeds.append(single_negative_image_embeds)
                image_embeds.append(single_image_embeds)

        ip_adapter_image_embeds = []
        for i, single_image_embeds in enumerate(image_embeds):
            single_image_embeds = torch.cat(
                [single_image_embeds] * num_images_per_prompt, dim=0
            )
            if do_classifier_free_guidance:
                single_negative_image_embeds = torch.cat(
                    [negative_image_embeds[i]] * num_images_per_prompt, dim=0
                )
                single_image_embeds = torch.cat(
                    [single_negative_image_embeds, single_image_embeds], dim=0
                )

            single_image_embeds = single_image_embeds.to(device=device)
            ip_adapter_image_embeds.append(single_image_embeds)

        return ip_adapter_image_embeds

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.run_safety_checker
    def run_safety_checker(self, image, device, dtype):
        if self.safety_checker is None:
            has_nsfw_concept = None
        else:
            if torch.is_tensor(image):
                feature_extractor_input = self.image_processor.postprocess(
                    image, output_type="pil"
                )
            else:
                feature_extractor_input = self.image_processor.numpy_to_pil(image)
            safety_checker_input = self.feature_extractor(
                feature_extractor_input, return_tensors="pt"
            ).to(device)
            image, has_nsfw_concept = self.safety_checker(
                images=image, clip_input=safety_checker_input.pixel_values.to(dtype)
            )
        return image, has_nsfw_concept

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.decode_latents
    def decode_latents(self, latents):
        deprecation_message = "The decode_latents method is deprecated and will be removed in 1.0.0. Please use VaeImageProcessor.postprocess(...) instead"
        deprecate("decode_latents", "1.0.0", deprecation_message, standard_warn=False)

        latents = 1 / self.vae.config.scaling_factor * latents
        image = self.vae.decode(latents, return_dict=False)[0]
        image = (image / 2 + 0.5).clamp(0, 1)
        # we always cast to float32 as this does not cause significant overhead and is compatible with bfloat16
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()
        return image

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.prepare_extra_step_kwargs
    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://arxiv.org/abs/2010.02502
        # and should be between [0, 1]

        accepts_eta = "eta" in set(
            inspect.signature(self.scheduler.step).parameters.keys()
        )
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        accepts_generator = "generator" in set(
            inspect.signature(self.scheduler.step).parameters.keys()
        )
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    def get_timesteps(self, num_inference_steps, strength, device):
        # get the original timestep using init_timestep
        init_timestep = min(int(num_inference_steps * strength), num_inference_steps)

        t_start = max(num_inference_steps - init_timestep, 0)
        timesteps = self.scheduler.timesteps[t_start * self.scheduler.order :]
        if hasattr(self.scheduler, "set_begin_index"):
            self.scheduler.set_begin_index(t_start * self.scheduler.order)

        return timesteps, num_inference_steps - t_start

    def prepare_latents(
        self,
        image,
        timestep,
        batch_size,
        num_images_per_prompt,
        dtype,
        device,
        generator=None,
    ):
        if not isinstance(image, (torch.Tensor, PIL.Image.Image, list)):
            raise ValueError(
                f"`image` has to be of type `torch.Tensor`, `PIL.Image.Image` or list but is {type(image)}"
            )

        image = image.to(device=device, dtype=dtype)

        batch_size = batch_size * num_images_per_prompt

        if image.shape[1] == 4:
            init_latents = image

        else:
            if isinstance(generator, list) and len(generator) != batch_size:
                raise ValueError(
                    f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                    f" size of {batch_size}. Make sure the batch size matches the length of the generators."
                )

            elif isinstance(generator, list):
                if image.shape[0] < batch_size and batch_size % image.shape[0] == 0:
                    image = torch.cat([image] * (batch_size // image.shape[0]), dim=0)
                elif image.shape[0] < batch_size and batch_size % image.shape[0] != 0:
                    raise ValueError(
                        f"Cannot duplicate `image` of batch size {image.shape[0]} to effective batch_size {batch_size} "
                    )

                init_latents = [
                    retrieve_latents(
                        self.vae.encode(image[i : i + 1]), generator=generator[i]
                    )
                    for i in range(batch_size)
                ]
                init_latents = torch.cat(init_latents, dim=0)
            else:
                init_latents = retrieve_latents(
                    self.vae.encode(image), generator=generator
                )

            init_latents = self.vae.config.scaling_factor * init_latents

        if (
            batch_size > init_latents.shape[0]
            and batch_size % init_latents.shape[0] == 0
        ):
            # expand init_latents for batch_size
            deprecation_message = (
                f"You have passed {batch_size} text prompts (`prompt`), but only {init_latents.shape[0]} initial"
                " images (`image`). Initial images are now duplicating to match the number of text prompts. Note"
                " that this behavior is deprecated and will be removed in a version 1.0.0. Please make sure to update"
                " your script to pass as many initial images as text prompts to suppress this warning."
            )
            deprecate(
                "len(prompt) != len(image)",
                "1.0.0",
                deprecation_message,
                standard_warn=False,
            )
            additional_image_per_prompt = batch_size // init_latents.shape[0]
            init_latents = torch.cat(
                [init_latents] * additional_image_per_prompt, dim=0
            )
        elif (
            batch_size > init_latents.shape[0]
            and batch_size % init_latents.shape[0] != 0
        ):
            raise ValueError(
                f"Cannot duplicate `image` of batch size {init_latents.shape[0]} to {batch_size} text prompts."
            )
        else:
            init_latents = torch.cat([init_latents], dim=0)

        shape = init_latents.shape
        noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)

        # get latents
        init_latents = self.scheduler.add_noise(init_latents, noise, timestep)
        latents = init_latents

        return latents

    # Copied from diffusers.pipelines.latent_consistency_models.pipeline_latent_consistency_text2img.LatentConsistencyModelPipeline.get_guidance_scale_embedding
    def get_guidance_scale_embedding(
        self,
        w: torch.Tensor,
        embedding_dim: int = 512,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        See https://github.com/google-research/vdm/blob/dc27b98a554f65cdc654b800da5aa1846545d41b/model_vdm.py#L298

        Args:
            w (`torch.Tensor`):
                Generate embedding vectors with a specified guidance scale to subsequently enrich timestep embeddings.
            embedding_dim (`int`, *optional*, defaults to 512):
                Dimension of the embeddings to generate.
            dtype (`torch.dtype`, *optional*, defaults to `torch.float32`):
                Data type of the generated embeddings.

        Returns:
            `torch.Tensor`: Embedding vectors with shape `(len(w), embedding_dim)`.
        """
        assert len(w.shape) == 1
        w = w * 1000.0

        half_dim = embedding_dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=dtype) * -emb)
        emb = w.to(dtype)[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if embedding_dim % 2 == 1:  # zero pad
            emb = torch.nn.functional.pad(emb, (0, 1))
        assert emb.shape == (w.shape[0], embedding_dim)
        return emb

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def clip_skip(self):
        return self._clip_skip

    # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
    # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
    # corresponds to doing no classifier free guidance.
    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1 and self.unet.config.time_cond_proj_dim is None

    @property
    def cross_attention_kwargs(self):
        return self._cross_attention_kwargs

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def interrupt(self):
        return self._interrupt

    @torch.no_grad()
    def __call__(
        self,
        images: Union[List[List[Union[torch.Tensor, PIL.Image.Image]]], torch.Tensor],
        strength: float = 0.5,
        num_inference_steps: Optional[int] = 50,
        timesteps: List[int] = None,
        sigmas: List[float] = None,
        guidance_scale: Optional[float] = 1,
        num_images_per_prompt: Optional[int] = 1,
        eta: Optional[float] = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        ip_adapter_image: Optional[PipelineImageInput] = None,
        ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        clip_skip: int = None,
        callback_on_step_end: Optional[
            Union[
                Callable[[int, int, Dict], None],
                PipelineCallback,
                MultiPipelineCallbacks,
            ]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        **kwargs,
    ):
        r"""
        The call function to the pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide image generation. If not defined, you need to pass `prompt_embeds`.
            image (`torch.Tensor`, `PIL.Image.Image`, `np.ndarray`, `List[torch.Tensor]`, `List[PIL.Image.Image]`, or `List[np.ndarray]`):
                `Image`, numpy array or tensor representing an image batch to be used as the starting point. For both
                numpy array and pytorch tensor, the expected value range is between `[0, 1]` If it's a tensor or a list
                or tensors, the expected shape should be `(B, C, H, W)` or `(C, H, W)`. If it is a numpy array or a
                list of arrays, the expected shape should be `(B, H, W, C)` or `(H, W, C)` It can also accept image
                latents as `image`, but if passing latents directly it is not encoded again.
            strength (`float`, *optional*, defaults to 0.8):
                Indicates extent to transform the reference `image`. Must be between 0 and 1. `image` is used as a
                starting point and more noise is added the higher the `strength`. The number of denoising steps depends
                on the amount of noise initially added. When `strength` is 1, added noise is maximum and the denoising
                process runs for the full number of iterations specified in `num_inference_steps`. A value of 1
                essentially ignores `image`.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference. This parameter is modulated by `strength`.
            timesteps (`List[int]`, *optional*):
                Custom timesteps to use for the denoising process with schedulers which support a `timesteps` argument
                in their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is
                passed will be used. Must be in descending order.
            sigmas (`List[float]`, *optional*):
                Custom sigmas to use for the denoising process with schedulers which support a `sigmas` argument in
                their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is passed
                will be used.
            guidance_scale (`float`, *optional*, defaults to 7.5):
                A higher guidance scale value encourages the model to generate images closely linked to the text
                `prompt` at the expense of lower image quality. Guidance scale is enabled when `guidance_scale > 1`.
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide what to not include in image generation. If not defined, you need to
                pass `negative_prompt_embeds` instead. Ignored when not using guidance (`guidance_scale < 1`).
            num_images_per_prompt (`int`, *optional*, defaults to 1):
                The number of images to generate per prompt.
            eta (`float`, *optional*, defaults to 0.0):
                Corresponds to parameter eta (η) from the [DDIM](https://arxiv.org/abs/2010.02502) paper. Only applies
                to the [`~schedulers.DDIMScheduler`], and is ignored in other schedulers.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs (prompt weighting). If not
                provided, text embeddings are generated from the `prompt` input argument.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs (prompt weighting). If
                not provided, `negative_prompt_embeds` are generated from the `negative_prompt` input argument.
            ip_adapter_image: (`PipelineImageInput`, *optional*): Optional image input to work with IP Adapters.
            ip_adapter_image_embeds (`List[torch.Tensor]`, *optional*):
                Pre-generated image embeddings for IP-Adapter. It should be a list of length same as number of
                IP-adapters. Each element should be a tensor of shape `(batch_size, num_images, emb_dim)`. It should
                contain the negative image embedding if `do_classifier_free_guidance` is set to `True`. If not
                provided, embeddings are computed from the `ip_adapter_image` input argument.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] instead of a
                plain tuple.
            cross_attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the [`AttentionProcessor`] as defined in
                [`self.processor`](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            clip_skip (`int`, *optional*):
                Number of layers to be skipped from CLIP while computing the prompt embeddings. A value of 1 means that
                the output of the pre-final layer will be used for computing the prompt embeddings.
            callback_on_step_end (`Callable`, `PipelineCallback`, `MultiPipelineCallbacks`, *optional*):
                A function or a subclass of `PipelineCallback` or `MultiPipelineCallbacks` that is called at the end of
                each denoising step during the inference. with the following arguments: `callback_on_step_end(self:
                DiffusionPipeline, step: int, timestep: int, callback_kwargs: Dict)`. `callback_kwargs` will include a
                list of all tensors as specified by `callback_on_step_end_tensor_inputs`.
            callback_on_step_end_tensor_inputs (`List`, *optional*):
                The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
                will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
                `._callback_tensor_inputs` attribute of your pipeline class.
        Examples:

        Returns:
            [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] is returned,
                otherwise a `tuple` is returned where the first element is a list with the generated images and the
                second element is a list of `bool`s indicating whether the corresponding generated image contains
                "not-safe-for-work" (nsfw) content.
        """
        if num_images_per_prompt != 1:
            raise NotImplementedError()

        callback = kwargs.pop("callback", None)
        callback_steps = kwargs.pop("callback_steps", None)

        if callback is not None:
            deprecate(
                "callback",
                "1.0.0",
                "Passing `callback` as an input argument to `__call__` is deprecated, consider use `callback_on_step_end`",
            )
        if callback_steps is not None:
            deprecate(
                "callback_steps",
                "1.0.0",
                "Passing `callback_steps` as an input argument to `__call__` is deprecated, consider use `callback_on_step_end`",
            )

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        # 1. Check inputs. Raise error if not correct
        # self.check_inputs(
        #     prompt,
        #     strength,
        #     callback_steps,
        #     negative_prompt,
        #     prompt_embeds,
        #     negative_prompt_embeds,
        #     ip_adapter_image,
        #     ip_adapter_image_embeds,
        #     callback_on_step_end_tensor_inputs,
        # )

        self._guidance_scale = guidance_scale
        self._clip_skip = clip_skip
        self._cross_attention_kwargs = cross_attention_kwargs
        self._interrupt = False

        # 2. Define call parameters
        if isinstance(images, torch.Tensor):
            if len(images.shape) == 4:
                assert images.size(1) % 3 == 0
                images = images.reshape(images.size(0), -1, 3, *images.shape[-2:])
            assert len(images.shape) == 5
            batch_size = images.size(0)
            n_images = images.size(1)
            images = images.reshape(batch_size * n_images, *images.shape[-3:])
        else:
            batch_size = len(images)
            n_images = max([len(image) for image in images])
            images = list(itertools.chain(*images))

        device = self.unet.device

        # 3. Encode input prompt
        image_embeds, negative_image_embeds = self.encode_image(
            images,
            device,
            batch_size=batch_size,
            n_images=n_images,
        )
        if self.padding_tokens is not None:
            image_embeds = torch.cat(
                [self.padding_tokens.expand(batch_size, -1, -1), image_embeds], dim=1
            )
        # For classifier free guidance, we need to do two forward passes.
        # Here we concatenate the unconditional and text embeddings into a single batch
        # to avoid doing two forward passes
        prompt_embeds = image_embeds
        if self.do_classifier_free_guidance:
            # logger.warning(
            #     "You should use CFG to 1 for now"
            # )  # TODO: implement cfg guidance
            if self.padding_tokens is not None:
                negative_image_embeds = torch.cat(
                    [
                        self.padding_tokens.expand(batch_size, -1, -1),
                        negative_image_embeds,
                    ],
                    dim=1,
                )
            prompt_embeds = torch.cat([negative_image_embeds, image_embeds])

        # if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
        #     image_embeds = self.prepare_ip_adapter_image_embeds(
        #         ip_adapter_image,
        #         ip_adapter_image_embeds,
        #         device,
        #         batch_size * num_images_per_prompt,
        #         self.do_classifier_free_guidance,
        #     )

        # 4. Preprocess image
        image = self.image_processor.preprocess(
            [images[i * n_images] for i in range(batch_size)]
        )

        # 5. set timesteps
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler, num_inference_steps, device, timesteps, sigmas
        )
        timesteps, num_inference_steps = self.get_timesteps(
            num_inference_steps, strength, device
        )
        latent_timestep = timesteps[:1].repeat(batch_size * num_images_per_prompt)

        # 6. Prepare latent variables
        latents = self.prepare_latents(
            image,
            latent_timestep,
            batch_size,
            num_images_per_prompt,
            prompt_embeds.dtype,
            device,
            generator,
        )

        # 7. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # 7.1 Add image embeds for IP-Adapter
        added_cond_kwargs = (
            {"image_embeds": image_embeds}
            if ip_adapter_image is not None or ip_adapter_image_embeds is not None
            else None
        )

        # 7.2 Optionally get Guidance Scale Embedding
        timestep_cond = None
        if self.unet.config.time_cond_proj_dim is not None:
            guidance_scale_tensor = torch.tensor(self.guidance_scale - 1).repeat(
                batch_size * num_images_per_prompt
            )
            timestep_cond = self.get_guidance_scale_embedding(
                guidance_scale_tensor, embedding_dim=self.unet.config.time_cond_proj_dim
            ).to(device=device, dtype=latents.dtype)

        # 8. Denoising loop
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self._num_timesteps = len(timesteps)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                # expand the latents if we are doing classifier free guidance
                latent_model_input = (
                    torch.cat([latents] * 2)
                    if self.do_classifier_free_guidance
                    else latents
                )
                latent_model_input = self.scheduler.scale_model_input(
                    latent_model_input, t
                )

                # predict the noise residual
                noise_pred = self.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    timestep_cond=timestep_cond,
                    cross_attention_kwargs=self.cross_attention_kwargs,
                    added_cond_kwargs=added_cond_kwargs,
                    return_dict=False,
                )[0]

                # perform guidance
                if self.do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (
                        noise_pred_text - noise_pred_uncond
                    )

                # compute the previous noisy sample x_t -> x_t-1
                latents = self.scheduler.step(
                    noise_pred, t, latents, **extra_step_kwargs, return_dict=False
                )[0]

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop(
                        "negative_prompt_embeds", negative_prompt_embeds
                    )

                # call the callback, if provided
                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()
                    if callback is not None and i % callback_steps == 0:
                        step_idx = i // getattr(self.scheduler, "order", 1)
                        callback(step_idx, t, latents)

        if not output_type == "latent":
            image = self.vae.decode(
                latents / self.vae.config.scaling_factor,
                return_dict=False,
                generator=generator,
            )[0]
            image, has_nsfw_concept = self.run_safety_checker(
                image, device, prompt_embeds.dtype
            )
        else:
            image = latents
            has_nsfw_concept = None

        if has_nsfw_concept is None:
            do_denormalize = [True] * image.shape[0]
        else:
            do_denormalize = [not has_nsfw for has_nsfw in has_nsfw_concept]

        image = self.image_processor.postprocess(
            image, output_type=output_type, do_denormalize=do_denormalize
        )

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (image, has_nsfw_concept)

        return StableDiffusionPipelineOutput(
            images=image, nsfw_content_detected=has_nsfw_concept
        )


class AdapterBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_res_blocks: int,
        down: bool = False,
    ):
        super().__init__()

        self.downsample = None
        if down:
            self.downsample = nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=True)

        self.in_conv = None
        if in_channels != out_channels:
            self.in_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.resnets = nn.Sequential(
            *[AdapterResnetBlock(out_channels) for _ in range(num_res_blocks)],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample is not None:
            x = self.downsample(x)

        if self.in_conv is not None:
            x = self.in_conv(x)

        x = self.resnets(x)

        return x


class AdapterResnetBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.block2 = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.block1(x))
        h = self.block2(h)

        return h + x


class ControllerAdapter(nn.Module):
    def __init__(
        self,
        n_input: int,
        in_channels: int = 3,
        channels: List[int] = [320, 640, 1280, 1280],
        num_res_blocks: int = 2,
    ):
        super().__init__()

        channels.append(in_channels * n_input)

        self.body = nn.ModuleList(
            [
                *[
                    AdapterBlock(
                        channels[i - 1], channels[i], num_res_blocks, down=True
                    )
                    for i in range(len(channels))
                ],
            ]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = []
        x = x.reshape(x.size(0), -1, *x.shape[-2:])

        for block in self.body:
            x = block(x)
            features.append(x)

        return features


class DiffusionModel2(ModelMixin, ConfigMixin, DiffusionBase):
    def get_pipeline(self, scheduler=None):
        if scheduler is not None:
            scheduler = scheduler.from_config(self.noise_scheduler.config)
        else:
            scheduler = self.noise_scheduler
        return StableDiffusionImg2ImgPipeline(
            vae=self.vae,
            unet=self.unet,
            scheduler=scheduler,
            feature_extractor=self.feature_extractor,
            image_proj_model=self.image_proj_model,
            padding_tokens=self.padding_tokens,
            image_encoder=self.image_encoder,
        )

    @register_to_config
    def __init__(
        self,
        n_images: int = 7,
        base_diffusion: Union[str, Path] = "segmind/tiny-sd",
        image_encoder_path: Union[str, Path] = "openai/clip-vit-base-patch32",
        image_proj_config={},
        image_size=224,
        i_drop_rate=0.05,
        max_tokens=77,
        train_attn=False,
        controller_num_res_blocks=2,
        # init_text_bias= "High quality professional photo HD 4k 8k DSLR"
    ):
        super().__init__()

        # Update image_proj_config with default values if keys are missing
        default_config = {
            "padding_tokens": 0,
            "depth": 4,
            "dim_head": 64,
            "heads": 12,
            "num_tokens": max_tokens
            - image_proj_config.get(
                "padding_tokens", 0
            ),  # Uses padding_tokens value here
            "ff_mult": 4,
            "apply_pos_emb": True,
        }
        image_proj_config.update(
            {
                key: value
                for key, value in default_config.items()
                if key not in image_proj_config
            }
        )

        self.n_images = n_images

        self.image_size = image_size

        self.i_drop_rate = i_drop_rate

        # Load scheduler, tokenizer and models.
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            base_diffusion, subfolder="scheduler"
        )

        self.feature_extractor = CLIPImageProcessor.from_pretrained(image_encoder_path)

        image_mean, image_std = (
            self.feature_extractor.image_mean,
            self.feature_extractor.image_std,
        )
        # if image_mean is None:
        #     image_mean = [0.48145466, 0.4578275, 0.40821073]
        # if image_std is None:
        #     image_std = [0.26862954, 0.26130258, 0.27577711]

        self.register_buffer("image_mean", torch.as_tensor(image_mean).view(-1, 1, 1))
        self.register_buffer("image_std", torch.as_tensor(image_std).view(-1, 1, 1))
        # self.tokenizer = CLIPTokenizer.from_pretrained(
        #     base_diffusion, subfolder="tokenizer"
        # )
        # self.text_encoder = CLIPTextModel.from_pretrained(
        #     base_diffusion, subfolder="text_encoder"
        # )

        with no_ssl_verification():
            self.vae = AutoencoderKL.from_pretrained(base_diffusion, subfolder="vae")
            self.unet = UNet2DConditionModel.from_pretrained(
                base_diffusion, subfolder="unet"
            )
            self.image_encoder = CLIPVisionModel.from_pretrained(image_encoder_path)

        # self.unet.set_default_attn_processor()
        # self.vae.set_default_attn_processor()

        max_seq_len = (
            (
                self.image_encoder.config.image_size
                / self.image_encoder.config.patch_size
            )
            ** 2
        ) + 1

        padding_tokens = image_proj_config.get("padding_tokens", 0)

        self.image_proj_model = Resampler(
            dim=self.unet.config.cross_attention_dim,
            depth=image_proj_config["depth"],
            dim_head=image_proj_config["dim_head"],
            heads=image_proj_config["heads"],
            num_queries=image_proj_config["num_tokens"],
            embedding_dim=self.image_encoder.config.hidden_size,
            output_dim=self.unet.config.cross_attention_dim,
            ff_mult=image_proj_config["ff_mult"],
            max_seq_len=max_seq_len,
            apply_pos_emb=image_proj_config["apply_pos_emb"],
        )
        # freeze parameters of models to save more memory
        # self.unet.requires_grad_(False)
        self.vae.requires_grad_(False)
        # self.text_encoder.requires_grad_(False)
        self.image_encoder.requires_grad_(False)

        self.padding_tokens = nn.Parameter(
            torch.randn(1, padding_tokens, self.image_encoder.config.hidden_size)
        )

        self.vae_controller = ControllerAdapter(
            n_input=n_images,
            in_channels=3,  # self.vae.config.latent_channels,
            channels=self.unet.config.block_out_channels,
            num_res_blocks=controller_num_res_blocks,
        )

        if train_attn:
            self.cross_attn_layers = set()
            for name in self.unet.attn_processors.keys():
                cross_attention_dim = (
                    None
                    if name.endswith("attn1.processor")
                    else self.unet.config.cross_attention_dim
                )
                if cross_attention_dim is not None:
                    self.cross_attn_layers.add(name.split(".processor")[0])

            for name, param in self.unet.named_parameters():
                # If the parameter is not in the list, freeze it
                if name not in self.cross_attn_layers:
                    param.requires_grad = False
                else:
                    param.requires_grad = True

    def get_trainable_parameters(self):
        return [param for param in self.parameters() if param.requires_grad]

    def save_pretrained(self, path):
        raise NotImplementedError()

    def forward(self, x, y):
        assert x.size(1) / 3 == self.n_images
        B, N, _, _ = x.shape
        N = N // 3
        with torch.no_grad():
            x = x.reshape(-1, 3, *x.shape[-2:])
            image_embeds = self.image_encoder(
                self.feature_extractor.preprocess(
                    x.to(torch.float), do_rescale=False, return_tensors="pt"
                ).pixel_values.to(x.device),
                output_hidden_states=True,
            ).hidden_states[-2]
            image_embeds = image_embeds.reshape(B, N, *image_embeds.shape[1:])

            latents = self.vae.encode(y).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
            controller_state = (
                self.vae.encode(x).latent_dist.sample() * self.vae.config.scaling_factor
            ).reshape(B, -1, *latents.shape[-2:])
            torch.cuda.empty_cache()

        controller_state = self.vae_controller(controller_state)

        # Sample noise that we'll add to the latents
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0,
            self.noise_scheduler.num_train_timesteps,
            (bsz,),
            device=latents.device,
        )
        timesteps = timesteps.long()

        # Add noise to the latents according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        tokens = self.image_proj_model(image_embeds)

        encoder_hidden_states = torch.cat(
            [self.padding_tokens.expand(tokens.size(0), -1, -1), tokens], dim=1
        )
        # Predict the noise residual
        noise_pred = self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states,
            down_intrablock_additional_residuals=controller_state,
        ).sample
        return noise_pred, F.mse_loss(
            noise_pred.float(), noise.float(), reduction="mean"
        )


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


class VAEEDOF(ModelMixin, ConfigMixin, DiffusionBase):
    @property
    def num_images(self) -> int:
        return self.n_images

    @register_to_config
    def __init__(
        self,
        n_images: int = 7,
        base_vae: Union[
            str, Path
        ] = "models/taesd3",  # "models/taesd3" "ostris/vae-kl-f8-d16",
        is_dc_ae: bool = False,
        is_tiny_vae: bool = True,
        unet_config: Union[str, Path] = "diffusion/unet2dtiny.json",
        **kwargs,
    ):
        super().__init__()
        self.fix_model_input = True

        with (
            no_ssl_verification()
        ):  # TODO: Remove (Certificate signature problem in sede)
            if is_dc_ae:
                kclass = AutoencoderDC
            elif is_tiny_vae:
                kclass = AutoencoderTiny
            else:
                kclass = AutoencoderKL
            self.vae = kclass.from_pretrained(base_vae)

        self.vae.requires_grad_(False)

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

    def from_pretrained(self, path):
        load_model = SimpleUNet2DModel.from_pretrained(path, subfolder="unet")
        self.unet.register_to_config(**load_model.config)
        self.unet.load_state_dict(load_model.state_dict())
        del load_model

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
        assert x.size(1) / 3 == self.config.n_images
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
        if x.size(1) < self.config.n_images * 3:
            x = torch.cat(
                [x, x[:, :3].repeat(1, (self.config.n_images) - x.size(1) // 3, 1, 1)],
                dim=1,
            )

        out = self.vae.decode(
            self(x, None)[0] / self.vae.config.scaling_factor,
            return_dict=False,
        )[0]

        return ((out + 1) / 2).clip(0, 1)