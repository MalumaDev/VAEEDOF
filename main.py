import json
import logging
import math
import os
import shutil
import tempfile
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path, PosixPath

import accelerate
import click
import kornia
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from accelerate import Accelerator, ProfileKwargs
from accelerate.logging import get_logger
from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from diffusers.utils import is_wandb_available
from packaging import version
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid
from tqdm import tqdm

from dataset.datasets import get_datasets
from diffusion.models import DiffusionBase
from discriminator import Discriminator
from losses import gradient_penalty
from utils.utils import my_import, no_ssl_verification, option_callback

IS_DEBUG = os.environ.get("IS_DEBUG", "false").lower() == "true"
if is_wandb_available():
    # disable_proxy()
    import wandb  # noqa: F401


if IS_DEBUG:
    torch.autograd.set_detect_anomaly(True)
# # Will error if the minimal version of diffusers is not installed. Remove at your own risks.
# check_min_version("0.31.0.dev0")

logging.basicConfig(level=logging.INFO)
logger = get_logger(__name__, log_level="INFO")

torch.backends.cuda.matmul.allow_tf32 = True


def path_representer(dumper, data):
    return dumper.represent_scalar("tag:yaml.org,2002:str", str(data))


yaml.add_representer(PosixPath, path_representer)


assert version.parse(accelerate.__version__) >= version.parse("0.16.0")


@click.command()
@click.option(
    "--config",
    default="configs/VAEEDOF.yaml",
    help="Default values in file",
    callback=option_callback,
)
@click.option("--batch_size", "-b", default=4, type=int, help="Batch size")
@click.option(
    "--valid_batch_size", "-b", default=None, type=int, help="Valid Batch size"
)
@click.option("--workers", "-w", default=1, type=int, help="Number of workers")
@click.option("--seed", default=8, type=int, help="Seed for reproducibility")
@click.option(
    "--gradient_accumulation_steps",
    default=1,
    type=int,
    help="Number of updates steps to accumulate before performing a backward/update pass.",
)
@click.option(
    "--mixed_precision",
    default="no",
    type=click.Choice(["no", "fp16", "bf16"], case_sensitive=False),
    help=(
        "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
    ),
)
@click.option(
    "--report_to",
    type=click.Choice(["tensorboard", "wandb", "comet_ml", "all", None]),
    default="tensorboard",
    help=(
        'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
        ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
    ),
)
@click.option(
    "--model_config",
    default="models",
    type=click.Path(exists=True, writable=False, path_type=Path),
)
@click.option("--use_ema", is_flag=True, type=bool, help="Whether to use EMA model.")
@click.option(
    "--learning_rate",
    type=float,
    default=1e-4,
    help="Initial learning rate (after the potential warmup period) to use.",
)
@click.option(
    "--scale_lr",
    is_flag=True,
    default=False,
    help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
)
@click.option(
    "--lr_scheduler",
    type=str,
    default="constant",
    help=(
        'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
        ' "constant", "constant_with_warmup"]'
    ),
)
@click.option(
    "--lr_warmup_steps",
    type=int,
    default=500,
    help="Number of steps for the warmup in the lr scheduler.",
)
@click.option(
    "--use_8bit_adam",
    is_flag=True,
    help="Whether or not to use 8-bit Adam from bitsandbytes.",
)
@click.option(
    "--adam_beta1",
    type=float,
    default=0.9,
    help="The beta1 parameter for the Adam optimizer.",
)
@click.option(
    "--adam_beta2",
    type=float,
    default=0.999,
    help="The beta2 parameter for the Adam optimizer.",
)
@click.option(
    "--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use."
)
@click.option(
    "--adam_epsilon",
    type=float,
    default=1e-08,
    help="Epsilon value for the Adam optimizer",
)
@click.option("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
@click.option(
    "--dataset_config",
    default="./dataset/datasets.config",
    type=click.Path(exists=True, path_type=Path, dir_okay=False),
)
@click.option("--num_train_epochs", type=int, default=100)
@click.option(
    "--max_train_steps",
    type=int,
    default=None,
    help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
)
@click.option(
    "--log_steps",
    type=int,
    default=50,
    help=("Print logs every X steps."),
)
@click.option(
    "--checkpoints_total_limit",
    type=int,
    default=None,
    help=("Max number of checkpoints to store."),
)
@click.option(
    "--checkpointing_steps",
    type=int,
    default=500,
    help=(
        "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
        " training using `--resume_from_checkpoint`."
    ),
)
@click.option(
    "--validation_steps",
    type=int,
    default=100,
    help=(
        "Run validation every X steps. Validation consists of running reconstruction on images in"
        " `validation_dataset` and logging the reconstructed images."
    ),
)
@click.option(
    "--resume_from_checkpoint",
    type=str,
    default=None,
    help=(
        "Whether training should be resumed from a previous checkpoint. Use a path saved by"
        ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
    ),
)
@click.option(
    "--output_dir",
    default="./outputs",
    type=click.Path(
        exists=False,
        path_type=Path,
        file_okay=False,
    ),
)
@click.option(
    "--project_name",
    default="default",
    type=str,
    help="Name of the project to be created in Weights and Biases.",
)
@click.option(
    "--restart",
    is_flag=True,
    help="Whether or not restart the training when checkpoint is loaded",
)
@click.option(
    "--use_profiler",
    is_flag=True,
    help="Whether or not use profiler",
)
@click.option(
    "--discriminator_config_name_or_path",
    default=None,
    type=click.Path(exists=True, writable=False, path_type=Path),
    help="The config of the discriminator model to train, leave as None to use standard Vq model configuration.",
)
@click.option(
    "--use_ssim",
    is_flag=True,
    help="Whether or not use ssim for latents",
)
@click.option(
    "--discr_learning_rate",
    type=float,
    default=1e-4,
    help="Initial learning rate (after the potential warmup period) to use.",
)
@click.option(
    "--discr_lr_scheduler",
    type=str,
    default="constant",
    help=(
        'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
        ' "constant", "constant_with_warmup"]'
    ),
)
@click.option(
    "--use_compile",
    is_flag=True,
    help="Whether or not use ssim for latents",
)
@click.option(
    "--discr_pretrain_steps",
    type=int,
    default=0,
    help="How many steps pretrain the discriminator",
)
@click.option(
    "--pretrained_weights",
    type=str,
    default=None,
    help="Whether model should initialized from pretrained",
)
def main(
    config: Path,
    batch_size: int,
    valid_batch_size: int,
    workers: int,
    seed: int,
    gradient_accumulation_steps: int,
    mixed_precision: str,
    report_to: str,
    model_config: Path,
    use_ema: bool,
    learning_rate: float,
    scale_lr: bool,
    lr_scheduler: str,
    lr_warmup_steps: int,
    use_8bit_adam: bool,
    adam_beta1: float,
    adam_beta2: float,
    adam_weight_decay: float,
    adam_epsilon: float,
    max_grad_norm: float,
    dataset_config: Path,
    num_train_epochs: int,
    max_train_steps: int,
    log_steps: int,
    checkpoints_total_limit: int,
    checkpointing_steps: int,
    validation_steps: int,
    resume_from_checkpoint: str,
    output_dir: Path,
    project_name: str,
    restart: bool,
    use_profiler: bool,
    discriminator_config_name_or_path: str,
    use_ssim: bool,
    discr_learning_rate: float,
    discr_lr_scheduler: str,
    use_compile: bool,
    discr_pretrain_steps: int,
    pretrained_weights: str,
):
    if IS_DEBUG:
        output_dir = tempfile.TemporaryDirectory().name
    # Replace with the actual logic
    name = f"{config.stem}_" if isinstance(config, Path) else ""
    name = f"{name}{datetime.today().strftime('%Y%m%d%H%M')}"
    output_dir = Path(output_dir) / name
    save_files = set()

    accelerator_project_config = ProjectConfiguration(project_dir=output_dir)

    # Setting accelerate
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=mixed_precision,
        log_with=report_to if not IS_DEBUG else None,
        project_config=accelerator_project_config,
        kwargs_handlers=[
            ProfileKwargs(activities=["cpu", "cuda"], output_trace_dir="trace"),
            # DistributedDataParallelKwargs(find_unused_parameters=True),
        ],
    )

    if accelerator.distributed_type == DistributedType.DEEPSPEED:
        accelerator.state.deepspeed_plugin.deepspeed_config[
            "train_micro_batch_size_per_gpu"
        ] = batch_size

    dtype = torch.float
    if accelerator.mixed_precision == "fp16":
        dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        dtype = torch.bfloat16

    #####################################
    # SETUP LOGGING, SEED and CONFIG    #
    #####################################

    if accelerator.is_main_process:
        tracker_config = click.get_current_context().params
        tracker_config["saved_output"] = str(output_dir)
        tracker_config["saved_name"] = output_dir.stem
        for key in tracker_config:
            if isinstance(tracker_config[key], (bool, int, float, str, torch.Tensor)):
                continue
            else:
                tracker_config[key] = str(tracker_config[key])
        accelerator.init_trackers(
            output_dir.stem if project_name is None else project_name,
            tracker_config,
            init_kwargs={"wandb": {"save_code": False}},
        )

    # If passed along, set the training seed now.
    if seed is not None:
        set_seed(seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)

    save_files.add(model_config)
    with open(model_config, "r") as f:
        model_config = json.load(f)

    klass: DiffusionBase = my_import("diffusion.models." + model_config["_class_name"])
    model: DiffusionBase = klass.from_config(model_config)
    if pretrained_weights is not None:
        pretrained_weights = Path(pretrained_weights)
        model.from_pretrained(pretrained_weights)

    if use_ema:
        ema_model = EMAModel(
            model.parameters(), model_cls=klass, model_config=model.config
        )

    if accelerator.is_main_process:
        pytorch_total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Total number of parameters: {pytorch_total_params}")
        if hasattr(model, "get_trainable_parameters"):
            pytorch_total_params = model.get_trainable_parameters()
        else:
            pytorch_total_params = [p for p in model.parameters() if p.requires_grad]

        pytorch_total_params = sum(p.numel() for p in pytorch_total_params)
        logger.info(f"Number of trainable parameter: {pytorch_total_params}")

    use_discriminator = False
    discriminator = None
    if discriminator_config_name_or_path is not None:
        save_files.add(discriminator_config_name_or_path)
        config = Discriminator.load_config(discriminator_config_name_or_path)
        discriminator = Discriminator.from_config(config)
        use_discriminator = True

    if use_discriminator:
        pytorch_total_params = sum(p.numel() for p in discriminator.parameters())
        logger.info(
            f"(DISCRIMINATOR) Total number of parameters: {pytorch_total_params}"
        )
        if hasattr(discriminator, "get_trainable_parameters"):
            pytorch_total_params = discriminator.get_trainable_parameters()
        else:
            pytorch_total_params = [
                p for p in discriminator.parameters() if p.requires_grad
            ]

        pytorch_total_params = sum(p.numel() for p in pytorch_total_params)
        logger.info(
            f"(DISCRIMINATOR) Number of trainable parameter: {pytorch_total_params}"
        )

    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            if use_ema:
                ema_model.save_pretrained(output_dir / "model_ema")
            model = models[0]
            model.save_pretrained(output_dir)

            if use_discriminator:
                models[0].save_pretrained(output_dir / "discriminator")
            # save_file(
            #     {
            #         name: param
            #         for name, param in model.named_parameters()
            #         if param.requires_grad
            #     },
            #     output_dir / "model" / "diffusion_pytorch_model.safetensor",
            # )

    def load_model_hook(models, input_dir):
        input_dir = Path(input_dir)
        if use_ema and (input_dir / "model_ema").exists():
            load_model = EMAModel.from_pretrained(input_dir / "model_ema", klass)
            ema_model.load_state_dict(load_model.state_dict())
            ema_model.to(accelerator.device)
            del load_model
        model = models.pop(0)
        model.from_pretrained(input_dir)
        # model.register_to_config(**load_model.config)
        # model.load_state_dict(load_model.state_dict())
        # del load_model

        discriminator = models.pop(0)
        if use_discriminator and (input_dir / "discriminator").exists():
            load_model = Discriminator.from_pretrained(
                input_dir, subfolder="discriminator"
            )
            discriminator.register_to_config(**load_model.config)
            discriminator.load_state_dict(load_model.state_dict())
            del load_model

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    if scale_lr:
        learning_rate = (
            learning_rate
            * batch_size
            * accelerator.num_processes
            * gradient_accumulation_steps
        )

    if use_8bit_adam:
        try:
            import bitsandbytes as bnb  # type: ignore
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        model.get_trainable_parameters(),
        lr=learning_rate,
        betas=(adam_beta1, adam_beta2),
        weight_decay=adam_weight_decay,
        eps=adam_epsilon,
    )

    if use_discriminator:
        discr_optimizer = optimizer_cls(
            list(discriminator.parameters()),
            lr=discr_learning_rate,
            betas=(adam_beta1, adam_beta2),
            weight_decay=adam_weight_decay,
            eps=adam_epsilon,
        )
        discr_lr_scheduler = get_scheduler(
            discr_lr_scheduler,
            optimizer=discr_optimizer,
            num_training_steps=max_train_steps,
            num_warmup_steps=lr_warmup_steps,
        )
    else:
        discr_optimizer, discr_lr_scheduler = None, None

    ##################################
    # DATLOADER and LR-SCHEDULER     #
    #################################
    logger.info("Creating dataloaders and lr_scheduler")

    total_batch_size = (
        batch_size * accelerator.num_processes * gradient_accumulation_steps
    )

    # DataLoaders creation:
    save_files.add(dataset_config)
    train_dataset, valid_dataset = get_datasets(dataset_config)

    # DataLoaders creation:
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=train_dataset.dataset_config.shuffle,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=train_dataset.collate_fn
        if hasattr(train_dataset, "collate_fn")
        else None,
    )

    valid_dataloader = DataLoader(
        valid_dataset,
        shuffle=valid_dataset.dataset_config.shuffle,
        batch_size=batch_size if valid_batch_size is None else valid_batch_size,
        num_workers=4,
        collate_fn=valid_dataset.collate_fn
        if hasattr(valid_dataset, "collate_fn")
        else None,
    )

    lr_scheduler = get_scheduler(
        lr_scheduler,
        optimizer=optimizer,
        num_training_steps=max_train_steps,
        num_warmup_steps=lr_warmup_steps,
    )

    if use_compile:
        torch.nn.Module.compile(model)
        if use_discriminator:
            torch.nn.Module.compile(discriminator)

    # Prepare everything with accelerator
    logger.info("Preparing model, optimizer and dataloaders")
    # The dataloader are already aware of distributed training, so we don't need to prepare them.
    (
        model,
        discriminator,
        optimizer,
        lr_scheduler,
        discr_optimizer,
        discr_lr_scheduler,
        train_dataloader,
        valid_dataloader,
    ) = accelerator.prepare(
        model,
        discriminator,
        optimizer,
        lr_scheduler,
        discr_optimizer,
        discr_lr_scheduler,
        train_dataloader,
        valid_dataloader,
    )
    if use_ema:
        ema_model.to(accelerator.device)

    # Log images
    for file in save_files:
        for tracker in accelerator.trackers:
            if tracker.name == "wandb":
                tracker.run.save(file)
                tracker.run.config.update(
                    {f"model/{key}": model_config[k] for k in model_config}
                )

    # Train!
    logger.info("***** Running training *****")
    logger.info(
        f"  Num examples = {len(train_dataset) if hasattr(train_dataset, '__len__') else None}"
    )
    logger.info(f"  Num Epochs = {num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {batch_size}")
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
    )
    logger.info(f"  Gradient Accumulation steps = {gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {max_train_steps}")

    global_step = 0
    first_epoch = 0
    # Scheduler and math around the number of training steps.
    override_max_train_steps = False

    if hasattr(train_dataset, "__len__"):
        num_update_steps_per_epoch = math.ceil(
            len(train_dataloader) / gradient_accumulation_steps
        )
        if max_train_steps is None:
            max_train_steps = num_train_epochs * num_update_steps_per_epoch
            override_max_train_steps = True
        if override_max_train_steps:
            max_train_steps = num_train_epochs * num_update_steps_per_epoch
        # Afterwards we recalculate our number of training epochs
        num_train_epochs = math.ceil(max_train_steps / num_update_steps_per_epoch)

        # Potentially load in the weights and states from a previous save
    if resume_from_checkpoint:
        if resume_from_checkpoint != "latest":
            path = Path(resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = output_dir.iterdir()
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None
            path = output_dir / path

        if path is None:
            accelerator.print(
                f"Checkpoint '{resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            resume_from_checkpoint = None
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(path)
            accelerator.wait_for_everyone()
            if not restart:
                global_step = int(path.stem.split("-")[1])
                if hasattr(train_dataset, "__len__"):
                    first_epoch = global_step // num_update_steps_per_epoch

    progress_bar = tqdm(
        range(0, max_train_steps) if hasattr(train_dataset, "__len__") else None,
        initial=global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    real_label = 1.0
    fake_label = 0.0

    with accelerator.profile() if use_profiler else nullcontext():
        for epoch in range(first_epoch, num_train_epochs):
            begin = time.perf_counter()
            for step, batch in enumerate(train_dataloader):
                if use_discriminator:
                    if discr_pretrain_steps > 0:
                        generator_step = False
                        discr_pretrain_steps -= 1
                    else:
                        generator_step = (
                            (step // gradient_accumulation_steps) % 2
                        ) == 1
                else:
                    generator_step = True
                load_data_time = time.perf_counter() - begin
                x: torch.Tensor = batch[0].to(
                    accelerator.device, dtype=dtype, non_blocking=True
                )
                y: torch.Tensor = batch[1].to(
                    accelerator.device, dtype=dtype, non_blocking=True
                )

                with accelerator.accumulate(model, discriminator):
                    # Convert images to latent space
                    with torch.no_grad() if not generator_step else nullcontext():
                        y_pred = model(x, y)
                        if len(y_pred) == 3:
                            y_pred, loss, y_latent = y_pred
                        else:
                            y_pred, loss = y_pred
                            y_latent = None

                        tot_loss = loss

                    # Backpropagate
                    if generator_step:
                        if use_discriminator:
                            real = discriminator(y_pred).flatten().contiguous()
                            label = torch.full(
                                (real.size(0),),
                                real_label,
                                dtype=dtype,
                                device=accelerator.device,
                            ) - torch.ones(
                                real.size(0), device=accelerator.device
                            ).uniform_(0.05, 0.1)
                            gen_loss = F.binary_cross_entropy_with_logits(
                                real,
                                label,
                            )
                            tot_loss += gen_loss
                            # TODO: Adaptive loss(?) https://github.com/huggingface/diffusers/blob/main/examples/vqgan/train_vqgan.py#L931

                        # Gather the losses across all processes for logging (if we use distributed training).

                        if use_ssim and y_latent is not None:
                            ssim_loss = kornia.losses.ssim_loss(
                                y_latent, y_pred, 3, padding="valid"
                            )
                            tot_loss += ssim_loss

                        accelerator.backward(tot_loss)
                        if max_grad_norm is not None and accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(
                                model.parameters(), max_grad_norm
                            )
                        optimizer.step()
                        optimizer.zero_grad()
                    else:
                        y_pred = y_pred.detach()
                        # y.requires_grad_()
                        y_latent = y_latent.detach().requires_grad_()
                        real = discriminator(y_latent).flatten().contiguous()
                        fake = discriminator(y_pred).flatten().contiguous()
                        label = torch.full(
                            (real.size(0),),
                            real_label,
                            dtype=dtype,
                            device=accelerator.device,
                        ) - torch.ones(
                            real.size(0), device=accelerator.device
                        ).uniform_(0.05, 0.1)
                        errD_real = F.binary_cross_entropy_with_logits(
                            real,
                            label,
                        )

                        label = torch.full(
                            (fake.size(0),),
                            fake_label,
                            dtype=dtype,
                            device=accelerator.device,
                        ) + torch.ones(
                            fake.size(0), device=accelerator.device
                        ).uniform_(0.05, 0.1)
                        errD_fake = F.binary_cross_entropy_with_logits(
                            fake,
                            label,
                        )
                        # TODO: Add gradient_penalty (?) https://github.com/huggingface/diffusers/blob/main/examples/vqgan/train_vqgan.py#L965
                        d_loss = errD_real + errD_fake

                        # loss = (F.relu(1 + fake) + F.relu(1 - real)).mean()
                        gp = gradient_penalty(y_latent, real)
                        d_loss += gp
                        # loss = loss + mask_loss + inpainting_loss
                        accelerator.backward(d_loss)

                        if max_grad_norm is not None and accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(
                                discriminator.parameters(), max_grad_norm
                            )

                        discr_optimizer.step()
                        discr_lr_scheduler.step()

                if accelerator.sync_gradients:
                    global_step += 1
                    progress_bar.update(1)
                    if use_ema:
                        ema_model.step(model.parameters())

                    if global_step % log_steps == 0:
                        logs = {
                            "lr": lr_scheduler.get_last_lr()[0],
                            "epoch": epoch,
                            "loss/gen_loss": accelerator.gather(loss.repeat(batch_size))
                            .mean()
                            .item(),
                            "loss/gen_loss_tot": accelerator.gather(
                                tot_loss.repeat(batch_size)
                            )
                            .mean()
                            .item(),
                            # "samples/sec/gpu": samples_per_second_per_gpu,
                            # "data_time": data_time_m.val,
                            # "batch_time": batch_time_m.val,
                        }
                        if "ssim_loss" in vars() and (
                            use_ssim and ssim_loss is not None
                        ):
                            logs.update(
                                {
                                    "loss/SSIMLoss": accelerator.gather(
                                        ssim_loss.repeat(batch_size)
                                    )
                                    .mean()
                                    .item()
                                }
                            )

                        if use_discriminator:
                            if "gen_loss" in vars():
                                logs.update(
                                    {
                                        "loss/discr_gen_loss": accelerator.gather(
                                            gen_loss.repeat(batch_size)
                                        )
                                        .mean()
                                        .item()
                                    }
                                )
                            logs.update(
                                {
                                    "loss/discr_loss_tot": accelerator.gather(
                                        d_loss.repeat(batch_size)
                                    )
                                    .mean()
                                    .item(),
                                    "loss/discr_loss_fake": accelerator.gather(
                                        errD_fake.repeat(batch_size)
                                    )
                                    .mean()
                                    .item(),
                                    "loss/discr_loss_real": accelerator.gather(
                                        errD_real.repeat(batch_size)
                                    )
                                    .mean()
                                    .item(),
                                }
                            )
                        accelerator.log(logs, step=global_step)

                    if accelerator.is_main_process:
                        progress_bar.set_description(
                            f"Epoch {epoch}, data_time: {round(load_data_time, 3)}, time: {round(time.perf_counter() - begin, 3)}"
                        )

                        if global_step % checkpointing_steps == 0:
                            # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                            if checkpoints_total_limit is not None:
                                checkpoints = output_dir.iterdir()
                                checkpoints = [
                                    d for d in checkpoints if d.startswith("checkpoint")
                                ]
                                checkpoints = sorted(
                                    checkpoints, key=lambda x: int(x.split("-")[1])
                                )

                                # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                                if len(checkpoints) >= checkpoints_total_limit:
                                    num_to_remove = (
                                        len(checkpoints) - checkpoints_total_limit + 1
                                    )
                                    removing_checkpoints = checkpoints[0:num_to_remove]

                                    logger.info(
                                        f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                    )
                                    logger.info(
                                        f"removing checkpoints: {', '.join(removing_checkpoints)}"
                                    )

                                    for removing_checkpoint in removing_checkpoints:
                                        removing_checkpoint = (
                                            output_dir / removing_checkpoint
                                        )

                                        shutil.rmtree(removing_checkpoint)

                            save_path = output_dir / f"checkpoint-{global_step}"
                            accelerator.save_state(save_path)
                            logger.info(f"Saved state to {save_path}")

                        # Generate images
                        if (
                            global_step % validation_steps == 0
                            and discr_pretrain_steps <= 0
                        ):
                            if accelerator.is_main_process:
                                if use_ema:
                                    # Store the VQGAN parameters temporarily and load the EMA parameters to perform inference.
                                    ema_model.store(model.parameters())
                                    ema_model.copy_to(model.parameters())

                                log_validation(
                                    model,
                                    valid_dataloader,
                                    accelerator,
                                    global_step,
                                )
                                if use_ema:
                                    # Switch back to the original VQGAN parameters.
                                    ema_model.restore(model.parameters())

                                # Stop training if max steps is reached
                if max_train_steps is not None and global_step >= max_train_steps:
                    break

                begin = time.perf_counter()

    accelerator.wait_for_everyone()
    # Save the final trained checkpoint
    if accelerator.is_main_process:
        model = accelerator.unwrap_model(model)
        discriminator = accelerator.unwrap_model(discriminator)
        if use_ema:
            ema_model.copy_to(model.parameters())
        model.save_pretrained(output_dir)
        discriminator.save_pretrained(output_dir / "discriminator")

    accelerator.end_training()


@torch.no_grad()
@torch.inference_mode()
def log_validation(
    model: DiffusionBase,
    valid_dataloader: DataLoader,
    accelerator: Accelerator,
    global_step,
):
    if not accelerator.is_main_process:
        return
    logger.debug("Generating images...")
    dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        dtype = torch.bfloat16

    pipe = accelerator.unwrap_model(model).get_pipeline()

    if pipe is None:
        pipe = accelerator.unwrap_model(model).predict

    images = []
    j = 0
    loss = 0
    for batch in tqdm(
        valid_dataloader,
        leave=False,
        disable=not accelerator.is_local_main_process,
    ):
        input_image, original_image = (
            batch[0].to(accelerator.device, dtype=dtype),
            batch[1].to(accelerator.device, dtype=dtype),
        )

        image: torch.Tensor = pipe(input_image, output_type="pt")

        if hasattr(image, "images"):
            image = image.images

        loss += F.mse_loss(image.float(), original_image.float(), reduction="mean")

        input_image = (
            input_image.reshape(input_image.size(0), -1, 3, *input_image.shape[-2:])
            .detach()
            .cpu()
        )
        original_image = original_image.detach().cpu()
        image = image.detach().cpu()

        images = []

        input_diff = (
            (original_image.unsqueeze(1) - input_image).mean(2, keepdim=True).abs()
        )
        input_diff = input_diff.min(1)[0].expand(-1, 3, -1, -1)

        gen_diff = (
            (original_image - image)
            .pow(2)
            .sqrt()
            .mean(1, keepdim=True)
            .expand(-1, 3, -1, -1)
        )

        for i in range(original_image.shape[0]):
            # Prepare individual images with the appropriate conditions
            n = math.ceil(input_image.size(1) / 2)
            n_rows = math.ceil(math.sqrt(n))

            images_to_grid = [
                original_image[i],
                image[i],
                torch.nn.functional.interpolate(
                    make_grid(input_image[i][:n], nrow=n_rows).unsqueeze(0),
                    size=input_image[i].shape[-2:],
                ).squeeze(0),
                torch.nn.functional.interpolate(
                    make_grid(input_image[i][n:], nrow=n_rows).unsqueeze(0),
                    input_image[i].shape[-2:],
                ).squeeze(0),
                input_diff[i],
                gen_diff[i],
            ]

            # Create a grid and convert to PIL image
            image_grid = make_grid(images_to_grid, nrow=2)
            images.append(to_pil_image(image_grid))

        j += 1

    accelerator.log(
        {"val_loss/gen_loss": loss / j},
        step=global_step,
    )

    # Log images
    for tracker in accelerator.trackers:
        if tracker.name == "tensorboard":
            np_images = np.stack([np.asarray(img) for img in images])
            tracker.writer.add_images(
                "validation", np_images, global_step, dataformats="NHWC"
            )
        if tracker.name == "wandb":
            tracker.log(
                {
                    "validation": [
                        wandb.Image(
                            image, caption=f"{i}: Original, Generated", file_type="jpg"
                        )
                        for i, image in enumerate(images)
                    ]
                },
                step=global_step,
            )
    # torch.cuda.empty_cache()
    return images


if __name__ == "__main__":
    main()
