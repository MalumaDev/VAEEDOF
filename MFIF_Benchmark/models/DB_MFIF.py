# The model and code are taken from:
# - GitHub repository: https://github.com/Zancelot/DB-MFIF/tree/main
# - Reference:
# @article{zhang2024exploit,
#     title={Exploit the Best of Both End-to-End and Map-Based Methods for Multi-Focus Image Fusion},
#     author={Zhang, Juncheng and Liao, Qingmin and Ma, Haoyu and Xue, Jing-Hao and Yang, Wenming and Liu, Shaojun},
#     journal={IEEE Transactions on Multimedia},
#     year={2024},
#     volume={26},
#     number={},
#     pages={6411-6423},
#     doi={10.1109/TMM.2024.3350924}
# }

import torch
import torch.nn as nn
from torch.nn.init import constant_, kaiming_normal_
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel


def conv(in_channels, out_channels, kernel_size, stride=1, bias=True):
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size,
        stride=stride,
        padding=(kernel_size // 2),
        bias=bias,
    )


def ResBlock(
    in_channels: object,
    out_channels: object,
    kernel_size: object,
    bias: object = True,
    batchNorm: object = False,
) -> object:
    if batchNorm:
        return nn.Sequential(
            conv(in_channels, in_channels, kernel_size, bias=bias),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(True),
            conv(in_channels, out_channels, kernel_size, bias=bias),
            nn.BatchNorm2d(out_channels),
        )
    else:
        return nn.Sequential(
            conv(in_channels, in_channels, kernel_size, bias=bias),
            nn.ReLU(True),
            conv(in_channels, out_channels, kernel_size, bias=bias),
        )


# Define the configuration class for the model
class DB_MFIFConfig(PretrainedConfig):
    model_type = "dbmfif-net"

    def __init__(
        self,
        n_feats_b=64,
        kernel_size=3,
        defocus_in=6,
        deblur_out=3,
        batchNorm=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_feats_b = n_feats_b
        self.kernel_size = kernel_size
        self.defocus_in = defocus_in
        self.deblur_out = deblur_out
        self.batchNorm = batchNorm


# Define a custom model that uses the custom config
class DB_MFIF(PreTrainedModel):
    config_class = DB_MFIFConfig  # Link to the custom config class

    def __init__(self, config: DB_MFIFConfig):
        super().__init__(config)

        self.conv01a = conv(config.defocus_in, 64, 3)
        self.conv02a = conv(64, config.n_feats_b, 3)
        self.conv03a = ResBlock(config.n_feats_b, config.n_feats_b, config.kernel_size)
        self.conv04a = ResBlock(
            2 * config.n_feats_b, 2 * config.n_feats_b, config.kernel_size
        )
        self.conv04a1 = nn.Conv2d(2 * config.n_feats_b, config.n_feats_b, 1)
        self.conv05a = ResBlock(config.n_feats_b, config.n_feats_b, config.kernel_size)
        self.conv06a = ResBlock(
            2 * config.n_feats_b, 2 * config.n_feats_b, config.kernel_size
        )
        self.conv06a1 = nn.Conv2d(2 * config.n_feats_b, config.n_feats_b, 1)
        self.conv07a = ResBlock(config.n_feats_b, config.n_feats_b, config.kernel_size)
        self.conv08a = ResBlock(config.n_feats_b, config.n_feats_b, config.kernel_size)
        self.conv09a = conv(config.n_feats_b, 1, config.kernel_size)
        self.conv01b = conv(config.defocus_in, config.n_feats_b, config.kernel_size)
        self.convRes01b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes02b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes03b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes04b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes05b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes06b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes07b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes08b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes09b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes10b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes11b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes12b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes13b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes14b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes15b = ResBlock(
            2 * config.n_feats_b, 2 * config.n_feats_b, config.kernel_size
        )
        self.convRes15c1 = nn.Conv2d(2 * config.n_feats_b, config.n_feats_b, 1)
        self.convRes16b = ResBlock(
            config.n_feats_b, config.n_feats_b, config.kernel_size
        )
        self.convRes17c = ResBlock(
            2 * config.n_feats_b, 2 * config.n_feats_b, config.kernel_size
        )
        self.convRes17c1 = nn.Conv2d(2 * config.n_feats_b, config.n_feats_b, 1)
        self.conv02c = conv(config.n_feats_b, config.n_feats_b, config.kernel_size)
        self.conv03c = conv(config.n_feats_b, config.deblur_out, config.kernel_size)

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                kaiming_normal_(m.weight, 0.1)
                if m.bias is not None:
                    constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                constant_(m.weight, 1)
                constant_(m.bias, 0)

    def forward(self, input_image):
        b, _, h, w = input_image.size()

        out_conv01b = self.conv01b(input_image)
        out_convRes01b = out_conv01b + self.convRes01b(out_conv01b)
        out_convRes02b = out_convRes01b + self.convRes02b(out_convRes01b)
        out_convRes03b = out_convRes02b + self.convRes03b(out_convRes02b)
        out_convRes04b = out_convRes03b + self.convRes04b(out_convRes03b)
        out_convRes05b = out_convRes04b + self.convRes05b(out_convRes04b)
        out_convRes06b = out_convRes05b + self.convRes06b(out_convRes05b)
        out_convRes07b = out_convRes06b + self.convRes07b(out_convRes06b)
        out_convRes08b = out_convRes07b + self.convRes08b(out_convRes07b)
        out_convRes09b = out_convRes08b + self.convRes09b(out_convRes08b)
        out_convRes10b = out_convRes09b + self.convRes10b(out_convRes09b)
        out_convRes11b = out_convRes10b + self.convRes11b(out_convRes10b)
        out_convRes12b = out_convRes11b + self.convRes12b(out_convRes11b)
        out_convRes13b = out_convRes12b + self.convRes13b(out_convRes12b)
        out_convRes14b = out_convRes13b + self.convRes14b(out_convRes13b)
        out_conv01a = self.conv01a(input_image)
        out_conv02a = self.conv02a(out_conv01a)
        out_conv03a = self.conv03a(out_conv02a) + out_conv02a
        out_conv03a = torch.cat([out_conv03a, out_convRes05b], 1)
        out_conv04a = self.conv04a(out_conv03a) + out_conv03a
        out_conv04a1 = self.conv04a1(out_conv04a)
        out_conv05a = self.conv05a(out_conv04a1) + out_conv04a1
        out_conv05a = torch.cat([out_conv05a, out_convRes10b], 1)
        out_conv06a = self.conv06a(out_conv05a) + out_conv05a
        out_conv06a1 = self.conv06a1(out_conv06a)
        out_conv07a = self.conv07a(out_conv06a1) + out_conv06a1
        out_conv08a = self.conv08a(out_conv07a) + out_conv07a
        out_conv09a = self.conv09a(out_conv08a)
        out_convRes14b = torch.cat([out_convRes14b, out_conv07a], 1)
        out_convRes15b = out_convRes14b + self.convRes15b(out_convRes14b)
        out_convRes15b1 = self.convRes15c1(out_convRes15b)
        out_convRes16b = out_convRes15b1 + self.convRes16b(out_convRes15b1)
        out_convRes16b = torch.cat([out_convRes16b, out_conv08a], 1)
        out_convRes17b = out_convRes16b + self.convRes17c(out_convRes16b)
        out_convRes17b1 = self.convRes17c1(out_convRes17b)
        out_conv02b = self.conv02c(out_convRes17b1)
        out_conv03b = self.conv03c(out_conv02b)
        output = torch.cat((out_conv09a, out_conv03b), 1)

        return output

    @torch.no_grad()
    def predict(self, x):
        n = x.size(1)
        assert n % 3 == 0 and n / 3 > 1
        n = n // 3
        A = x[:, :3]
        for i in range(1, n):
            A = torch.cat((A, x[:, 3 * i : 3 * (i + 1)]), 1)
            A = self(A)[:, 1:].clip(0, 1)
        return A

    def weight_parameters(self):
        return [param for name, param in self.named_parameters() if "weight" in name]

    def bias_parameters(self):
        return [param for name, param in self.named_parameters() if "bias" in name]


AutoConfig.register("dbmfif-net", DB_MFIFConfig)
AutoModel.register(DB_MFIFConfig, DB_MFIF)
