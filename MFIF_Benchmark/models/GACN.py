# The model and code are taken from:
# - GitHub repository: https://github.com/Keep-Passion/GACN/tree/master
# - Reference:
# @article{ma2022end,
#   title={End-to-end learning for simultaneously generating decision map and multi-focus image fusion result},
#   author={Ma, Boyuan and Yin, Xiang and Wu, Di and Shen, Haokai and Ban, Xiaojuan and Wang, Yu},
#   journal={Neurocomputing},
#   volume={470},
#   pages={204--216},
#   year={2022},
#   publisher={Elsevier}
# }

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.color import rgb_to_grayscale
from torch.autograd import Variable
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel


class GaussBlur(nn.Module):
    """
    Gaussian blurring
    """

    def __init__(self, sigma, filter_size):
        super(GaussBlur, self).__init__()
        self.radius = filter_size
        sigma2 = sigma**2
        sum_val = 0
        x = torch.tensor(
            np.arange(-self.radius, self.radius + 1), dtype=torch.float
        ).expand(1, 2 * self.radius + 1)
        y = x.t().expand(2 * self.radius + 1, 2 * self.radius + 1)
        x = x.expand(2 * self.radius + 1, 2 * self.radius + 1)
        self.kernel = torch.exp(-(torch.mul(x, x) + torch.mul(y, y)) / (2 * sigma2))
        self.kernel = self.kernel / torch.sum(self.kernel)
        self.weight = self.kernel.expand(1, 1, 2 * self.radius + 1, 2 * self.radius + 1)

    def forward(self, data):
        _, c, _, _ = data.shape
        self.weight = self.weight.expand(c, 1, 9, 9)
        if str(self.weight.device) != str(data.device):
            self.weight = self.weight.to(data.device)
        blurred = F.conv2d(data, self.weight, padding=[self.radius], groups=c)
        return blurred


class BoxFilter(nn.Module):
    """
    The BoxFilter is copied from https://github.com/wuhuikai/DeepGuidedFilter.git
    """

    def __init__(self, r):
        super(BoxFilter, self).__init__()

        self.r = r

    def forward(self, x):
        assert x.dim() == 4

        return diff_y(diff_x(x.cumsum(dim=2), self.r).cumsum(dim=3), self.r)


def diff_x(input, r):
    assert input.dim() == 4

    left = input[:, :, r : 2 * r + 1]
    middle = input[:, :, 2 * r + 1 :] - input[:, :, : -2 * r - 1]
    right = input[:, :, -1:] - input[:, :, -2 * r - 1 : -r - 1]

    output = torch.cat([left, middle, right], dim=2)

    return output


def diff_y(input, r):
    assert input.dim() == 4

    left = input[:, :, :, r : 2 * r + 1]
    middle = input[:, :, :, 2 * r + 1 :] - input[:, :, :, : -2 * r - 1]
    right = input[:, :, :, -1:] - input[:, :, :, -2 * r - 1 : -r - 1]

    output = torch.cat([left, middle, right], dim=3)

    return output


class GuidedFilter(nn.Module):
    """
    The GuidedFilter is copied from https://github.com/wuhuikai/DeepGuidedFilter.git
    """

    def __init__(self, r, eps=1e-8):
        super(GuidedFilter, self).__init__()

        self.r = r
        self.eps = eps
        self.box_filter = BoxFilter(r)

    def forward(self, x, y):
        n_x, c_x, h_x, w_x = x.size()
        n_y, c_y, h_y, w_y = y.size()
        assert n_x == n_y
        assert c_x == 1 or c_x == c_y
        assert h_x == h_y and w_x == w_y
        assert h_x > 2 * self.r + 1 and w_x > 2 * self.r + 1

        # N
        N = self.box_filter(Variable(x.data.new().resize_((1, 1, h_x, w_x)).fill_(1.0)))

        # mean_x
        mean_x = self.box_filter(x) / N
        # mean_y
        mean_y = self.box_filter(y) / N
        # cov_xy
        cov_xy = self.box_filter(x * y) / N - mean_x * mean_y
        # var_x
        var_x = self.box_filter(x * x) / N - mean_x * mean_x

        # A
        A = cov_xy / (var_x + self.eps)
        # b
        b = mean_y - A * mean_x

        # mean_A; mean_b
        mean_A = self.box_filter(A) / N
        mean_b = self.box_filter(b) / N

        return mean_A * x + mean_b


class GACNFuseNet(nn.Module):
    """
    The Class of SESFuseNet
    """

    def __init__(self):
        super(GACNFuseNet, self).__init__()

        # feature_extraction
        self.feature_extraction_conv0 = self.conv_block(
            1, 16, name="feature_extraction_conv0"
        )
        self.se_0 = CSELayer(16, 8)
        self.feature_extraction_conv1 = self.conv_block(
            16, 16, name="feature_extraction_conv1"
        )
        self.se_1 = CSELayer(16, 8)
        self.feature_extraction_conv2 = self.conv_block(
            32, 16, name="feature_extraction_conv2"
        )
        self.se_2 = CSELayer(16, 8)
        self.feature_extraction_conv3 = self.conv_block(
            48, 16, name="feature_extraction_conv3"
        )
        self.se_3 = CSELayer(16, 8)

        # decision_path
        self.se_4 = SSELayer(64)
        self.se_5 = SSELayer(48)
        self.se_6 = SSELayer(32)
        self.se_7 = SSELayer(16)
        self.se_8 = SSELayer(1)
        self.decision_path_conv1 = self.conv_block(64, 48, name="decision_path_conv1")
        self.decision_path_conv2 = self.conv_block(48, 32, name="decision_path_conv2")
        self.decision_path_conv3 = self.conv_block(32, 16, name="decision_path_conv3")
        self.decision_path_conv4 = self.conv_block(16, 1, name="decision_path_conv4")
        self.guided_filter = GuidedFilter(3, 0.1)
        self.gaussian = GaussBlur(8, 4)

    @staticmethod
    def conv_block(
        in_channels, out_channels, kernel_size=3, relu=True, batchnorm=True, name=None
    ):
        """
        The conv block of common setting: conv -> relu -> bn
        In conv operation, the padding = 1
        :param in_channels: int, the input channels of feature
        :param out_channels: int, the output channels of feature
        :param kernel_size: int, the kernel size of feature
        :param relu: bool, whether use relu
        :param batchnorm: bool, whether use bn
        :param name: str, name of the conv_block
        :return:
        """
        block = torch.nn.Sequential()
        block.add_module(
            name + "_Conv2d",
            torch.nn.Conv2d(
                kernel_size=kernel_size,
                in_channels=in_channels,
                out_channels=out_channels,
                padding=kernel_size // 2,
            ),
        )
        if relu:
            block.add_module(name + "_ReLu", torch.nn.ReLU())
        if batchnorm:
            block.add_module(name + "_BatchNorm", torch.nn.BatchNorm2d(out_channels))
        return block

    @staticmethod
    def concat(f1, f2):
        """
        Concat two feature in channel direction
        """
        return torch.cat((f1, f2), 1)

    @staticmethod
    def fusion_channel_sf(f1, f2, kernel_radius=5):
        """
        Perform channel sf fusion two features
        """
        device = f1.device
        b, c, h, w = f1.shape
        r_shift_kernel = (
            torch.FloatTensor([[0, 0, 0], [1, 0, 0], [0, 0, 0]])
            .cuda(device)
            .reshape((1, 1, 3, 3))
            .repeat(c, 1, 1, 1)
        )
        b_shift_kernel = (
            torch.FloatTensor([[0, 1, 0], [0, 0, 0], [0, 0, 0]])
            .cuda(device)
            .reshape((1, 1, 3, 3))
            .repeat(c, 1, 1, 1)
        )
        f1_r_shift = torch.nn.functional.conv2d(f1, r_shift_kernel, padding=1, groups=c)
        f1_b_shift = torch.nn.functional.conv2d(f1, b_shift_kernel, padding=1, groups=c)
        f2_r_shift = torch.nn.functional.conv2d(f2, r_shift_kernel, padding=1, groups=c)
        f2_b_shift = torch.nn.functional.conv2d(f2, b_shift_kernel, padding=1, groups=c)
        f1_grad = torch.pow((f1_r_shift - f1), 2) + torch.pow((f1_b_shift - f1), 2)
        f2_grad = torch.pow((f2_r_shift - f2), 2) + torch.pow((f2_b_shift - f2), 2)
        kernel_size = kernel_radius * 2 + 1
        add_kernel = torch.ones((c, 1, kernel_size, kernel_size)).float().cuda(device)
        kernel_padding = kernel_size // 2
        f1_sf = torch.nn.functional.conv2d(
            f1_grad, add_kernel, padding=kernel_padding, groups=c
        )
        f2_sf = torch.nn.functional.conv2d(
            f2_grad, add_kernel, padding=kernel_padding, groups=c
        )

        # get decision map
        bimap = torch.sigmoid(1000 * (f1_sf - f2_sf))
        return bimap

    def forward(self, img1, img2):
        """
        Train or Forward for two images
        :param img1: torch.Tensor
        :param img2: torch.Tensor
        :return: output, torch.Tensor
        """
        # Feature extraction c1
        feature_extraction_conv0_c1 = self.feature_extraction_conv0(img1)
        se_feature_extraction_conv0_c1 = self.se_0(feature_extraction_conv0_c1)
        feature_extraction_conv1_c1 = self.feature_extraction_conv1(
            se_feature_extraction_conv0_c1
        )
        se_feature_extraction_conv1_c1 = self.se_1(feature_extraction_conv1_c1)
        se_cat1_c1 = self.concat(
            se_feature_extraction_conv0_c1, se_feature_extraction_conv1_c1
        )
        feature_extraction_conv2_c1 = self.feature_extraction_conv2(se_cat1_c1)
        se_feature_extraction_conv2_c1 = self.se_2(feature_extraction_conv2_c1)
        se_cat2_c1 = self.concat(se_cat1_c1, se_feature_extraction_conv2_c1)
        feature_extraction_conv3_c1 = self.feature_extraction_conv3(se_cat2_c1)
        se_feature_extraction_conv3_c1 = self.se_3(feature_extraction_conv3_c1)

        # Feature extraction c2
        feature_extraction_conv0_c2 = self.feature_extraction_conv0(img2)
        se_feature_extraction_conv0_c2 = self.se_0(feature_extraction_conv0_c2)
        feature_extraction_conv1_c2 = self.feature_extraction_conv1(
            se_feature_extraction_conv0_c2
        )
        se_feature_extraction_conv1_c2 = self.se_1(feature_extraction_conv1_c2)
        se_cat1_c2 = self.concat(
            se_feature_extraction_conv0_c2, se_feature_extraction_conv1_c2
        )
        feature_extraction_conv2_c2 = self.feature_extraction_conv2(se_cat1_c2)
        se_feature_extraction_conv2_c2 = self.se_2(feature_extraction_conv2_c2)
        se_cat2_c2 = self.concat(se_cat1_c2, se_feature_extraction_conv2_c2)
        feature_extraction_conv3_c2 = self.feature_extraction_conv3(se_cat2_c2)
        se_feature_extraction_conv3_c2 = self.se_3(feature_extraction_conv3_c2)

        # SF fusion
        cat_1 = torch.cat(
            (
                se_feature_extraction_conv0_c1,
                se_feature_extraction_conv1_c1,
                se_feature_extraction_conv2_c1,
                se_feature_extraction_conv3_c1,
            ),
            axis=1,
        )
        cat_2 = torch.cat(
            (
                se_feature_extraction_conv0_c2,
                se_feature_extraction_conv1_c2,
                se_feature_extraction_conv2_c2,
                se_feature_extraction_conv3_c2,
            ),
            axis=1,
        )
        fused_cat = self.fusion_channel_sf(cat_1, cat_2, kernel_radius=5)
        se_f = self.se_4(fused_cat)

        # Decision path
        decision_path_conv1 = self.decision_path_conv1(se_f)
        se_decision_path_conv1 = self.se_5(decision_path_conv1)
        decision_path_conv2 = self.decision_path_conv2(se_decision_path_conv1)
        se_decision_path_conv2 = self.se_6(decision_path_conv2)
        decision_path_conv3 = self.decision_path_conv3(se_decision_path_conv2)
        se_decision_path_conv3 = self.se_7(decision_path_conv3)
        decision_path_conv4 = self.decision_path_conv4(se_decision_path_conv3)
        se_decision_path_conv4 = self.se_8(decision_path_conv4)

        # Boundary guided filter
        output_origin = torch.sigmoid(1000 * se_decision_path_conv4)
        output_blur = self.gaussian(output_origin)
        zeros = torch.zeros_like(output_blur)
        ones = torch.ones_like(output_blur)
        half = ones / 2
        mask_1 = torch.where(output_blur > 0.8, ones, zeros)
        mask_2 = torch.where(output_blur < 0.1, ones, zeros)
        mask_3 = mask_1 * output_blur + mask_2 * (1 - output_blur)
        boundary_map = 1 - torch.abs(
            2 * (output_blur * mask_3 + (1 - mask_3) * half) - 1
        )
        temp_fused = img1 * output_origin + (1 - output_origin) * img2
        output_gf = self.guided_filter(temp_fused, output_origin)
        output_bgf = output_gf * boundary_map + output_origin * (1 - boundary_map)
        return output_origin, output_bgf


class SSELayer(nn.Module):
    def __init__(self, channel):
        super(SSELayer, self).__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channel, 1, kernel_size=7, bias=False, padding=[3, 3]),
            nn.Sigmoid(),
        )

    def forward(self, x):
        y = self.fc(x)
        return x * y


class CSELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CSELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class GACNFeatureExtraction(nn.Module):
    def __init__(self):
        super(GACNFeatureExtraction, self).__init__()
        self.feature_extraction_conv0 = self.conv_block(
            1, 16, name="feature_extraction_conv0"
        )
        self.se_0 = CSELayer(16, 8)
        self.feature_extraction_conv1 = self.conv_block(
            16, 16, name="feature_extraction_conv1"
        )
        self.se_1 = CSELayer(16, 8)
        self.feature_extraction_conv2 = self.conv_block(
            32, 16, name="feature_extraction_conv2"
        )
        self.se_2 = CSELayer(16, 8)
        self.feature_extraction_conv3 = self.conv_block(
            48, 16, name="feature_extraction_conv3"
        )
        self.se_3 = CSELayer(16, 8)

    def forward(self, img):
        # feature_extraction
        feature_extraction_conv0 = self.feature_extraction_conv0(img)
        se_feature_extraction_conv0 = self.se_0(feature_extraction_conv0)
        feature_extraction_conv1 = self.feature_extraction_conv1(
            se_feature_extraction_conv0
        )
        se_feature_extraction_conv1 = self.se_1(feature_extraction_conv1)
        se_cat1 = self.concat(se_feature_extraction_conv0, se_feature_extraction_conv1)
        feature_extraction_conv2 = self.feature_extraction_conv2(se_cat1)
        se_feature_extraction_conv2 = self.se_2(feature_extraction_conv2)
        se_cat2 = self.concat(se_cat1, se_feature_extraction_conv2)
        feature_extraction_conv3 = self.feature_extraction_conv3(se_cat2)
        se_feature_extraction_conv3 = self.se_3(feature_extraction_conv3)
        se_cat = torch.cat(
            (
                se_feature_extraction_conv0,
                se_feature_extraction_conv1,
                se_feature_extraction_conv2,
                se_feature_extraction_conv3,
            ),
            axis=1,
        )
        return se_cat

    @staticmethod
    def concat(f1, f2):
        """
        Concat two feature in channel direction
        """
        return torch.cat((f1, f2), 1)

    @staticmethod
    def conv_block(
        in_channels, out_channels, kernel_size=3, relu=True, batchnorm=True, name=None
    ):
        """
        The conv block of common setting: conv -> relu -> bn
        In conv operation, the padding = 1
        :param in_channels: int, the input channels of feature
        :param out_channels: int, the output channels of feature
        :param kernel_size: int, the kernel size of feature
        :param relu: bool, whether use relu
        :param batchnorm: bool, whether use bn
        :param name: str, name of the conv_block
        :return:
        """
        block = torch.nn.Sequential()
        block.add_module(
            name + "_Conv2d",
            torch.nn.Conv2d(
                kernel_size=kernel_size,
                in_channels=in_channels,
                out_channels=out_channels,
                padding=kernel_size // 2,
            ),
        )
        if relu:
            block.add_module(name + "_ReLu", torch.nn.ReLU())
        if batchnorm:
            block.add_module(name + "_BatchNorm", torch.nn.BatchNorm2d(out_channels))
        return block


class GACNDecisionPath(nn.Module):
    def __init__(self):
        super(GACNDecisionPath, self).__init__()
        # decision_path
        self.se_4 = SSELayer(64)
        self.se_5 = SSELayer(48)
        self.se_6 = SSELayer(32)
        self.se_7 = SSELayer(16)
        self.se_8 = SSELayer(1)
        self.decision_path_conv1 = self.conv_block(64, 48, name="decision_path_conv1")
        self.decision_path_conv2 = self.conv_block(48, 32, name="decision_path_conv2")
        self.decision_path_conv3 = self.conv_block(32, 16, name="decision_path_conv3")
        self.decision_path_conv4 = self.conv_block(16, 1, name="decision_path_conv4")
        self.guided_filter = GuidedFilter(3, 0.1)
        self.gaussian = GaussBlur(8, 4)

    def forward(self, fused_cat, img1, img2):
        se_f = self.se_4(fused_cat)
        decision_path_conv1 = self.decision_path_conv1(se_f)
        se_decision_path_conv1 = self.se_5(decision_path_conv1)
        decision_path_conv2 = self.decision_path_conv2(se_decision_path_conv1)
        se_decision_path_conv2 = self.se_6(decision_path_conv2)
        decision_path_conv3 = self.decision_path_conv3(se_decision_path_conv2)
        se_decision_path_conv3 = self.se_7(decision_path_conv3)
        decision_path_conv4 = self.decision_path_conv4(se_decision_path_conv3)
        se_decision_path_conv4 = self.se_8(decision_path_conv4)

        # Boundary guided filter
        output_origin = torch.sigmoid(1000 * (se_decision_path_conv4))
        output_blur = self.gaussian(output_origin)
        zeros = torch.zeros_like(output_blur)
        ones = torch.ones_like(output_blur)
        half = ones / 2
        mask_1 = torch.where(output_blur > 0.8, ones, zeros)
        mask_2 = torch.where(output_blur < 0.1, ones, zeros)
        mask_3 = mask_1 * output_blur + mask_2 * (1 - output_blur)
        boundary_map = 1 - torch.abs(
            2 * (output_blur * mask_3 + (1 - mask_3) * half) - 1
        )
        temp_fused = img1 * output_origin + (1 - output_origin) * img2
        output_gf = self.guided_filter(temp_fused, output_origin)
        output_bgf = output_gf * boundary_map + output_origin * (1 - boundary_map)
        return output_origin, output_bgf

    @staticmethod
    def conv_block(
        in_channels, out_channels, kernel_size=3, relu=True, batchnorm=True, name=None
    ):
        """
        The conv block of common setting: conv -> relu -> bn
        In conv operation, the padding = 1
        :param in_channels: int, the input channels of feature
        :param out_channels: int, the output channels of feature
        :param kernel_size: int, the kernel size of feature
        :param relu: bool, whether use relu
        :param batchnorm: bool, whether use bn
        :param name: str, name of the conv_block
        :return:
        """
        block = torch.nn.Sequential()
        block.add_module(
            name + "_Conv2d",
            torch.nn.Conv2d(
                kernel_size=kernel_size,
                in_channels=in_channels,
                out_channels=out_channels,
                padding=kernel_size // 2,
            ),
        )
        if relu:
            block.add_module(name + "_ReLu", torch.nn.ReLU())
        if batchnorm:
            block.add_module(name + "_BatchNorm", torch.nn.BatchNorm2d(out_channels))
        return block


# Define the configuration class for the model
class GACNConfig(PretrainedConfig):
    model_type = "GACN"

    def __init__(
        self,
        **kwargs,
    ):
        super().__init__(**kwargs)


# Define a custom model that uses the custom config
class GACN(PreTrainedModel):
    config_class = GACNConfig  # Link to the custom config class

    def __init__(self, config: GACNConfig):
        super().__init__(config)
        self.model = GACNFuseNet()

    def fuse(self, img1, img2):
        img1_t = rgb_to_grayscale(img1)
        img2_t = rgb_to_grayscale(img2)
        mask, mask_BGF = self.model.forward(img1_t, img2_t)

        fused = torch.mul(mask_BGF, img1) + torch.mul((1 - mask_BGF), img2_t)
        return fused

    def forward(self, x):
        img1_t = rgb_to_grayscale(x[:, :3])
        img2_t = rgb_to_grayscale(x[:, 3:])
        mask, mask_BGF = self.model.forward(img1_t, img2_t)

        fused = torch.mul(mask_BGF, x[:, :3]) + torch.mul((1 - mask_BGF), x[:, 3:])
        return fused

    @torch.no_grad()
    def predict(self, x):
        n = x.size(1)
        assert n % 3 == 0 and n / 3 > 1
        n = n // 3
        A = x[:, :3]
        for i in range(1, n):
            A = torch.cat((A, x[:, 3 * i : 3 * (i + 1)]), 1)
            A = self(A)
        return A


AutoConfig.register("GACN", GACNConfig)
AutoModel.register(GACNConfig, GACN)
