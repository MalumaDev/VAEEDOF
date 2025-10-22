# The model and code are taken from:
# - GitHub repository: https://github.com/Keep-Passion/SESF-Fuse/tree/master
# - Reference:
# @article{ma2021sesf,
#   title={Sesf-fuse: An unsupervised deep model for multi-focus image fusion},
#   author={Ma, Boyuan and Zhu, Yu and Yin, Xiang and Ban, Xiaojuan and Huang, Haiyou and Mukeshimana, Michele},
#   journal={Neural Computing and Applications},
#   volume={33},
#   pages={5793--5804},
#   year={2021},
#   publisher={Springer}
# }

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as f
from kornia.color import rgb_to_grayscale
from skimage import morphology
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel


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


class SSELayer(nn.Module):
    def __init__(self, channel):
        super(SSELayer, self).__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channel, 1, kernel_size=1, bias=False), nn.Sigmoid()
        )

    def forward(self, x):
        y = self.fc(x)
        return x * y


class SCSELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SCSELayer, self).__init__()
        self.CSE = CSELayer(channel, reduction=reduction)
        self.SSE = SSELayer(channel)

    def forward(self, U):
        SSE = self.SSE(U)
        CSE = self.CSE(U)
        return SSE + CSE


class SESFFuseNet(nn.Module):
    """
    The Class of SESFFuseNet
    """

    def __init__(self, fuse_type="se_sf_dm"):
        super(SESFFuseNet, self).__init__()
        # Encode
        self.features = self.conv_block(in_channels=1, out_channels=16)
        self.conv_encode_1 = self.conv_block(16, 16)
        self.conv_encode_2 = self.conv_block(32, 16)
        self.conv_encode_3 = self.conv_block(48, 16)
        if fuse_type == "se_sf_dm":
            self.se_f = CSELayer(16, 8)
            self.se_1 = CSELayer(16, 8)
            self.se_2 = CSELayer(16, 8)
            self.se_3 = CSELayer(16, 8)
        elif fuse_type == "sse_sf_dm":
            self.se_f = SSELayer(16)
            self.se_1 = SSELayer(16)
            self.se_2 = SSELayer(16)
            self.se_3 = SSELayer(16)
        else:
            self.se_f = SCSELayer(16, 8)
            self.se_1 = SCSELayer(16, 8)
            self.se_2 = SCSELayer(16, 8)
            self.se_3 = SCSELayer(16, 8)
        # Decode
        self.conv_decode_1 = self.conv_block(64, 64)
        self.conv_decode_2 = self.conv_block(64, 32)
        self.conv_decode_3 = self.conv_block(32, 16)
        self.conv_decode_4 = self.conv_block(16, 1)

    @staticmethod
    def conv_block(in_channels, out_channels, kernel_size=3):
        """
        The conv block of common setting: conv -> relu -> bn
        In conv operation, the padding = 1
        :param in_channels: int, the input channels of feature
        :param out_channels: int, the output channels of feature
        :param kernel_size: int, the kernel size of feature
        :return:
        """
        block = nn.Sequential(
            nn.Conv2d(
                kernel_size=kernel_size,
                in_channels=in_channels,
                out_channels=out_channels,
                padding=1,
            ),
            nn.ReLU(),
            nn.BatchNorm2d(out_channels),
        )
        return block

    @staticmethod
    def concat(f1, f2):
        """
        Concat two feature in channel direction
        """
        return torch.cat((f1, f2), 1)

    def forward(
        self, phase, img1, img2=None, fuse_type="se_sf_dm", out_dm=True, kernel_radius=5
    ):
        """
        Train or Forward for two images
        :param phase: str, 'train' or 'fuse'
        :param img1: torch.Tensor
        :param img2: torch.Tensor, only be used in 'fuse' mode
        :param fuse_method: 1 reprsents Average Fuse, 2 represents ABS MAX, 3 represents MAX,
        4 represents L1-Norm Fuse, 5 represents SEDenseSF-Fuse
        :param out_dm: whether or not to return decision map
        :param kernel_size: The kernel length of spatial frequency
        :return: output, torch.Tensor
        """
        if phase == "train":
            # Encode
            features = self.features(img1)
            se_features = self.se_f(features)
            encode_block1 = self.conv_encode_1(se_features)
            se_encode_block1 = self.se_1(encode_block1)
            se_cat1 = self.concat(se_features, se_encode_block1)
            encode_block2 = self.conv_encode_2(se_cat1)
            se_encode_block2 = self.se_2(encode_block2)
            se_cat2 = self.concat(se_cat1, se_encode_block2)
            encode_block3 = self.conv_encode_3(se_cat2)
            se_encode_block3 = self.se_3(encode_block3)
            se_cat3 = self.concat(se_cat2, se_encode_block3)
            # Decode
            decode_block1 = self.conv_decode_1(se_cat3)
            decode_block2 = self.conv_decode_2(decode_block1)
            decode_block3 = self.conv_decode_3(decode_block2)
            output = self.conv_decode_4(decode_block3)
        elif phase == "fuse":
            # Encode
            features_1 = self.features(img1)
            features_2 = self.features(img2)
            se_features_1 = self.se_f(features_1)
            se_features_2 = self.se_f(features_2)
            encode_block1_1 = self.conv_encode_1(se_features_1)
            encode_block1_2 = self.conv_encode_1(se_features_2)
            se_encode_block1_1 = self.se_1(encode_block1_1)
            se_encode_block1_2 = self.se_1(encode_block1_2)
            se_cat1_1 = self.concat(se_features_1, se_encode_block1_1)
            se_cat1_2 = self.concat(se_features_2, se_encode_block1_2)
            encode_block2_1 = self.conv_encode_2(se_cat1_1)
            encode_block2_2 = self.conv_encode_2(se_cat1_2)
            se_encode_block2_1 = self.se_2(encode_block2_1)
            se_encode_block2_2 = self.se_2(encode_block2_2)
            se_cat2_1 = self.concat(se_cat1_1, se_encode_block2_1)
            se_cat2_2 = self.concat(se_cat1_2, se_encode_block2_2)
            encode_block3_1 = self.conv_encode_3(se_cat2_1)
            encode_block3_2 = self.conv_encode_3(se_cat2_2)
            se_encode_block3_1 = self.se_3(encode_block3_1)
            se_encode_block3_2 = self.se_3(encode_block3_2)
            se_cat3_1 = self.concat(se_cat2_1, se_encode_block3_1)
            se_cat3_2 = self.concat(se_cat2_2, se_encode_block3_2)
            if fuse_type == "se_average":  # Average Fuse
                fused_output = self.fusion_average(se_cat3_1, se_cat3_2)
            elif fuse_type == "se_absmax":  # ABS MAX
                fused_output = self.fusion_abs_max(se_cat3_1, se_cat3_2)
            elif fuse_type == "se_max":  # MAX
                fused_output = self.fusion_max(se_cat3_1, se_cat3_2)
            elif fuse_type == "se_l1_norm":  # L1-Norm Fuse
                fused_output = self.fusion_l1_norm(se_cat3_1, se_cat3_2)
            elif (
                fuse_type == "se_sf"
                or fuse_type == "se_sf_dm"
                or fuse_type == "sse_sf_dm"
                or fuse_type == "scse_sf_dm"
            ):  # SEDenseSF-Fuse
                fused_output = self.fusion_channel_sf(
                    se_cat3_1, se_cat3_2, out_dm=out_dm, kernel_radius=kernel_radius
                )
            if out_dm is False:
                # Decode
                decode_block1 = self.conv_decode_1(fused_output)
                decode_block2 = self.conv_decode_2(decode_block1)
                decode_block3 = self.conv_decode_3(decode_block2)
                output = self.conv_decode_4(decode_block3)
            else:
                output = fused_output
        return output

    @staticmethod
    def fusion_average(f1, f2):
        """
        Perform average operation of two features map
        """
        return (f1 + f2) / 2

    @staticmethod
    def fusion_abs_max(f1, f2):
        """
        Perform abs max operation for each node of two features map
        """
        return torch.where(torch.abs(f1) > torch.abs(f2), f1, f2)

    @staticmethod
    def fusion_max(f1, f2):
        """
        Perform max operation for each node of two features map
        """
        return torch.max(f1, f2)

    @staticmethod
    def fusion_l1_norm(f1, f2):
        """
        Perform l1 norm fusion for each features map
        H. Li, X. J. Wu, “DenseFuse: A Fusion Approach to Infrared and Visible Images,”
        IEEE Trans. Image Process., vol. 28, no. 5, pp. 2614–2623, May. 2019.
        """
        b, c, h, w = f1.shape
        abs_f1 = torch.abs(f1)
        abs_f2 = torch.abs(f2)
        l1_f1 = torch.sum(abs_f1, 1)
        l1_f2 = torch.sum(abs_f2, 1)
        l1_sum = l1_f1 + l1_f2
        w_f1 = l1_f1 / l1_sum
        w_f2 = l1_f2 / l1_sum
        w_f1 = torch.unsqueeze(w_f1, 1)
        w_f2 = torch.unsqueeze(w_f2, 1)
        w_f1 = w_f1.expand(-1, c, -1, -1)
        w_f2 = w_f2.expand(-1, c, -1, -1)
        fused = w_f1 * f1 + w_f2 * f2
        return fused

    # gpu mode
    @staticmethod
    def fusion_channel_sf(f1, f2, out_dm=True, kernel_radius=5):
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
        f1_r_shift = f.conv2d(f1, r_shift_kernel, padding=1, groups=c)
        f1_b_shift = f.conv2d(f1, b_shift_kernel, padding=1, groups=c)
        f2_r_shift = f.conv2d(f2, r_shift_kernel, padding=1, groups=c)
        f2_b_shift = f.conv2d(f2, b_shift_kernel, padding=1, groups=c)

        f1_grad = torch.pow((f1_r_shift - f1), 2) + torch.pow((f1_b_shift - f1), 2)
        f2_grad = torch.pow((f2_r_shift - f2), 2) + torch.pow((f2_b_shift - f2), 2)

        kernel_size = kernel_radius * 2 + 1
        add_kernel = torch.ones((c, 1, kernel_size, kernel_size)).float().cuda(device)
        kernel_padding = kernel_size // 2
        f1_sf = torch.sum(
            f.conv2d(f1_grad, add_kernel, padding=kernel_padding, groups=c), dim=1
        )
        f2_sf = torch.sum(
            f.conv2d(f2_grad, add_kernel, padding=kernel_padding, groups=c), dim=1
        )
        weight_zeros = torch.zeros(f1_sf.shape).cuda(device)
        weight_ones = torch.ones(f1_sf.shape).cuda(device)

        # get decision map
        dm_tensor = torch.where(f1_sf > f2_sf, weight_ones, weight_zeros).cuda(device)
        dm_np = dm_tensor.squeeze().cpu().numpy().astype(int)

        if out_dm:
            return dm_np
        else:
            dm_tensor = (
                torch.from_numpy(dm_np)
                .cuda(device)
                .unsqueeze(0)
                .unsqueeze(0)
                .repeat(1, c, 1, 1)
                .type_as(f1)
            )
            f_fused = dm_tensor * f1 + (1 - dm_tensor) * f2
            return f_fused


def dm_filter(in_dm, area_ratio=0.01, ks=5):
    # Morphology filter and Small region removal
    h, w = in_dm.shape[-2:]
    se = morphology.disk(ks)[
        None, :, :
    ]  # 'disk' kernel with ks size for structural element
    out_dm = morphology.binary_opening(in_dm, se)
    out_dm = morphology.remove_small_holes(out_dm == 0, area_ratio * h * w)
    out_dm = np.where(out_dm, 0, 1)
    out_dm = morphology.binary_closing(out_dm, se)
    out_dm = morphology.remove_small_holes(out_dm == 1, area_ratio * h * w)
    out_dm = out_dm > 0
    return out_dm


# Guided Filter
def box_filter(imgSrc, r):
    """
    Definition imDst(x, y)=sum(sum(imSrc(x-r:x+r,y-r:y+r)));
    :param imgSrc:
    :param r:
    :return:
    """
    if imgSrc.ndim == 2:
        h, w = imgSrc.shape[:2]
        imDst = np.zeros(imgSrc.shape[:2])

        # cumulative sum over h axis
        imCum = np.cumsum(imgSrc, axis=0)
        # difference over h axis
        imDst[0 : r + 1] = imCum[r : 2 * r + 1]
        imDst[r + 1 : h - r] = imCum[2 * r + 1 : h] - imCum[0 : h - 2 * r - 1]
        imDst[h - r : h, :] = (
            np.tile(imCum[h - 1, :], [r, 1]) - imCum[h - 2 * r - 1 : h - r - 1, :]
        )

        # cumulative sum over w axis
        imCum = np.cumsum(imDst, axis=1)

        # difference over w axis
        imDst[:, 0 : r + 1] = imCum[:, r : 2 * r + 1]
        imDst[:, r + 1 : w - r] = imCum[:, 2 * r + 1 : w] - imCum[:, 0 : w - 2 * r - 1]
        imDst[:, w - r : w] = (
            np.tile(np.expand_dims(imCum[:, w - 1], axis=1), [1, r])
            - imCum[:, w - 2 * r - 1 : w - r - 1]
        )
    else:
        h, w = imgSrc.shape[:2]
        imDst = np.zeros(imgSrc.shape)

        # cumulative sum over h axis
        imCum = np.cumsum(imgSrc, axis=0)
        # difference over h axis
        imDst[0 : r + 1] = imCum[r : 2 * r + 1]
        imDst[r + 1 : h - r, :] = imCum[2 * r + 1 : h, :] - imCum[0 : h - 2 * r - 1, :]
        imDst[h - r : h, :] = (
            np.tile(imCum[h - 1, :], [r, 1, 1]) - imCum[h - 2 * r - 1 : h - r - 1, :]
        )

        # cumulative sum over w axis
        imCum = np.cumsum(imDst, axis=1)

        # difference over w axis
        imDst[:, 0 : r + 1] = imCum[:, r : 2 * r + 1]
        imDst[:, r + 1 : w - r] = imCum[:, 2 * r + 1 : w] - imCum[:, 0 : w - 2 * r - 1]
        imDst[:, w - r : w] = (
            np.tile(np.expand_dims(imCum[:, w - 1], axis=1), [1, r, 1])
            - imCum[:, w - 2 * r - 1 : w - r - 1]
        )
    return imDst


def guided_filter(I, p, r=4, eps=0.1):
    h, w = I.shape[-2:]
    N = box_filter(np.ones((h, w)), r)[None]
    I = I.cpu().numpy()
    p = p.cpu().numpy()
    out = []
    for i in range(I.shape[0]):
        mean_I = box_filter(I[i][0], r) / N
        mean_p = box_filter(p[i][0], r) / N
        mean_Ip = box_filter(I[i][0] * p[i][0], r) / N
        cov_Ip = mean_Ip - mean_I * mean_p
        mean_II = box_filter(I[i][0] * I[i][0], r) / N
        var_I = mean_II - mean_I * mean_I
        a = cov_Ip / (var_I + eps)

        if I[i][0].ndim == 2:
            b = mean_p - a * mean_I
            mean_a = box_filter(a[0], r) / N
            mean_b = box_filter(b[0], r) / N
            q = mean_a * I[i][0] + mean_b
        else:
            b = mean_p - np.expand_dims(np.sum((a * mean_I), 2), 2)
            mean_a = box_filter(a, r) / N
            mean_b = box_filter(b, r) / N
            q = np.expand_dims(np.sum(mean_a * I[i][0], 2), 2) + mean_b
        out.append(torch.tensor(q))
    return torch.stack(out)


class SESFuseConfig(PretrainedConfig):
    model_type = "SESFuse"

    def __init__(
        self,
        **kwargs,
    ):
        super().__init__(**kwargs)


# Define a custom model that uses the custom config
class SESFuse(PreTrainedModel):
    config_class = SESFuseConfig  # Link to the custom config class

    def __init__(self, config: SESFuseConfig):
        super().__init__(config)
        self.model = SESFFuseNet()
        self.mean_value = 0.4500517361627943

        self.std_value = 0.26465333914691797

    def forward(self, x):
        img1_t = (rgb_to_grayscale(x[:, :3]) - self.mean_value) / self.std_value
        img2_t = (rgb_to_grayscale(x[:, 3:]) - self.mean_value) / self.std_value

        dm = self.model.forward(
            "fuse",
            img1_t,
            img2_t,
            fuse_type="sse_sf_dm",
            out_dm=True,
            kernel_radius=5,
        )
        if len(dm.shape) != 3:
            dm = dm[None]
        dm = dm_filter(dm, area_ratio=0.01, ks=5)
        dm = torch.tensor(
            np.expand_dims(dm, axis=1), device=img1_t.device, dtype=float
        )
        temp_fused = img1_t * dm + img2_t * (1 - dm)
        dm = guided_filter(temp_fused, dm, 4, eps=0.1).to(x.device,dtype=x.dtype)
        fused = x[:, :3] * 1.0 * dm + x[:, 3:] * 1.0 * (1 - dm)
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


AutoConfig.register("SESFuse", SESFuseConfig)
AutoModel.register(SESFuseConfig, SESFuse)
