import piq
import skimage
import torch
from kornia.color import rgb_to_grayscale
from torch import nn

from models.utils import no_ssl_verification

# https://github.com/Keep-Passion/SESF-Fuse/blob/Experiment/evaluation.py _ MAJORITY of the metrics


# https://github.com/zhengliu6699/imageFusionMetrics/blob/master/metricWang.m
# https://github.com/rogerberm/pytorch-ncc/blob/master/NCC.py


def NCC(im1, im2):
    return skimage.measure.pearson_corr_coeff(
        rgb_to_grayscale(im1).numpy(), rgb_to_grayscale(im2).numpy()
    )


class Evaluator(nn.Module):
    def __init__(
        self,
    ):
        super(Evaluator, self).__init__()
        with no_ssl_verification():
            self.lpips = piq.LPIPS(reduction="none")
            # self.uni = UniversalImageQualityIndex(reduction=None)
            # self.VFF = piq.vif()
            self.DISTS = piq.DISTS(reduction="none")
            self.PieAPP = piq.PieAPP(reduction="none")

        # self.oc = oct2py.Oct2Py()

        # self.oc.addpath("m_metrics")

    def get_metrics(self):
        return [
            method.replace("metric_", "")
            for method in dir(self)
            if method.startswith("metric_")
        ]

    # def metric_nice(self, x, y, files):
    #     if len(files) != 2:
    #         return None

    #     NCCxy = NCC(files[0], files[1])
    #     NCCxf = NCC(files[0], x)
    #     NCCyf = NCC(files[1], x)
    #     K=3
    #     b=256

    #     # Construct the correlation matrix
    #     R = np.array([[1, NCCxy, NCCxf], [NCCxy, 1, NCCyf], [NCCxf, NCCyf, 1]])

    #     # Compute eigenvalues of the matrix R
    #     r = torch.linalg.eigh(R)[0]  # eigenvalues are returned in sorted order (ascending)

    #     # Calculate HR
    #     HR = np.sum(r * np.log2(r / K) / K)
    #     HR = -HR / np.log2(b)

    #     # Calculate NCIE
    #     NCIE = 1 - HR

    #     return NCIE

    def metric_ssim(self, x, y, files):
        if y is None:
            return None
        return piq.ssim(
            x,
            y,
            reduction="none",
        )

    def metric_iwssim(self, x, y, files):
        if y is None:
            return None
        return piq.information_weighted_ssim(
            x,
            y,
            reduction="none",
        )

    def metric_msssim(self, x, y, files):
        if y is None:
            return None
        return piq.multi_scale_ssim(
            x,
            y,
            reduction="none",
        )

    def metric_DISTS(self, x, y, files):
        if y is None:
            return None
        return self.DISTS(
            x,
            y,
        )

    def metric_PieAPP_batch(self, x, y, files):
        if y is None:
            return None

        b, c, h, w = x.shape

        rows, cols = h // 512, w // 512

        res = torch.zeros((b), device=x.device)

        for i in range(rows):
            for j in range(cols):
                res += self.PieAPP(
                    x[:, :, 512 * i : 512 * (i + 1), 512 * j : 512 * (j + 1)],
                    y[:, :, 512 * i : 512 * (i + 1), 512 * j : 512 * (j + 1)],
                )
        return res / (rows * cols)

    def metric_PieAPP_resize(self, x, y, files):
        if y is None:
            return None

        return self.PieAPP(
            torch.nn.functional.interpolate(x, (512, 512)),
            torch.nn.functional.interpolate(y, (512, 512)),
        )

    def metric_haarpsi(self, x, y, files):
        if y is None:
            return None
        return piq.haarpsi(x, y, reduction="none")

    def metric_mdsi(self, x, y, files):
        if y is None:
            return None
        return piq.mdsi(x, y, reduction="none")

    def metric_lpips(self, x, y, files):
        if y is None:
            return None

        b, c, h, w = x.shape

        rows, cols = h // 512, w // 512

        res = torch.zeros((b), device=x.device)

        for i in range(rows):
            for j in range(cols):
                res += self.lpips(
                    x[:, :, 512 * i : 512 * (i + 1), 512 * j : 512 * (j + 1)],
                    y[:, :, 512 * i : 512 * (i + 1), 512 * j : 512 * (j + 1)],
                )
        return res / (rows * cols)

    def metric_lpips_resize(self, x, y, files):
        if y is None:
            return None

        return self.lpips(
            torch.nn.functional.interpolate(x, (512, 512)),
            torch.nn.functional.interpolate(y, (512, 512)),
        )

    # def metric_UIQI(self, x, y, files):
    #     if y is None:
    #         return None
    #     return self.uni(x, y)

    def metric_VIFp(self, x, y, files):
        if y is None:
            return None
        return piq.vif_p(x, y, reduction="none")

    def metric_multi_scale_gmsd(self, x, y, files):
        if y is None:
            return None
        return piq.multi_scale_gmsd(x, y, reduction="none")

    def metric_psnr(self, x, y, files):
        if y is None:
            return None
        return piq.psnr(x, y, reduction="none")

    def metric_mse(self, x, y, files):
        if y is None:
            return None
        return torch.nn.functional.mse_loss(x, y, reduction="none").mean((1, 2, 3))

    def etric_sd(self, x, y, files):
        """
        standard deviation
        Ma J, Yu W, Liang P, et al. FusionGAN: A generative adversarial network for infrared and visible image fusion[J].
        Information Fusion, 2019, 48: 11-26.
        :param fused: fusion result, ndarray
        :return: sd,float
        """
        fused_mean = torch.mean(x)
        value = torch.sqrt(torch.sum(torch.pow(x - fused_mean, 2)))
        return value

    # **************************************************** SF ************************************************
    def etric_sf(self, x, y, files):
        """
        spatial frequency
        Ma J, Yu W, Liang P, et al. FusionGAN: A generative adversarial network for infrared and visible image fusion[J].
        Information Fusion, 2019, 48: 11-26.
        :param fused: fusion result, ndarray
        :return: sf,float
        """
        # r_shift_kernel = np.expand_dims(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]]), axis=2)  # right shift kernel
        # b_shift_kernel = np.expand_dims(np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]]), axis=2)  # bottom shift kernel
        r_shift_kernel = torch.asarray(
            [[0, 0, 0], [1, 0, 0], [0, 0, 0]], device=x.device
        )  # right shift kernel
        b_shift_kernel = torch.asarray(
            [[0, 1, 0], [0, 0, 0], [0, 0, 0]], device=x.device
        )  # bottom shift kernel

        fused_r_shift = torch.conv2d(x, r_shift_kernel)
        fused_b_shift = torch.conv2d(x, b_shift_kernel)
        temp_sum = torch.sum(
            torch.pow(x - fused_r_shift, 2) + torch.pow(x - fused_b_shift, 2)
        )
        sf = torch.sqrt(temp_sum)
        return sf

    @torch.no_grad()
    def eval(self, input, gt, files, metric):
        return getattr(self, f"metric_{metric}")(input, gt, files)
