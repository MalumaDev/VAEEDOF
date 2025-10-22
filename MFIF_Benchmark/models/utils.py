import contextlib
import warnings
import numpy as np
import requests
import skimage
import torch
from urllib3.exceptions import InsecureRequestWarning


class ProcessModel:
    def predict(self, data):
        raise NotImplementedError()


def post_remove_small_objects(input_image, size=None):
    if size is None:
        _, _, H, W = input_image.shape
        size = 0.001 * H * W
    if type(input_image) is torch.Tensor:
        ar = input_image.detach().cpu().numpy()
    ar = ar > 0.5
    tmp_image1 = skimage.morphology.remove_small_objects(ar, size)
    tmp_image2 = (1 - tmp_image1).astype(np.bool_)
    tmp_image3 = skimage.morphology.remove_small_objects(tmp_image2, size)
    tmp_image4 = 1 - tmp_image3
    tmp_image4 = tmp_image4.astype(float)

    if type(input_image) is torch.Tensor:
        tmp_image4 = torch.from_numpy(tmp_image4)
        tmp_image4 = tmp_image4.to(input_image.device)
    return tmp_image4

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