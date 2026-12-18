# atss_features.py
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, sobel
from skimage.filters.rank import entropy
from skimage.morphology import disk
from atss_filter import ATSS_SPF_Filter

def extract_atss_features(image):
    filter_obj = ATSS_SPF_Filter()  # defaults

    image = image.astype(np.float32) / 255.0 if image.max() > 1 else image.astype(np.float32)

    log_img = filter_obj.log_transform(image)

    gradient, _, _ = filter_obj.compute_gradient(log_img)
    variance = filter_obj.compute_local_variance(log_img)
    ent = filter_obj.compute_entropy(log_img)
    Ps = filter_obj.compute_speckle_probability(variance, gradient)
    TSSI = filter_obj.compute_TSSI(gradient, variance, ent)

    fx, fy = filter_obj.compute_probability_flow(Ps)
    flow_mag = np.sqrt(fx**2 + fy**2)
    flow_mag = cv2.normalize(flow_mag, None, 0, 1, cv2.NORM_MINMAX)

    features = np.stack([log_img, gradient, variance, ent, Ps, TSSI, flow_mag], axis=-1)
    return features  # (H, W, 7)