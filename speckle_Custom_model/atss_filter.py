import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, sobel
from skimage.filters.rank import entropy
from skimage.morphology import disk
from tqdm import tqdm


class ATSS_SPF_Filter:

    def __init__(self,
                 window_size=11,
                 alpha=1.2,
                 beta=1.8,
                 gamma=2.3,
                 stability_threshold=0.6):

        self.window_size = window_size
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.stability_threshold = stability_threshold


    ############################
    # Log transform
    ############################
    def log_transform(self, image):

        image = image.astype(np.float32)
        return np.log(image + 1.0)


    ############################
    # Gradient
    ############################
    def compute_gradient(self, image):

        gx = sobel(image, axis=0)
        gy = sobel(image, axis=1)

        grad = np.sqrt(gx**2 + gy**2)

        return grad, gx, gy


    ############################
    # Local variance
    ############################
    def compute_local_variance(self, image):

        mean = gaussian_filter(image, sigma=2)
        mean_sq = gaussian_filter(image**2, sigma=2)

        variance = mean_sq - mean**2

        return variance

                
    ############################
    # Entropy
    ############################
    def compute_entropy(self, image):

        img_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        img_uint8 = img_norm.astype(np.uint8)

        ent = entropy(img_uint8, disk(5))

        return ent.astype(np.float32)


    ############################
    # Speckle probability
    ############################
    def compute_speckle_probability(self, variance, gradient):

        epsilon = 1e-6
        Ps = variance / (variance + gradient + epsilon)

        return Ps


    ############################
    # Stability index
    ############################
    def compute_TSSI(self, gradient, variance, entropy_val):

        epsilon = 1e-6

        TSSI = (gradient / (variance + epsilon)) * entropy_val

        TSSI = cv2.normalize(TSSI, None, 0, 1, cv2.NORM_MINMAX)

        return TSSI


    ############################
    # Probability flow
    ############################
    def compute_probability_flow(self, Ps):

        fx = sobel(Ps, axis=0)
        fy = sobel(Ps, axis=1)

        return fx, fy


     ############################
    # Reconstruct
    ############################

    def reconstruct(self, image, Ps, TSSI, fx, fy, gradient, variance):

        rows, cols = image.shape
        output = np.zeros_like(image)
    
        w = self.window_size // 2
    
        for y in range(rows):
            for x in range(cols):
    
                if TSSI[y, x] > self.stability_threshold:
                    output[y, x] = image[y, x]
                    continue
    
                wp_total = 0.0
                pixel_val = 0.0
    
                center_P = Ps[y, x]
                center_T = TSSI[y, x]
                center_grad = gradient[y, x]
                speckle_center = (1.0 - center_P) ** 4
    
                for dy in range(-w, w+1):
                    for dx in range(-w, w+1):
    
                        ny = y + dy
                        nx = x + dx
    
                        if ny < 0 or nx < 0 or ny >= rows or nx >= cols:
                            continue
                        neighbor_var = variance[ny, nx]
                        neighbor_P = Ps[ny, nx]
    
                        structure_diff = abs(image[y,x] - image[ny,nx])
    
                        prob_diff = abs(center_P - Ps[ny,nx])
    
                        stability_diff = abs(center_T - TSSI[ny,nx])
    
                        gradient_diff = abs(center_grad - gradient[ny,nx])
    
                        flow_align = abs(fx[y,x]*fx[ny,nx] + fy[y,x]*fy[ny,nx])

                        speckle_neighbor = (1.0 - neighbor_P) ** 4
                        speckle_weight = speckle_center * speckle_neighbor

                        hom_center = np.exp(-6.0 * variance[y, x])
                        hom_neighbor = np.exp(-6.0 * neighbor_var)

                        hom_weight = hom_center * hom_neighbor
    
                        weight = (
                            np.exp(-0.8 * structure_diff)
                            * np.exp(-1.2 * prob_diff)
                            * np.exp(-1.5 * stability_diff)
                            * np.exp(-2.0 * gradient_diff)   # NEW EDGE LOCK
                            * np.exp(-0.3 * flow_align)
                            * speckle_weight 
                            * hom_weight 
                        )
    
                        pixel_val += weight * image[ny,nx]
                        wp_total += weight
    
                output[y,x] = pixel_val / (wp_total + 1e-6)
    
        return output



   
    ############################
    # MAIN FILTER FUNCTION
    ############################
    def filter(self, image):

        log_img = self.log_transform(image)

        gradient, gx, gy = self.compute_gradient(log_img)

        variance = self.compute_local_variance(log_img)

        ent = self.compute_entropy(log_img)

        Ps = self.compute_speckle_probability(variance, gradient)

        TSSI = self.compute_TSSI(gradient, variance, ent)

        fx, fy = self.compute_probability_flow(Ps)

        filtered_log = self.reconstruct(log_img, Ps, TSSI, fx, fy,gradient, variance)

        filtered = np.exp(filtered_log)

        filtered = cv2.normalize(filtered, None, 0, 255, cv2.NORM_MINMAX)

        return filtered.astype(np.uint8)
