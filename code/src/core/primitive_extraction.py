
from typing import List
from ..utils.image_io import ImageIO
import numpy as np
import cv2

class PrimitiveExtraction:
    @staticmethod
    def my_hough_circle_extractor(image:np.ndarray, r_min: int, r_max: int):
        """
        Implements a custom Hough circle extraction algorithm.

        Parameters
        ----------
        image : np.ndarray
            Input binary image where edge pixels are non-zero.

        Returns : np.ndarray
            Image with detected circles drawn.
        """
        print("Starting custom Hough circle extraction...")
        
        edge_indexes = np.argwhere(image != 0)
        print(f"Number of edge points: {len(edge_indexes)}")

        # Hough Circle Transform parameters
        H, W = image.shape[:2]
        num_radii = r_max - r_min
        param_space = np.zeros((H, W, num_radii), dtype=np.uint16)
        for (y, x) in edge_indexes:
            for r in range(r_min, r_max):
                rbin = r - r_min
                mask = np.zeros((H, W), dtype=np.uint8)
                cv2.circle(mask, (x, y), r, 1, thickness=1)   # draw circumference for this single edge point
                param_space[:, :, rbin] += mask               # accumulate votes
        # for layer in range(param_space.shape[2]):
        #     temp_image = param_space[:, :, layer]
        #     ImageIO.write_image(temp_image.astype(np.uint8), f"debug/param_space_radius_{layer + r_min}.png")  # Debug line to save param space slices
        print("Parameter space voting completed.")
        
        # Find the maximum in the parameter space
        max_idx = np.unravel_index(np.argmax(param_space), param_space.shape)
        center = int(max_idx[1]), int(max_idx[0])  # (x, y)
        radius = int(max_idx[2] + r_min)     # radius
        
        return center[0], center[1], radius