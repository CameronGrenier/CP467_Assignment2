"""
Task 2: Connected Components
This module implements all task 2 connected components methods.

Author: Cameron Grenier
ID: 169069484
Date: 2025-11-08
"""

import cv2
import numpy as np
from src.utils.image_io import ImageIO

class ConnectedComponents:
    @staticmethod
    def my_connected_components(binary_image: np.ndarray) -> np.ndarray:
        """
        Implements a custom connected components labeling algorithm.

        Parameters
        ----------
        binary_image : np.ndarray
            Input binary image where foreground pixels are non-zero.

        Returns : np.ndarray
            Labeled image where each connected component has a unique label.
        """
        print("Starting custom connected components labeling...")
        # Placeholder for custom implementation
        labeled_image = np.zeros_like(binary_image, dtype=np.int32)
        queue = []
        
        curlab = 1
        rows, cols = binary_image.shape
        for r in range(rows):
            for c in range(cols):
                if binary_image[r, c] != 0 and labeled_image[r, c] == 0:
                    # New component found
                    labeled_image[r, c] = curlab
                    queue.append((r, c))
                    # Check neighbors
                    while queue:
                        qr, qc = queue.pop(0) # grab next pixel in the queue
                        # Check 8-connected neighbors
                        for dr in [-1, 0, 1]:
                            for dc in [-1, 0, 1]:
                                nr, nc = qr + dr, qc + dc
                                
                                if (0 <= nr < rows and 0 <= nc < cols and # within bounds
                                    binary_image[nr, nc] != 0 and # foreground pixel
                                    labeled_image[nr, nc] == 0): # not labeled yet
                                    labeled_image[nr, nc] = curlab # label it
                                    queue.append((nr, nc)) # add to queue
                    curlab += 1 # increment label for next component
                else:
                    continue # background pixel or already labeled 
        
        print("Custom connected components labeling completed.")
        
        # Colour the images for better visualization
        max_lab = curlab - 1
        print(f"Total connected components found: {max_lab}")
        if max_lab == 0:
            return np.zeros(labeled_image.shape, np.uint8)

        rng = np.random.default_rng(123)  # fixed seed for reproducibility
        palette = np.zeros((max_lab + 1, 3), np.uint8)
        palette[1:] = rng.integers(0, 256, size=(max_lab, 3), dtype=np.uint8)  # one color per label
        coloured = palette[labeled_image]
        return coloured