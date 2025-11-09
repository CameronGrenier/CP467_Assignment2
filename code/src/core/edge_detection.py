"""
Task 1: Edge Detection
This module implements all task 1 edge detection methods.

Author: Cameron Grenier
ID: 169069484
Date: 2025-11-08
"""

import cv2
import numpy as np
from src.utils.image_io import ImageIO

class EdgeDetection:
    @staticmethod
    def openCV_MarrHildreth(image: np.ndarray, sigma: float, threshold: float) -> np.ndarray:
        """
        Applies Marr-Hildreth edge detection using OpenCV.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image.
        sigma : float
            Standard deviation for Gaussian filter.
        threshold : float
            Threshold for edge detection.
        Returns : np.ndarray
            Binary image with detected edges.
        """
        
        # -----------------------------------------------------------------------------------------------------#
        # OpenCV does not have a direct Marr-Hildreth function, so we implement it using Gaussian and Laplacian
        # -----------------------------------------------------------------------------------------------------#
        
        print(f"Applying OpenCV Marr-Hildreth with sigma={sigma}, threshold={threshold}")
        
        # Apply Gaussian Blur
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        
        # Apply Laplacian
        laplacian = cv2.Laplacian(blurred, cv2.CV_32F, ksize=3)
        
        # Thresholding to get edges
        _, edges = cv2.threshold(laplacian, threshold, 255, cv2.THRESH_BINARY)
        edges = cv2.convertScaleAbs(edges)

        return edges
    
    @staticmethod
    def openCV_Canny(image: np.ndarray, low_threshold: float, high_threshold: float) -> np.ndarray:
        """
        Applies Canny edge detection using OpenCV.

        Parameters
        ----------
        image : np.ndarray
            Input grayscale image.
        low_threshold : float
            Lower bound for hysteresis thresholding.
        high_threshold : float
            Upper bound for hysteresis thresholding.
        Returns : np.ndarray
            Binary image with detected edges.
        """
        
        print(f"Applying OpenCV Canny with low_threshold={low_threshold}, high_threshold={high_threshold}")
        # Apply Canny edge detection
        edges = cv2.Canny(image, low_threshold, high_threshold)

        return edges