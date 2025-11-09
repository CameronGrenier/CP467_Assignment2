"""
This is a helper module for image input/output operations.

Author: Cameron Grenier
ID: 169069484
Date: 2025-10-02
"""

from pathlib import Path
from typing import Union

from PIL import Image
import numpy as np


PathLike = Union[str, Path]


class ImageIO:
    @staticmethod
    def read_image(file_path: PathLike) -> np.ndarray:
        """
        Reads an image from the specified file path and returns it as a NumPy array.
        """
        path = Path(file_path)
        print(f"Reading image from {path}")
        imageAsArray = np.array(Image.open(path))
        return imageAsArray

    @staticmethod
    def write_image(image: np.ndarray, file_path: PathLike) -> None:
        """
        Writes a NumPy array as an image to the specified file path.
        """
        path = Path(file_path)
        print(f"Writing image to {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(path)
        print(f"Image saved to {path}")
        return None
        