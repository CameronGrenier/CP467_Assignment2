"""
main.py
Main script to execute image processing tasks including interpolation, point operations,
histogram processing, and filtering using both custom implementations and OpenCV functions.

Author: Cameron Grenier
ID: 169069484
Date: 2025-11-08
"""

from pathlib import Path

from src.core.connected_components import ConnectedComponents
from src.utils.image_io import ImageIO
from src.core.edge_detection import EdgeDetection
from src.core.primitive_extraction import PrimitiveExtraction
import cv2



PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "images"
OUTPUT_DIR = PROJECT_ROOT / "output_images"

def main():
    print("Main.py is running...")
    
    # Formatting lines for better console output
    line = "-" * 50
    spacer = "\n"
    separator = "\n" + "=" * 50 + "\n" + "=" * 50 + "\n"
    print(separator)
    
        
    """
    ===================================================================================
    Task 1: Edge Detection
    ===================================================================================
    """
    
    # Load image -----------------------------------------------------------------------
    print("Loading image...")
    img1 = ImageIO.read_image(INPUT_DIR / "img1.tif")
    print(f"Image shape: {img1.shape}, dtype: {img1.dtype}")
    print(line)

    # OpenCV Marr-Hildreth Edge Detection ---------------------------------------------
    print("OpenCV Marr-Hildreth Edge Detection...")
    edges_marr_hildreth = EdgeDetection.openCV_MarrHildreth(img1, sigma=1.1, threshold=22.0)
    print("Edges detected (Marr-Hildreth).")
    ImageIO.write_image(edges_marr_hildreth, OUTPUT_DIR / "task1" / "img1_marr_hildreth.png")
    print(spacer)

    # OpenCV Canny Edge Detection ----------------------------------------------------
    print("OpenCV Canny Edge Detection...")
    edges_canny = EdgeDetection.openCV_Canny(img1, low_threshold=100, high_threshold=200)
    print("Edges detected (Canny).")
    ImageIO.write_image(edges_canny, OUTPUT_DIR / "task1" / "img1_canny.png")
    print(spacer)
    
    print(separator)
    """
    ===================================================================================
    Task 2: Connected Components
    ===================================================================================
    """

    # Connected Components
    print("Connected Components on Marr-Hildreth edges...")
    connected_components = ConnectedComponents.my_connected_components(edges_marr_hildreth)
    print("Connected components extracted.")
    ImageIO.write_image(connected_components, OUTPUT_DIR / "task2" / "img1_connected_marr_hildreth.png")
    print(spacer)
    
    print("Connected Components on Canny edges...")
    connected_components_canny = ConnectedComponents.my_connected_components(edges_canny)
    print("Connected components extracted.")
    ImageIO.write_image(connected_components_canny, OUTPUT_DIR / "task2" / "img1_connected_canny.png")
    print(spacer)
    
    print(separator)
    """
    ===================================================================================
    Task 3: Primitive Extraction
    ===================================================================================
    """
    # # Load image -----------------------------------------------------------------------
    # print("Loading image eye1...")
    # eye1 = ImageIO.read_image(INPUT_DIR / "eye1.tif")
    # eye1 = cv2.cvtColor(eye1, cv2.COLOR_BGR2GRAY)
    # print(f"Image shape: {eye1.shape}, dtype: {eye1.dtype}")
    # print(line)
    
    # # Edge detection
    # blurred = cv2.medianBlur(eye1, 13)
    # edges = cv2.Canny(blurred, 20, 30)
    # ImageIO.write_image(edges, OUTPUT_DIR / "task3" / "eye1_edges.png")
    
    # # Circle Extraction --------------------------------------------------------------

    # print("Extracting circles from Img1...")
    # pupil1 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=30, r_max=55)
    # iris1 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=90, r_max=120)
    # print("Circle extraction completed.")
    # img1Overlay = cv2.cvtColor(eye1.copy(), cv2.COLOR_RGBA2BGR)
    # cv2.circle(img1Overlay, (pupil1[0], pupil1[1]), pupil1[2], (255, 0, 0), 2)  # Pupil in blue
    # cv2.circle(img1Overlay, (iris1[0], iris1[1]), iris1[2], (0, 255, 0), 2)    # Iris in green
    # ImageIO.write_image(img1Overlay, OUTPUT_DIR / "task3" / "eye1_circles.png")
    # print(spacer)
    
    # # Load image -----------------------------------------------------------------------
    # print("Loading image eye2...")
    # eye2 = ImageIO.read_image(INPUT_DIR / "eye2.tif")
    # eye2 = cv2.cvtColor(eye2, cv2.COLOR_BGR2GRAY)
    # print(f"Image shape: {eye2.shape}, dtype: {eye2.dtype}")
    # print(line)
    
    # # Edge detection
    # blurred = cv2.medianBlur(eye2, 13)
    # edges = cv2.Canny(blurred, 20, 30)
    # ImageIO.write_image(edges, OUTPUT_DIR / "task3" / "eye2_edges.png")
    
    # print("Extracting circles from Img2...")
    # pupil2 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=30, r_max=55)
    # iris2 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=90, r_max=120)
    # print("Circle extraction completed.")
    # img2Overlay = cv2.cvtColor(eye2.copy(), cv2.COLOR_RGBA2BGR)
    # cv2.circle(img2Overlay, (pupil2[0], pupil2[1]), pupil2[2], (255, 0, 0), 2)  # Pupil in blue
    # cv2.circle(img2Overlay, (iris2[0], iris2[1]), iris2[2], (0, 255, 0), 2)    # Iris in green
    # ImageIO.write_image(img2Overlay, OUTPUT_DIR / "task3" / "eye2_circles.png")
    # print(spacer)
    
    # # Load image -----------------------------------------------------------------------
    # print("Loading image eye3...")
    # eye3 = ImageIO.read_image(INPUT_DIR / "eye3.tif")
    # eye3 = cv2.cvtColor(eye3, cv2.COLOR_BGR2GRAY)
    # print(f"Image shape: {eye3.shape}, dtype: {eye3.dtype}")
    # print(line)
    
    # # Edge detection
    # blurred = cv2.medianBlur(eye3, 13)
    # edges = cv2.Canny(blurred, 20, 30)
    # ImageIO.write_image(edges, OUTPUT_DIR / "task3" / "eye3_edges.png")

    # print("Extracting circles from Img3...")
    # pupil3 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=30, r_max=55)
    # iris3 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=90, r_max=120)
    # print("Circle extraction completed.")
    # img3Overlay = cv2.cvtColor(eye3.copy(), cv2.COLOR_RGBA2BGR)
    # cv2.circle(img3Overlay, (pupil3[0], pupil3[1]), pupil3[2], (255, 0, 0), 2)  # Pupil in blue
    # cv2.circle(img3Overlay, (iris3[0], iris3[1]), iris3[2], (0, 255, 0), 2)    # Iris in green
    # ImageIO.write_image(img3Overlay, OUTPUT_DIR / "task3" / "eye3_circles.png")
    # print(spacer)
    

    # Load image -----------------------------------------------------------------------
    print("Loading image eye4...")
    eye4 = ImageIO.read_image(INPUT_DIR / "eye4.tif")
    eye4 = cv2.cvtColor(eye4, cv2.COLOR_BGR2GRAY)
    print(f"Image shape: {eye4.shape}, dtype: {eye4.dtype}")
    print(line)
    
    # Edge detection
    blurred = cv2.medianBlur(eye4, 13)
    edges = cv2.Canny(blurred, 20, 30)
    ImageIO.write_image(edges, OUTPUT_DIR / "task3" / "eye4_edges.png")

    print("Extracting circles from Img4...")
    pupil4 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=30, r_max=55)
    iris4 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=90, r_max=120)
    print("Circle extraction completed.")
    img4Overlay = cv2.cvtColor(eye4.copy(), cv2.COLOR_RGBA2BGR)
    cv2.circle(img4Overlay, (pupil4[0], pupil4[1]), pupil4[2], (255, 0, 0), 2)  # Pupil in blue
    cv2.circle(img4Overlay, (iris4[0], iris4[1]), iris4[2], (0, 255, 0), 2)    # Iris in green
    ImageIO.write_image(img4Overlay, OUTPUT_DIR / "task3" / "eye4_circles.png")
    print(spacer)

    # Load image -----------------------------------------------------------------------
    print("Loading image eye5...")
    eye5 = ImageIO.read_image(INPUT_DIR / "eye5.tif")
    eye5 = cv2.cvtColor(eye5, cv2.COLOR_BGR2GRAY)
    print(f"Image shape: {eye5.shape}, dtype: {eye5.dtype}")
    print(line)
    
    # Edge detection
    blurred = cv2.medianBlur(eye5, 13)
    edges = cv2.Canny(blurred, 20, 30)
    ImageIO.write_image(edges, OUTPUT_DIR / "task3" / "eye5_edges.png")

    print("Extracting circles from Img5...")
    pupil5 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=30, r_max=55)
    iris5 = PrimitiveExtraction.my_hough_circle_extractor(edges, r_min=90, r_max=120)
    print("Circle extraction completed.")
    img5Overlay = cv2.cvtColor(eye5.copy(), cv2.COLOR_RGBA2BGR)
    cv2.circle(img5Overlay, (pupil5[0], pupil5[1]), pupil5[2], (255, 0, 0), 2)  # Pupil in blue
    cv2.circle(img5Overlay, (iris5[0], iris5[1]), iris5[2], (0, 255, 0), 2)    # Iris in green
    ImageIO.write_image(img5Overlay, OUTPUT_DIR / "task3" / "eye5_circles.png")
    print(spacer)
    


if __name__ == "__main__":
    main()