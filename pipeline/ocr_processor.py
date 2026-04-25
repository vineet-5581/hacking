"""
LAYER 5: OCR Super-Pipeline
Advanced OCR for scanned and low-quality PDFs
"""

import cv2
import numpy as np
import fitz
from typing import Tuple, List, Optional
from dataclasses import dataclass
import pytesseract
from PIL import Image
import io
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class OCRResult:
    """OCR result with confidence"""
    text: str
    confidence: float
    language: str
    processing_steps: List[str]


class OCRProcessor:
    """
    Advanced OCR pipeline for scanned PDFs:
    - Image preprocessing (deskew, denoise, binarization)
    - Multi-language support
    - Confidence scoring
    - Post-processing
    """
    
    def __init__(self, languages: List[str] = None):
        """
        Initialize OCR processor
        
        Args:
            languages: List of language codes (e.g., ['eng', 'spa'])
        """
        self.languages = languages or ['eng']
        self.processing_steps = []
    
    def process_pdf_page(self, pdf_path: str, page_num: int = 0) -> OCRResult:
        """
        Process a PDF page with OCR
        
        Args:
            pdf_path: Path to PDF file
            page_num: Page number to process
            
        Returns:
            OCRResult with extracted text
        """
        try:
            # Convert PDF page to image
            doc = fitz.open(pdf_path)
            page = doc[page_num]
            
            # Render to image with high DPI for better OCR
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better OCR
            img_data = pix.tobytes("ppm")
            
            doc.close()
            
            # Convert to PIL Image
            image = Image.open(io.BytesIO(img_data))
            
            # Process
            return self._process_image(image)
            
        except Exception as e:
            logger.error(f"PDF OCR error: {e}")
            return OCRResult(text="", confidence=0.0, language="", processing_steps=[f"Error: {e}"])
    
    def _process_image(self, image: Image.Image) -> OCRResult:
        """Process image through OCR pipeline"""
        self.processing_steps = []
        
        try:
            # Convert PIL to OpenCV
            img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Step 1: Deskew
            img_cv = self._deskew(img_cv)
            self.processing_steps.append("deskew")
            
            # Step 2: Denoise
            img_cv = self._denoise(img_cv)
            self.processing_steps.append("denoise")
            
            # Step 3: Binarization
            img_cv = self._binarize(img_cv)
            self.processing_steps.append("binarize")
            
            # Step 4: Enhance contrast
            img_cv = self._enhance_contrast(img_cv)
            self.processing_steps.append("enhance_contrast")
            
            # Step 5: OCR
            text, confidence = self._tesseract_ocr(img_cv)
            self.processing_steps.append("tesseract_ocr")
            
            # Step 6: Post-process
            text = self._post_process_text(text)
            self.processing_steps.append("post_process")
            
            return OCRResult(
                text=text,
                confidence=confidence,
                language='+'.join(self.languages),
                processing_steps=self.processing_steps
            )
            
        except Exception as e:
            logger.error(f"Image processing error: {e}")
            return OCRResult(
                text="",
                confidence=0.0,
                language="",
                processing_steps=self.processing_steps + [f"Error: {e}"]
            )
    
    def _deskew(self, img: np.ndarray) -> np.ndarray:
        """
        Deskew image (fix rotation)
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Get contours
            thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]
            coords = np.column_stack(np.where(thresh > 0))
            
            # Calculate angle
            angle = cv2.minAreaRect(cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[1])[2]
            
            # Limit angle
            if angle < -45:
                angle = 90 + angle
            
            if abs(angle) > 45:  # Limit to prevent over-rotation
                angle = 0
            
            # Rotate
            h, w = img.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            
            return rotated
            
        except Exception as e:
            logger.debug(f"Deskew error: {e}")
            return img
    
    def _denoise(self, img: np.ndarray) -> np.ndarray:
        """Denoise image"""
        try:
            # Apply bilateral filter (preserves edges)
            denoised = cv2.bilateralFilter(img, 9, 75, 75)
            
            # Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)
            
            return denoised
            
        except Exception as e:
            logger.debug(f"Denoise error: {e}")
            return img
    
    def _binarize(self, img: np.ndarray) -> np.ndarray:
        """Binarize image (convert to black and white)"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Adaptive thresholding (better for varying lighting)
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
            
            return binary
            
        except Exception as e:
            logger.debug(f"Binarize error: {e}")
            return img
    
    def _enhance_contrast(self, img: np.ndarray) -> np.ndarray:
        """Enhance contrast"""
        try:
            # CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(img)
            
            return enhanced
            
        except Exception as e:
            logger.debug(f"Contrast enhancement error: {e}")
            return img
    
    def _tesseract_ocr(self, img: np.ndarray) -> Tuple[str, float]:
        """
        Run Tesseract OCR
        
        Returns:
            Tuple of (text, confidence)
        """
        try:
            # Convert back to RGB if needed
            if len(img.shape) == 2:
                rgb_img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Configure Tesseract
            config = '--psm 1'  # Automatic page segmentation with OSD
            lang = '+'.join(self.languages)
            
            # Run OCR
            result = pytesseract.image_to_data(
                rgb_img,
                lang=lang,
                config=config,
                output_type='dict'
            )
            
            # Extract text and confidence
            text = ' '.join(result['text'])
            
            # Calculate average confidence
            confidences = [int(c) for c in result['confidence'] if int(c) > 0]
            avg_confidence = np.mean(confidences) / 100.0 if confidences else 0.0
            
            return text, avg_confidence
            
        except Exception as e:
            logger.error(f"Tesseract OCR error: {e}")
            return "", 0.0
    
    def _post_process_text(self, text: str) -> str:
        """Post-process OCR text"""
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Fix common OCR errors
        replacements = {
            '|': 'l',  # Pipe to lowercase L
            '0': 'O',  # Zero to O (context-dependent, be careful)
            'rn': 'm',  # Common OCR error
        }
        
        # Apply only obvious replacements
        for wrong, correct in replacements.items():
            if wrong.lower() != correct.lower():
                text = text.replace(wrong, correct)
        
        return text
