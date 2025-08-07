## ocr.py

import cv2
import re
import PIL
from easyocr import Reader

# Fix PIL compatibility
if not hasattr(PIL.Image, 'ANTIALIAS'):
    PIL.Image.ANTIALIAS = PIL.Image.Resampling.LANCZOS

class PlateOCR:
    _pattern = re.compile(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,2}[0-9]{4}$')

    def __init__(self, gpu: bool = False):
        self.reader = Reader(['en'], gpu=gpu)

    def read_text(self, plate_img):
        rgb = cv2.cvtColor(plate_img, cv2.COLOR_BGR2RGB)
        results = self.reader.readtext(rgb)
        best = ('', 0.0)
        for (_, text, conf) in results:
            txt = re.sub(r'[^A-Z0-9]', '', text.upper())
            if self._pattern.match(txt) and conf > best[1]:
                best = (txt, conf)
        return best  # (plate_text, confidence)