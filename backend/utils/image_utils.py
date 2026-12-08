import base64
from io import BytesIO

import cv2
import numpy as np
from PIL import Image


def decode_upload(data):
    """Check format and dimensions before OpenCV allocates the pixel array."""
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Use a JPEG or PNG image.")
            if image.width * image.height > 8_000_000:
                raise ValueError("Image exceeds 8 megapixels.")
            image.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("Cannot read this image.") from error
    try:
        image_bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError("Cannot decode this image.") from error
    if image_bgr is None:
        raise ValueError("Cannot decode this image.")
    return image_bgr


def png_data_url(image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Cannot encode output image.")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")
