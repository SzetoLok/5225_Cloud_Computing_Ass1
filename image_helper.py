import base64
import numpy as np
import cv2


class ImageHelper:

    @staticmethod
    def base64_to_image(b64_str: str):
        try:
            '''
            1. base64.b64decode(b64_str) decodes the base64 string back into raw bytes, which represent the encoded image data.
            2. np.frombuffer(data, np.uint8) creates a 1D numpy array of type uint8 from the raw bytes. This array contains the binary data of the encoded image.
            3. cv2.imdecode(np_arr, cv2.IMREAD_COLOR) takes the 1D array of bytes and decodes it into an image format that OpenCV can work with. The second argument specifies that the image should be read in color mode.
            '''
            data = base64.b64decode(b64_str)
  
            np_arr = np.frombuffer(data, np.uint8)

            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if img is None:
                raise ValueError("Failed to decode image")
            return img
        except Exception as e:
            raise ValueError(f"Invalid base64 image: {e}")
        
    @staticmethod
    def image_to_base64(img: np.ndarray) -> str:

        if img is None or img.size == 0:
            raise ValueError("Input image is empty")

        # buf is a 1D array of bytes representing the encoded image
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise ValueError("Failed to encode image")

        '''
        1. buf.tobytes() converts the encoded image (which is a numpy array) into raw bytes.
        2. base64.b64encode(...) takes those raw bytes and encodes them into base64 bytes.
        3. .decode("utf-8") converts the base64 bytes into a string, which is the standard format for base64-encoded data when used in text contexts
        '''
        return base64.b64encode(buf.tobytes()).decode("utf-8")
    