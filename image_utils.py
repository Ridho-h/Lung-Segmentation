import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import io

class ImageUtils:
    def __init__(self, image_size=512):
        self.IMAGE_SIZE = image_size

    def preprocess_image(self, image_pil):
        """
        Mengubah gambar PIL menjadi tensor yang siap untuk model.
        Returns: (tensor, original_resized_array)
        """
        img = image_pil.convert('L') 
        img = img.resize((self.IMAGE_SIZE, self.IMAGE_SIZE))
        img_array = np.array(img)
        img_array = img_array / 255.0
        img_tensor = np.expand_dims(img_array, axis=0)
        img_tensor = np.expand_dims(img_tensor, axis=-1)
        return img_tensor, np.array(img.resize((self.IMAGE_SIZE, self.IMAGE_SIZE)))

    def create_overlay(self, original_img, mask):
        """
        Membuat overlay heatmap mask di atas gambar asli.
        Returns: BytesIO object (image buffer)
        """
        mask = np.squeeze(mask)
        fig, ax = plt.subplots()
        ax.imshow(original_img, cmap='gray')
        ax.imshow(mask, cmap='jet', alpha=0.5) 
        ax.axis('off')
        
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        plt.close(fig)
        return buf