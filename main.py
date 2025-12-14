import streamlit as st
from PIL import Image
import numpy as np

# Import kelas yang sudah dipisah
from model_handler import ModelHandler
from image_utils import ImageUtils

class LungSegmentationDemo:
    def __init__(self):
        # Konfigurasi Halaman
        st.set_page_config(page_title="Lung Segmentation", layout="wide")
        
        # Inisialisasi Atribut sesuai Diagram
        self.IMAGE_SIZE = 512
        self.MODEL_PATHS = {
            "U-Net": "unet_standard.keras",           
            "U-Net++": "unet_plus_plus_lung_segmentation.keras" 
        }
        self.MODEL_PERFORMANCE = {
            "U-Net": {"DC": "91.4%", "IoU": "84.3%"},
            "U-Net++": {"DC": "95.4%", "IoU": "91.3%"}
        }
        
        # Inisialisasi Helper Classes
        self.model_handler = ModelHandler()
        self.image_utils = ImageUtils(image_size=self.IMAGE_SIZE)

    def render_sidebar(self):
        """Menampilkan sidebar konfigurasi dan return model yang dipilih."""
        st.sidebar.header("Model Configuration")
        selected_model_name = st.sidebar.selectbox(
            "Select Model Architecture",
            list(self.MODEL_PATHS.keys())
        )
        
        current_metrics = self.MODEL_PERFORMANCE[selected_model_name]
        st.sidebar.info(f"Running: **{selected_model_name}**")

            
        return selected_model_name

    def handle_file_upload(self, model, selected_model_name):
        """Menangani logika upload, prediksi, dan display."""
        st.markdown(f"Upload a chest X-ray image to see the **{selected_model_name}** model segment the lungs.")
        uploaded_file = st.file_uploader("Choose a chest X-ray...", type=["png", "jpg", "jpeg"])
        
        if uploaded_file is not None:
            # 1. Preprocess menggunakan ImageUtils
            image_pil = Image.open(uploaded_file)
            processed_tensor, resized_original = self.image_utils.preprocess_image(image_pil)
            
            # 2. Run Prediction
            with st.spinner(f"🧠 {selected_model_name} is thinking..."):
                raw_prediction = model.predict(processed_tensor)
                
                # Logic penanganan output (List vs Tensor)
                if isinstance(raw_prediction, list):
                    predicted_mask_tensor = raw_prediction[-1] 
                    st.toast("Deep Supervision detected: Using final layer output.")
                else:
                    predicted_mask_tensor = raw_prediction

                predicted_mask = predicted_mask_tensor[0] 
                predicted_mask = (predicted_mask > 0.5).astype(np.float32)

            # 3. Create Overlay menggunakan ImageUtils
            overlay_image = self.image_utils.create_overlay(resized_original, predicted_mask)

            # 4. Display Results
            st.divider()
            st.header(f"Results: {selected_model_name}")
            
            # Tampilkan Metrics (Hardcoded dari config)
            metrics = self.MODEL_PERFORMANCE[selected_model_name]
            m1, m2, m3 = st.columns([1, 1, 2])
            m1.metric("Avg Dice Coefficient", metrics['DC'])
            m2.metric("Avg IoU Score", metrics['IoU'])
            m3.caption("*Note: Nilai ini adalah performa rata-rata model pada data testing.*")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(image_pil, caption="Original Image", use_container_width=True)
            with col2:
                st.image(predicted_mask, caption=f"Predicted Mask ({selected_model_name})", use_container_width=True, clamp=True)
            with col3:
                st.image(overlay_image, caption="Overlay Result", use_container_width=True)

    def main(self):
        st.title("Lung Segmentation Demo")
        
        # 1. Render Sidebar
        selected_model_name = self.render_sidebar()
        current_model_path = self.MODEL_PATHS[selected_model_name]
        
        # 2. Load Model menggunakan ModelHandler
        model = self.model_handler.load_segmentation_model(current_model_path)
        
        # 3. Handle Logic Utama
        if model:
            self.handle_file_upload(model, selected_model_name)
        else:
            st.warning("Model could not be loaded. Please check .keras files.")

# --- Entry Point ---
if __name__ == "__main__":
    app = LungSegmentationDemo()
    app.main()