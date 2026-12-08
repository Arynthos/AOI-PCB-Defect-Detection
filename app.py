import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import io

# Custom CSS for modern design
st.set_page_config(page_title="AOI Defect Detection System", page_icon="🔍", layout="wide")

st.markdown("""
<style>
    :root {
        --primary-color: #00FF88;
        --background-dark: #0A0A0F;
        --card-bg: #15151E;
        --text-color: #E2E8F0;
    }
    
    .stApp {
        background-color: var(--background-dark);
        color: var(--text-color);
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00FF88, #00A3FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        padding-bottom: 0px;
    }
    
    .sub-header {
        color: #8B949E;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background-color: var(--card-bg);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--primary-color);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    # Load the trained PyTorch model for deployment
    model_path = "model/best.pt"
    return YOLO(model_path)

def main():
    st.markdown('<h1 class="main-header">AOI Defect Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Automated Optical Inspection powered by YOLOv8</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Control Panel")
        confidence = st.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.4, step=0.05)
        
        st.markdown("---")
        st.markdown("### 🔬 Supported Defects")
        st.markdown("""
        * missing_hole
        * mouse_bite
        * open_circuit
        * short
        * spur
        * spurious_copper
        * open
        * short_deeppcb
        * mousebite
        * spur_deeppcb
        * pin_hole
        * copper
        """)
        
    model = load_model()
    
    uploaded_file = st.file_uploader("Upload a PCB Image for Inspection (.jpg, .png)", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        image_bytes = uploaded_file.read()
        img = Image.open(io.BytesIO(image_bytes))
        
        with col1:
            st.markdown("### 📷 Original Scan")
            st.image(img, use_container_width=True)
            
        with col2:
            st.markdown("### 🤖 AI Inspection Results")
            with st.spinner("Analyzing circuitry..."):
                results = model(img, conf=confidence)
                
                # Plot results
                res_img = results[0].plot(line_width=2)
                res_img_rgb = cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB)
                
                st.image(res_img_rgb, use_container_width=True)
                
        st.markdown("---")
        st.markdown("### 📋 Inspection Report")
        
        boxes = results[0].boxes
        num_defects = len(boxes)
        
        m1, m2, m3 = st.columns(3)
        
        with m1:
            color = '#FF3366' if num_defects > 0 else '#00FF88'
            st.markdown(f"""
            <div class="metric-card">
                <div style="color: #8B949E; font-size: 1.1rem; margin-bottom: 0.5rem;">Total Defects Detected</div>
                <div class="metric-value" style="color: {color};">{num_defects}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with m2:
            class_names = [model.names[int(c)] for c in boxes.cls]
            unique_classes = len(set(class_names))
            
            st.markdown(f"""
            <div class="metric-card">
                <div style="color: #8B949E; font-size: 1.1rem; margin-bottom: 0.5rem;">Defect Categories</div>
                <div class="metric-value">{unique_classes}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with m3:
            speed = sum(results[0].speed.values())
            st.markdown(f"""
            <div class="metric-card">
                <div style="color: #8B949E; font-size: 1.1rem; margin-bottom: 0.5rem;">Inference Time</div>
                <div class="metric-value" style="font-size: 2rem; margin-top: 0.5rem;">{speed:.1f}ms</div>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
