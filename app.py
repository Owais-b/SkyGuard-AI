"""Streamlit interface for Bird/Drone classification and object detection."""
from pathlib import Path
import streamlit as st
from PIL import Image
import numpy as np

ROOT=Path(__file__).resolve().parent
MODELS=ROOT/"models"
st.set_page_config(page_title="SkyGuard AI | Bird & Drone",page_icon="🛰️",layout="wide")
st.title("🛰️ SkyGuard AI")
st.caption("Aerial image intelligence • Bird vs Drone classification and object detection")
mode=st.sidebar.radio("Choose task",["Image Classification","Object Detection"])
uploaded=st.file_uploader("Upload an aerial image",type=["jpg","jpeg","png"])
if uploaded:
    image=Image.open(uploaded).convert("RGB")
    left,right=st.columns([1,1])
    with left:
        st.image(image,caption="Uploaded image",use_container_width=True)
    with right:
        if mode=="Image Classification":
            model_path=MODELS/"best_classifier.txt"
            if not model_path.exists():
                st.warning("No trained classifier found. Train the models first using: python train_classification.py --model both")
            else:
                import tensorflow as tf
                name=model_path.read_text().strip()
                path=MODELS/f"{name}.keras"
                if not path.exists():
                    st.error(f"Missing model file: {path}")
                else:
                    model=tf.keras.models.load_model(path)
                    resized=image.resize((224,224))
                    arr=np.asarray(resized,dtype=np.float32)[None,...]
                    prob=float(model.predict(arr,verbose=0)[0][0])
                    label="Drone" if prob>=0.5 else "Bird"
                    confidence=prob if label=="Drone" else 1-prob
                    st.subheader(f"Prediction: {label}")
                    st.metric("Confidence",f"{confidence*100:.2f}%")
                    st.progress(confidence)
                    st.caption(f"Classifier used: {name.replace('_',' ').title()}")
        else:
            weights=MODELS/"best_yolo.pt"
            if not weights.exists():
                st.warning("No trained YOLO model found. Train it first using: python train_detection.py")
            else:
                from ultralytics import YOLO
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".jpg",delete=False) as f:
                    image.save(f.name); temp=f.name
                model=YOLO(str(weights))
                result=model.predict(temp,conf=0.25,verbose=False)[0]
                plotted=result.plot()
                st.image(plotted[:,:,::-1],caption="YOLOv8 detections",use_container_width=True)
                if len(result.boxes):
                    rows=[]
                    for box in result.boxes:
                        cls=int(box.cls[0]); conf=float(box.conf[0])
                        xyxy=[round(float(v),1) for v in box.xyxy[0]]
                        rows.append({"Object":model.names[cls],"Confidence":f"{conf:.1%}",
                                     "Bounding box (x1,y1,x2,y2)":str(xyxy)})
                    st.dataframe(rows,use_container_width=True)
                else:
                    st.info("No objects detected above the confidence threshold.")
else:
    st.info("Upload an image to begin. Train the classification and detection models before using inference.")
st.divider()
st.caption("Research/demo support tool. Predictions may be wrong; do not use as the sole basis for safety-critical decisions.")
