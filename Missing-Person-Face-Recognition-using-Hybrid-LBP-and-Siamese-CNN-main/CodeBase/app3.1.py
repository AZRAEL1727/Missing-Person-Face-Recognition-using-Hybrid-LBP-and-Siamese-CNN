import streamlit as st
import os
import cv2
import shutil
import tempfile
import numpy as np
import time
import torch
from PIL import Image
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model

# Import the functionality from your two scripts
# Note: You'll need to make sure these are in the same directory as this script
from Dectect_Crop import run_model
from Hybrid6 import train_and_save_model, preprocess, extract_lbp_tf, make_siamese_model, find_best_match_in_anchor

# Set page configuration
st.set_page_config(
    page_title="Face Recognition System",
    page_icon="👁️",
    layout="wide"
)

# Create necessary directories if they don't exist
def create_directories():
    os.makedirs("data", exist_ok=True)
    os.makedirs("data/target", exist_ok=True)
    os.makedirs("data/positive", exist_ok=True)
    os.makedirs("data/negative", exist_ok=True)
    os.makedirs("data/temp", exist_ok=True)
    os.makedirs("./training_checkpoints", exist_ok=True)

# Function to process the uploaded video
def process_video(video_path):
    with st.spinner('Processing video and detecting faces...'):
        # Run the detection model on the video
        result = run_model(video_path)
        
        # Display the results
        st.success("Video processing complete!")
        st.write("### Detection Results:")
        for k, v in result.items():
            st.write(f"**{k}:** {v}")
        
        # Check if faces were detected
        if result.get("faces_detected", 0) > 0:
            st.success(f"Successfully detected {result.get('faces_detected')} faces!")
            
            # Display some of the extracted faces
            output_folder = f"data/output_faces_YOLOv8m_face"
            if os.path.exists(output_folder):
                face_files = os.listdir(output_folder)
                if face_files:
                    st.write("### Sample Detected Faces:")
                    # Display up to 5 faces
                    sample_faces = face_files[:5]
                    cols = st.columns(len(sample_faces))
                    
                    for i, face_file in enumerate(sample_faces):
                        face_path = os.path.join(output_folder, face_file)
                        cols[i].image(face_path, caption=face_file, use_column_width=True)
                    
                    # Move all detected faces to the positive folder
                    for face_file in face_files:
                        shutil.copy(
                            os.path.join(output_folder, face_file),
                            os.path.join("data/positive", face_file)
                        )
                    st.success(f"Moved {len(face_files)} faces to the positive folder!")
                else:
                    st.warning("No face images were saved.")
            else:
                st.warning(f"Output folder {output_folder} not found.")
        else:
            st.warning("No faces were detected in the video.")

# Function to handle target image uploads
def process_target_images(uploaded_files):
    if not uploaded_files:
        st.warning("Please upload at least one target image.")
        return False
    
    with st.spinner('Processing target images...'):
        # Clear existing target images
        target_dir = "data/target"
        for file in os.listdir(target_dir):
            if file.endswith(('.jpg', '.jpeg', '.png')):
                os.remove(os.path.join(target_dir, file))
        
        # Save new target images
        for uploaded_file in uploaded_files:
            # Generate a unique filename
            file_name = f"{time.time()}_{uploaded_file.name}"
            file_path = os.path.join(target_dir, file_name)
            
            # Save the uploaded file
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        
        st.success(f"Successfully saved {len(uploaded_files)} target images!")
        
        # Display the target images
        st.write("### Target Images:")
        cols = st.columns(len(uploaded_files))
        for i, uploaded_file in enumerate(uploaded_files):
            cols[i].image(uploaded_file, caption=uploaded_file.name, use_column_width=True)
    
    return True

# Function to run the face verification model
def run_face_verification():
    with st.spinner('Running face verification model...'):
        st.write("### Face Verification Results:")
        
        # Check if there are positive samples and target images
        positive_dir = "data/positive"
        target_dir = "data/target"
        
        positive_files = [f for f in os.listdir(positive_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        target_files = [f for f in os.listdir(target_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        if not positive_files:
            st.error("No faces were detected in the video! Please try again with a different video.")
            return
        
        if not target_files:
            st.error("No target images found! Please upload target images.")
            return
        
        # Try to load the model
        try:
            # Check if the model exists
            if os.path.exists('siamese_lbp_hybrid.h5'):
                st.info("Loading pre-trained model...")
                # Load pre-trained model
                siamese_model = load_model('siamese_lbp_hybrid.h5', 
                                          custom_objects={'L1Dist': L1Dist})
            else:
                st.error("Model file not found! Please train the model first.")
                return
                
            # Run tests for each target image
            for target_file in target_files:
                target_path = os.path.join(target_dir, target_file)
                st.write(f"#### Testing target: {target_file}")
                
                # Use the model to find the best match
                best_match_path, best_score, best_match_set = find_best_match_in_anchor(model, target_image_path)
                
                # Display the result
                st.write(f"Best match found in {best_match_set} set")
                st.write(f"Similarity score: {best_score:.3f}")
                
                # Display the images side by side
                col1, col2 = st.columns(2)
                col1.image(target_path, caption="Target Image", use_column_width=True)
                col2.image(best_match_path, caption=f"Best Match ({best_score:.3f})", use_column_width=True)
                
                # Add a separator
                st.markdown("---")
                
        except Exception as e:
            st.error(f"Error running face verification: {e}")
            st.error("Please ensure all necessary files and models are available.")

# Define L1Dist class to load the model
class L1Dist(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__()
       
    def call(self, input_embedding, validation_embedding):
        return tf.math.abs(input_embedding - validation_embedding)

# Main application
def main():
    # Create necessary directories
    create_directories()
    
    # Title and description
    st.title("Face Recognition System")
    st.markdown("""
    This application allows you to:
    1. Upload a CCTV video for face detection
    2. Upload target images for face verification
    3. Compare detected faces with target images to find matches
    """)
    
    # Create tabs for different functionalities
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Upload Video", 
        "Detect and Crop Faces", 
        "Upload Target Images", 
        "Train Hybrid Model", 
        "Run Face Verification"
    ])

    
    # Tab 1: Upload and process video
    with tab1:
        st.header("Step 1: Upload CCTV Video")
        uploaded_video = st.file_uploader("Choose a CCTV video file", type=["mp4", "avi", "mov"])
        
        if uploaded_video is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_video.read())
                st.session_state.video_path = tmp_file.name  # Save video path in session

            st.video(st.session_state.video_path)
            st.success("Video uploaded successfully!")

    
    # Tab 2: Detect and Crop Faces
    with tab2:
        st.header("Step 2: Detect and Crop Faces from Video")
        
        if 'video_path' not in st.session_state:
            st.warning("Please upload a video first in Step 1.")
        else:
            if st.button("Run Face Detection"):
                with st.spinner('Detecting faces, please wait...'):
                    result = run_model(st.session_state.video_path)
                    st.success("Face detection completed!")
                    st.write("Detection Summary:", result)

    
    # Tab 3: Upload Target Images
    with tab3:
        st.header("Step 3: Upload Target Images")
        
        uploaded_targets = st.file_uploader("Upload target person images", 
                                            type=["jpg", "jpeg", "png"], 
                                            accept_multiple_files=True)
        
        if st.button("Save Target Images", key="save_targets"):
            if uploaded_targets:
                process_target_images(uploaded_targets)
            else:
                st.warning("No target images selected.")
    
    #Tab 4: Train Hybrid Model
    with tab4:
        st.header("Step 4: Train Hybrid Model")
        
        if st.button("Train Model", key="train_model"):
            with st.spinner('Training model, please wait...'):
                train_and_save_model()
                st.success("Model training complete and saved!")

    #Tab 5: Run face verification
    with tab5:
        st.header("Step 5: Run Face Verification")
        
        if st.button("Run Face Verification", key="run_verification"):
            run_face_verification()





if __name__ == "__main__":
    main()