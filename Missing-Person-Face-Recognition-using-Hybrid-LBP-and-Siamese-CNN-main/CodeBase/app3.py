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

# Update import to use the proper file and functions
# Make sure the file is renamed to match our implementation
# The new file should be saved as Hybrid6.py with our modified code
from Hybrid7 import (
    train_and_save_model, 
    preprocess, 
    extract_lbp_tf, 
    find_best_match_for_target,
    find_matching_targets_for_anchor
)

# Set page configuration
st.set_page_config(
    page_title="Face Recognition System",
    page_icon="👁️",
    layout="wide"
)

# Create necessary directories if they don't exist
def create_directories():
    os.makedirs("data", exist_ok=True)
    os.makedirs("data/anchor", exist_ok=True)  # Changed from positive to anchor
    os.makedirs("data/target", exist_ok=True)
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
                    
                    # Move all detected faces to the anchor folder (previously positive)
                    for face_file in face_files:
                        shutil.copy(
                            os.path.join(output_folder, face_file),
                            os.path.join("data/anchor", face_file)
                        )
                    st.success(f"Moved {len(face_files)} faces to the anchor folder!")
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
        
        # Check if there are anchor samples and target images
        anchor_dir = "data/anchor"
        target_dir = "data/target"
        
        anchor_files = [f for f in os.listdir(anchor_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        target_files = [f for f in os.listdir(target_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        if not anchor_files:
            st.error("No faces were detected in the video! Please try again with a different video.")
            return
        
        if not target_files:
            st.error("No target images found! Please upload target images.")
            return
        
        # Try to load the model
        try:
            # Check if the model exists
            model_path = 'siamese_lbp_hybrid_target_trained.h5'  # Updated model name
            if os.path.exists(model_path):
                st.info("Loading pre-trained model...")
                # Load pre-trained model
                siamese_model = load_model(model_path, 
                                          custom_objects={'L1Dist': L1Dist})
            else:
                st.error(f"Model file '{model_path}' not found! Please train the model first.")
                return
            
            # Create tabs for two different testing directions
            test_tab1, test_tab2 = st.tabs(["Find Match for Target", "Find Matching Targets for Anchor"])
            
            # Tab 1: Find best anchor match for each target
            with test_tab1:
                st.subheader("Finding best anchor matches for target images")
                
                # Run tests for each target image
                for target_file in target_files:
                    target_path = os.path.join(target_dir, target_file)
                    st.write(f"#### Testing target: {target_file}")
                    
                    # Use the model to find the best match
                    best_match_path, best_score = find_best_match_for_target(
                        siamese_model, target_path)
                    
                    # Display the result
                    st.write(f"Similarity score: {best_score:.3f}")
                    
                    # Display the images side by side
                    col1, col2 = st.columns(2)
                    col1.image(target_path, caption="Target Image", use_column_width=True)
                    col2.image(best_match_path, caption=f"Best Anchor Match ({best_score:.3f})", use_column_width=True)
                    
                    # Add a separator
                    st.markdown("---")
            
            # Tab 2: Find best target matches for each anchor
            with test_tab2:
                st.subheader("Finding best target matches for anchor images")
                
                # Allow user to select an anchor image
                st.write("Select an anchor image to find its matches:")
                
                # Create a dropdown to select anchor image
                selected_anchor = st.selectbox(
                    "Choose an anchor image",
                    options=anchor_files,
                    format_func=lambda x: x
                )
                
                if selected_anchor:
                    anchor_path = os.path.join(anchor_dir, selected_anchor)
                    st.write(f"#### Testing anchor: {selected_anchor}")
                    
                    # Use the model to find matching targets
                    top_matches = find_matching_targets_for_anchor(
                        siamese_model, anchor_path)
                    
                    # Display the anchor image
                    st.image(anchor_path, caption="Anchor Image", width=200)
                    
                    # Display matching results
                    st.write("#### Top matching target images:")
                    
                    # Create columns for each match
                    num_matches = len(top_matches)
                    if num_matches > 0:
                        match_cols = st.columns(num_matches)
                        
                        for i, (match_path, score, _) in enumerate(top_matches):
                            match_cols[i].image(match_path, caption=f"Match {i+1} ({score:.3f})", use_column_width=True)
                    else:
                        st.write("No matches found.")
                
                # Add a separator
                st.markdown("---")
                
        except Exception as e:
            st.error(f"Error running face verification: {e}")
            st.error("Please ensure all necessary files and models are available.")
            st.exception(e)  # This will show the full traceback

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
    tab1, tab2, tab3 = st.tabs(["Upload Video", "Upload Target Images", "Run Face Verification"])
    
    # Tab 1: Upload and process video
    with tab1:
        st.header("Upload CCTV Video")
        uploaded_video = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov"])
        
        if uploaded_video is not None:
            # Save the uploaded video to a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_video.read())
                video_path = tmp_file.name
            
            # Display the video
            st.video(video_path)
            
            # Process button
            if st.button("Process Video", key="process_video"):
                process_video(video_path)
    
    # Tab 2: Upload target images
    with tab2:
        st.header("Upload Target Images")
        st.write("Upload one or more images of the target person you want to find in the video.")
        
        uploaded_targets = st.file_uploader("Choose target image files", 
                                          type=["jpg", "jpeg", "png"], 
                                          accept_multiple_files=True)
        
        if st.button("Save Target Images", key="save_targets"):
            process_target_images(uploaded_targets)
    
    # Tab 3: Run face verification
    with tab3:
        st.header("Run Face Verification")
        st.write("Compare the detected faces with the target images to find matches.")

        # Train model button with enhanced explanation
        st.info("Note: The model will be trained on target images and will compare against faces detected from the video.")
        if st.button("Train Model", key="train_model"):
            with st.spinner('Training model on target images, please wait...'):
                train_and_save_model()
                st.success("Model training complete and saved as 'siamese_lbp_hybrid_target_trained.h5'!")

        if st.button("Run Face Verification", key="run_verification"):
            run_face_verification()


if __name__ == "__main__":
    main()