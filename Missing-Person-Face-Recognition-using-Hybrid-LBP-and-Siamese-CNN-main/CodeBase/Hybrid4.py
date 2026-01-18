## removed the repeatition of code ##

# Import dependencies
import cv2
import os
import random
import numpy as np
from matplotlib import pyplot as plt
from skimage.feature import local_binary_pattern

# Import tensorflow dependencies - Functional API
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Layer, Conv2D, Dense, MaxPooling2D, Input, Flatten, Concatenate

# Set GPU growth
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus: 
    tf.config.experimental.set_memory_growth(gpu, True)

# Setup paths
POS_PATH = os.path.join('data', 'positive')
NEG_PATH = os.path.join('data', 'negative')
ANC_PATH = os.path.join('data', 'target')

# LBP parameters
radius = 3
n_points = 8 * radius
METHOD = 'uniform'

# Function to extract LBP features
def extract_lbp_features(image):
    # Convert to grayscale if it's not already
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
        
    # Apply LBP
    lbp = local_binary_pattern(gray, n_points, radius, METHOD)
    
    # Convert back to 3-channel to be compatible with the CNN
    lbp = np.stack([lbp, lbp, lbp], axis=-1)
    
    return lbp

# Preprocessing function
def preprocess(file_path):
    # Read in image from file path
    byte_img = tf.io.read_file(file_path)
    # Load in the image 
    img = tf.io.decode_jpeg(byte_img)
    
    # Preprocessing steps - resizing the image to be 100x100x3
    img = tf.image.resize(img, (100, 100))
    
    # Scale image to be between 0 and 1 
    img = img / 255.0

    # Return image
    return img

# LBP preprocessing using TensorFlow ops
def extract_lbp_tf(img):
    # Convert the tf.Tensor to a NumPy array for OpenCV processing
    img_np = img.numpy()
    
    # Extract LBP features
    lbp_features = extract_lbp_features(img_np)
    
    # Convert back to tensor
    lbp_tensor = tf.convert_to_tensor(lbp_features, dtype=tf.float32)
    
    return lbp_tensor

# Preprocess twin pairs with original and LBP features
def preprocess_twin(input_img, validation_img, label):
    # Get original images
    input_original = preprocess(input_img)
    validation_original = preprocess(validation_img)
    
    # Use tf.py_function to call the Python function for LBP extraction
    input_lbp = tf.py_function(func=extract_lbp_tf, inp=[input_original], Tout=tf.float32)
    validation_lbp = tf.py_function(func=extract_lbp_tf, inp=[validation_original], Tout=tf.float32)
    
    # Ensure the tensor shape is set correctly after py_function
    input_lbp.set_shape(input_original.shape)
    validation_lbp.set_shape(validation_original.shape)
    
    return (input_original, input_lbp, validation_original, validation_lbp, label)

# Create datasets
anchor = tf.data.Dataset.list_files(ANC_PATH+'/*.jpg').take(30)
positive = tf.data.Dataset.list_files(POS_PATH+'/*.jpg').take(30)
negative = tf.data.Dataset.list_files(NEG_PATH+'/*.jpg').take(30)

# Create labelled dataset
anchor_size = tf.data.experimental.cardinality(anchor).numpy()

# Create positive pairs with label 1
positives = tf.data.Dataset.zip((
    anchor, 
    positive, 
    tf.data.Dataset.from_tensor_slices(tf.ones(anchor_size, dtype=tf.float32))
))

# Create negative pairs with label 0
negatives = tf.data.Dataset.zip((
    anchor, 
    negative, 
    tf.data.Dataset.from_tensor_slices(tf.zeros(anchor_size, dtype=tf.float32))
))

# Combine positive and negative pairs
data = positives.concatenate(negatives)

# Build dataloader pipeline
data = data.map(preprocess_twin)
data = data.cache()
data = data.shuffle(buffer_size=1024)

# Training partition
train_data = data.take(round(len(data)*.7))
train_data = train_data.batch(6)
train_data = train_data.prefetch(3)

# Testing partition
test_data = data.skip(round(len(data)*.7))
test_data = test_data.take(round(len(data)*.3))
test_data = test_data.batch(6)
test_data = test_data.prefetch(3)

# Define the L1 distance layer
class L1Dist(Layer):
    def __init__(self, **kwargs):
        super().__init__()
       
    def call(self, input_embedding, validation_embedding):
        return tf.math.abs(input_embedding - validation_embedding)

# Build the hybrid embedding model that processes both original and LBP images
def make_hybrid_embedding():
    # Input for original image
    original_input = Input(shape=(100, 100, 3), name='original_input')
    
    # Input for LBP features
    lbp_input = Input(shape=(100, 100, 3), name='lbp_input')
    
    # Process original image
    # First block for original
    c1_orig = Conv2D(64, (10, 10), activation='relu')(original_input)
    m1_orig = MaxPooling2D(pool_size=(2, 2), padding='same')(c1_orig)
    
    # Second block for original
    c2_orig = Conv2D(128, (7, 7), activation='relu')(m1_orig)
    m2_orig = MaxPooling2D(pool_size=(2, 2), padding='same')(c2_orig)
    
    # Third block for original
    c3_orig = Conv2D(128, (4, 4), activation='relu')(m2_orig)
    m3_orig = MaxPooling2D(pool_size=(2, 2), padding='same')(c3_orig)
    
    # Final embedding block for original
    c4_orig = Conv2D(256, (4, 4), activation='relu')(m3_orig)
    f1_orig = Flatten()(c4_orig)
    
    # Process LBP features
    # First block for LBP
    c1_lbp = Conv2D(64, (10, 10), activation='relu')(lbp_input)
    m1_lbp = MaxPooling2D(pool_size=(2, 2), padding='same')(c1_lbp)
    
    # Second block for LBP
    c2_lbp = Conv2D(128, (7, 7), activation='relu')(m1_lbp)
    m2_lbp = MaxPooling2D(pool_size=(2, 2), padding='same')(c2_lbp)
    
    # Third block for LBP
    c3_lbp = Conv2D(128, (4, 4), activation='relu')(m2_lbp)
    m3_lbp = MaxPooling2D(pool_size=(2, 2), padding='same')(c3_lbp)
    
    # Final embedding block for LBP
    c4_lbp = Conv2D(256, (4, 4), activation='relu')(m3_lbp)
    f1_lbp = Flatten()(c4_lbp)
    
    # Concatenate both feature vectors
    combined = Concatenate()([f1_orig, f1_lbp])
    
    # Final dense layer for combined features
    d1 = Dense(4096, activation='sigmoid')(combined)
    
    return Model(inputs=[original_input, lbp_input], outputs=d1, name='hybrid_embedding')

# Create the embedding model
hybrid_embedding = make_hybrid_embedding()

# Define the Siamese network
def make_siamese_model():
    # Anchor inputs
    input_original = Input(name='input_original', shape=(100, 100, 3))
    input_lbp = Input(name='input_lbp', shape=(100, 100, 3))
    
    # Validation inputs
    validation_original = Input(name='validation_original', shape=(100, 100, 3))
    validation_lbp = Input(name='validation_lbp', shape=(100, 100, 3))
    
    # Generate embeddings
    input_embedding = hybrid_embedding([input_original, input_lbp])
    validation_embedding = hybrid_embedding([validation_original, validation_lbp])
    
    # Calculate distance
    siamese_layer = L1Dist()
    siamese_layer._name = 'distance'
    distances = siamese_layer(input_embedding, validation_embedding)
    
    # Classification layer
    classifier = Dense(1, activation='sigmoid')(distances)
    
    return Model(
        inputs=[input_original, input_lbp, validation_original, validation_lbp],
        outputs=classifier,
        name='SiameseHybridNetwork'
    )

# Create the Siamese model
siamese_model = make_siamese_model()

# Define loss and optimizer
binary_cross_loss = tf.losses.BinaryCrossentropy()
opt = tf.keras.optimizers.Adam(1e-4)

# Set up checkpoints
checkpoint_dir = './training_checkpoints'
checkpoint_prefix = os.path.join(checkpoint_dir, 'ckpt')
checkpoint = tf.train.Checkpoint(opt=opt, siamese_model=siamese_model)

# Define training step
@tf.function
def train_step(batch):
    # Record operations for automatic differentiation
    with tf.GradientTape() as tape:
        # Unpack the batch
        input_original, input_lbp, validation_original, validation_lbp, y = batch
        
        # Forward pass
        yhat = siamese_model([input_original, input_lbp, validation_original, validation_lbp], training=True)
        
        # Calculate loss
        loss = binary_cross_loss(y, yhat)
    
    # Calculate gradients
    grad = tape.gradient(loss, siamese_model.trainable_variables)
    
    # Update weights
    opt.apply_gradients(zip(grad, siamese_model.trainable_variables))
    
    return loss

# Define training loop
from tensorflow.keras.metrics import Precision, Recall

def train(data, EPOCHS):
    for epoch in range(1, EPOCHS+1):
        print('\n Epoch {}/{}'.format(epoch, EPOCHS))
        progbar = tf.keras.utils.Progbar(len(data))
        
        # Create metric objects
        r = Recall()
        p = Precision()
        
        # Loop through batches
        for idx, batch in enumerate(data):
            # Train on batch
            loss = train_step(batch)
            
            # Make predictions for metrics
            input_original, input_lbp, validation_original, validation_lbp, y_true = batch
            yhat = siamese_model([input_original, input_lbp, validation_original, validation_lbp])
            
            # Update metrics
            r.update_state(y_true, yhat)
            p.update_state(y_true, yhat)
            
            # Update progress bar
            progbar.update(idx+1)
        
        # Print metrics
        print(f"Loss: {loss.numpy()}, Recall: {r.result().numpy()}, Precision: {p.result().numpy()}")
        
        # Save checkpoints
        if epoch % 10 == 0:
            checkpoint.save(file_prefix=checkpoint_prefix)

# Train the model
EPOCHS = 30
train(train_data, EPOCHS)

# Save model
siamese_model.save('siamese_lbp_hybrid.h5')

# Function to verify face
def verify_face(model, input_path, anchor_path):
    # Load and preprocess input image
    input_img = preprocess(input_path)
    input_img = tf.expand_dims(input_img, axis=0)
    input_lbp = extract_lbp_tf(input_img[0])
    input_lbp = tf.expand_dims(input_lbp, axis=0)
    
    # Load and preprocess anchor image (target person)
    anchor_img = preprocess(anchor_path)
    anchor_img = tf.expand_dims(anchor_img, axis=0)
    anchor_lbp = extract_lbp_tf(anchor_img[0])
    anchor_lbp = tf.expand_dims(anchor_lbp, axis=0)
    
    # Make prediction
    result = siamese_model.predict([input_img, input_lbp, anchor_img, anchor_lbp])
    
    return result[0][0]

# Function to find the best match across positive and negative sets
def find_best_match_across_datasets(model, target_image_path):
    """
    Compares a target image against both positive and negative sets,
    and returns the one with the highest similarity score.
    
    Args:
        model: Trained Siamese model
        target_image_path: Path to the target image to compare
    """
    # Get images from positive and negative sets
    positive_images = list(tf.data.Dataset.list_files(POS_PATH + '/*.jpg'))
    negative_images = list(tf.data.Dataset.list_files(NEG_PATH + '/*.jpg'))
    
    # Combine all comparison images
    all_comparison_images = positive_images + negative_images
    
    if not all_comparison_images:
        print("Error: No comparison images found.")
        return
    
    # Process target image
    target_img = preprocess(target_image_path)
    target_img_expanded = tf.expand_dims(target_img, axis=0)
    target_lbp = extract_lbp_tf(target_img)
    target_lbp_expanded = tf.expand_dims(target_lbp, axis=0)
    
    best_score = -1
    best_match_path = None
    best_match_img = None
    best_match_set = None
    
    # Compare with all images
    for comparison_path in all_comparison_images:
        # Check which set this image belongs to
        path_str = comparison_path.numpy().decode('utf-8')
        image_set = "Positive" if POS_PATH in path_str else "Negative"
        
        # Process comparison image
        comparison_img = preprocess(comparison_path)
        comparison_img_expanded = tf.expand_dims(comparison_img, axis=0)
        comparison_lbp = extract_lbp_tf(comparison_img)
        comparison_lbp_expanded = tf.expand_dims(comparison_lbp, axis=0)
        
        # Get similarity score
        score = model.predict([
            target_img_expanded, 
            target_lbp_expanded, 
            comparison_img_expanded, 
            comparison_lbp_expanded
        ])[0][0]
        
        # Update best match if current score is higher
        if score > best_score:
            best_score = score
            best_match_path = path_str
            best_match_img = comparison_img
            best_match_set = image_set
    
    # Display results
    plt.figure(figsize=(10, 5))
    
    # Display target image
    plt.subplot(1, 2, 1)
    plt.imshow(target_img)
    plt.title('Target Image')
    plt.axis('off')
    
    # Display best matching image
    plt.subplot(1, 2, 2)
    plt.imshow(best_match_img)
    plt.title(f'Best Match ({best_match_set})\nScore: {best_score:.3f}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('best_match_result.png')
    plt.show()
    
    print(f"Best match found in {best_match_set} set")
    print(f"Similarity score: {best_score:.3f}")
    print(f"Match path: {best_match_path}")
    
    return best_match_path, best_score, best_match_set

# Function to test with random targets
def test_random_targets(num_tests=3):
    """
    Tests multiple random target images and finds their best match
    across both positive and negative sets.
    
    Args:
        num_tests: Number of random tests to perform
    """
    # Get target images
    target_images = list(tf.data.Dataset.list_files(ANC_PATH + '/*.jpg'))
    
    if not target_images:
        print("Error: No target images found.")
        return
    
    # Select random targets for testing
    if len(target_images) > num_tests:
        test_targets = random.sample(target_images, num_tests)
    else:
        test_targets = target_images
    
    # Test each target
    for i, target_path in enumerate(test_targets):
        path_str = target_path.numpy().decode('utf-8')
        print(f"\n=== Test {i+1}/{len(test_targets)}: {os.path.basename(path_str)} ===")
        find_best_match_across_datasets(siamese_model, path_str)

# Function to test with a specific target image
def test_specific_target(target_image_path):
    """
    Tests a specific target image against both positive and negative sets
    
    Args:
        target_image_path: Path to the target image to test
    """
    print(f"\n=== Testing specific target: {target_image_path} ===")
    find_best_match_across_datasets(siamese_model, target_image_path)

# Function to calculate evaluation metrics
def evaluate_model_metrics(model, test_data, threshold=0.5):
    """
    Evaluates the model using accuracy, precision, recall, and F1 score
    
    Args:
        model: Trained Siamese model
        test_data: Test dataset
        threshold: Classification threshold (default: 0.5)
        
    Returns:
        Dictionary containing all metrics
    """
    # Initialize counters
    tp = 0  # True positives
    tn = 0  # True negatives
    fp = 0  # False positives
    fn = 0  # False negatives
    
    # Process all test batches
    for batch in test_data:
        # Unpack the batch
        input_original, input_lbp, validation_original, validation_lbp, y_true = batch
        
        # Make predictions
        y_pred = model.predict([input_original, input_lbp, validation_original, validation_lbp])
        
        # Apply threshold to predictions
        y_pred_binary = [1 if pred > threshold else 0 for pred in y_pred]
        
        # Update counters
        for true, pred in zip(y_true, y_pred_binary):
            if true == 1 and pred == 1:
                tp += 1
            elif true == 0 and pred == 0:
                tn += 1
            elif true == 0 and pred == 1:
                fp += 1
            elif true == 1 and pred == 0:
                fn += 1
    
    # Calculate metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # Create metrics dictionary
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'true_positives': tp,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn
    }
    
    return metrics

# Function to display metrics in a formatted way
def display_metrics(metrics):
    """
    Prints the evaluation metrics in a nicely formatted way
    
    Args:
        metrics: Dictionary of metrics
    """
    print("\n" + "="*50)
    print(" "*15 + "MODEL EVALUATION METRICS")
    print("="*50)
    
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    
    print("\nConfusion Matrix:")
    print(f"               Predicted Positive  Predicted Negative")
    print(f"Actual Positive  {metrics['true_positives']:^18}  {metrics['false_negatives']:^18}")
    print(f"Actual Negative  {metrics['false_positives']:^18}  {metrics['true_negatives']:^18}")
    
    print("\nTotal Samples: {0}".format(
        metrics['true_positives'] + metrics['true_negatives'] + 
        metrics['false_positives'] + metrics['false_negatives']
    ))
    print("="*50)

# Function to visualize metrics
def plot_metrics(metrics):
    """
    Creates visualizations of the evaluation metrics
    
    Args:
        metrics: Dictionary of metrics
    """
    # Bar chart of main metrics
    plt.figure(figsize=(10, 6))
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    metrics_values = [
        metrics['accuracy'], 
        metrics['precision'], 
        metrics['recall'], 
        metrics['f1_score']
    ]
    
    bars = plt.bar(metrics_names, metrics_values, color=['blue', 'green', 'orange', 'red'])
    plt.ylim(0, 1.1)
    plt.title('Model Performance Metrics')
    plt.ylabel('Score')
    
    # Add value labels above bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                 f'{height:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('model_metrics.png')
    plt.show()
    
    # Confusion matrix visualization
    plt.figure(figsize=(8, 6))
    cm = [
        [metrics['true_positives'], metrics['false_negatives']],
        [metrics['false_positives'], metrics['true_negatives']]
    ]
    
    try:
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Predicted Positive', 'Predicted Negative'],
                    yticklabels=['Actual Positive', 'Actual Negative'])
    except ImportError:
        # Fallback if seaborn is not installed
        plt.imshow(cm, cmap='Blues')
        plt.colorbar()
        plt.xticks([0, 1], ['Predicted Positive', 'Predicted Negative'])
        plt.yticks([0, 1], ['Actual Positive', 'Actual Negative'])
        for i in range(2):
            for j in range(2):
                plt.text(j, i, str(cm[i][j]), ha='center', va='center')
    
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()

# Function to run the complete evaluation
def run_full_evaluation(model, test_data, threshold=0.5):
    """
    Performs full model evaluation and displays results
    
    Args:
        model: Trained Siamese model
        test_data: Test dataset
        threshold: Classification threshold (default: 0.5)
    """
    print("\nRunning complete model evaluation...")
    
    # Calculate metrics
    metrics = evaluate_model_metrics(model, test_data, threshold)
    
    # Display metrics
    display_metrics(metrics)
    
    # Plot metrics visualizations
    try:
        plot_metrics(metrics)
    except Exception as e:
        print(f"Warning: Could not create visualizations: {e}")
    
    # Return metrics for potential further use
    return metrics

# Function to run complete testing
def run_complete_testing():
    """
    Runs the complete testing process:
    1. Finds best matches for target images
    2. Evaluates model with metrics
    """
    # First, find best matches for some target images
    print("\nFinding best matches for target images...")
    test_random_targets(1)  # Test 3 random target images
    
    # Then, evaluate the model with metrics
    metrics = run_full_evaluation(siamese_model, test_data)
    
    # Save metrics to file
    import json
    with open('model_evaluation_metrics.json', 'w') as f:
        # Convert NumPy values to Python native types for JSON serialization
        serializable_metrics = {k: float(v) if hasattr(v, 'dtype') else v 
                                for k, v in metrics.items()}
        json.dump(serializable_metrics, f, indent=4)
    
    print("\nEvaluation complete! Results saved to 'model_metrics.png', 'confusion_matrix.png', and 'model_evaluation_metrics.json'")

# Main execution block
if __name__ == "__main__":
    # Run the complete testing pipeline
    run_complete_testing()