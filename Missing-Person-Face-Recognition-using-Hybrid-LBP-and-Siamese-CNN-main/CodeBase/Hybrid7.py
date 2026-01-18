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
ANC_PATH = os.path.join('data', 'anchor')
TARGET_PATH = os.path.join('data', 'target')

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

# MODIFIED: Load all images from the target and anchor paths
# We're using target images for training and anchor images for testing
target_images = tf.data.Dataset.list_files(TARGET_PATH+'/*.jpg').take(60)
anchor_images = tf.data.Dataset.list_files(ANC_PATH+'/*.jpg').take(30)

# MODIFIED: Create dataset pairs from target images (now our training set)
target_size = tf.data.experimental.cardinality(target_images).numpy()

# Function to create random pairs
def create_pairs(base_ds, comparison_ds, num_pairs, label):
    """Create random pairs with specified label"""
    # Convert to list for easier manipulation
    base_list = list(base_ds.as_numpy_iterator())
    comparison_list = list(comparison_ds.as_numpy_iterator())
    
    pairs = []
    for _ in range(num_pairs):
        # Randomly select images from each dataset
        base_sample = random.choice(base_list)
        comparison_sample = random.choice(comparison_list)
        pairs.append((base_sample, comparison_sample, label))
    
    return pairs

# Create positive and negative pairs using target images
# For training, we create pairs within the target set
# Positive pairs would ideally be different images of the same person
# For this example, we'll create pairs randomly since we don't have identity labels
positive_pairs = create_pairs(target_images, target_images, target_size, 1.0)
negative_pairs = create_pairs(target_images, target_images, target_size, 0.0)

# Combine all pairs
all_pairs = positive_pairs + negative_pairs
random.shuffle(all_pairs)  # Shuffle to mix positive and negative pairs

# Convert to tensor dataset
pair_dataset = tf.data.Dataset.from_tensor_slices(
    ([p[0] for p in all_pairs], [p[1] for p in all_pairs], [p[2] for p in all_pairs])
)

# Map the preprocessing function to each pair
data = pair_dataset.map(preprocess_twin)
data = data.cache()
data = data.shuffle(buffer_size=1024)

# Training partition
train_data = data.take(round(len(all_pairs)*.7))
train_data = train_data.batch(6)
train_data = train_data.prefetch(3)

# Testing partition
test_data = data.skip(round(len(all_pairs)*.7))
test_data = test_data.take(round(len(all_pairs)*.3))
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

def train_and_save_model():
    EPOCHS = 15
    train(train_data, EPOCHS)
    siamese_model.save('siamese_lbp_hybrid_target_trained.h5')  # Updated model name

# MODIFIED: Function to find the best match in the anchor set for a given target image
def find_best_match_for_target(model, target_image_path):
    """
    Compares a target image against all images in the anchor set,
    and returns the one with the highest similarity score.
    
    Args:
        model: Trained Siamese model
        target_image_path: Path to the target image to compare
    """
    # Get images from the anchor set
    anchor_images = list(tf.data.Dataset.list_files(ANC_PATH + '/*.jpg'))
    
    if not anchor_images:
        print("Error: No anchor images found.")
        return
    
    # Process target image
    target_img = preprocess(target_image_path)
    target_img_expanded = tf.expand_dims(target_img, axis=0)
    target_lbp = extract_lbp_tf(target_img)
    target_lbp_expanded = tf.expand_dims(target_lbp, axis=0)
    
    best_score = -1
    best_match_path = None
    best_match_img = None
    
    # Compare with all images in the anchor set
    for comparison_path in anchor_images:
        # Process comparison image
        path_str = comparison_path.numpy().decode('utf-8')
        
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
    plt.title(f'Best Match\nScore: {best_score:.3f}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('best_match_result.png')
    plt.show()
    
    print(f"Similarity score: {best_score:.3f}")
    print(f"Match path: {best_match_path}")
    
    return best_match_path, best_score

# MODIFIED: Function to test with random targets
def test_random_targets(num_tests=3):
    """
    Tests multiple random target images against the anchor image set
    
    Args:
        num_tests: Number of random tests to perform
    """
    # Get target images
    target_images = list(tf.data.Dataset.list_files(TARGET_PATH + '/*.jpg'))
    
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
        find_best_match_for_target(siamese_model, path_str)

# ADDED: Function to test with an anchor image against target set
def find_matching_targets_for_anchor(model, anchor_image_path):
    """
    Compares an anchor image against all images in the target set,
    and shows the most similar ones.
    
    Args:
        model: Trained Siamese model
        anchor_image_path: Path to the anchor image to compare
    """
    # Get images from the target set
    target_images = list(tf.data.Dataset.list_files(TARGET_PATH + '/*.jpg'))
    
    if not target_images:
        print("Error: No target images found.")
        return
    
    # Process anchor image
    anchor_img = preprocess(anchor_image_path)
    anchor_img_expanded = tf.expand_dims(anchor_img, axis=0)
    anchor_lbp = extract_lbp_tf(anchor_img)
    anchor_lbp_expanded = tf.expand_dims(anchor_lbp, axis=0)
    
    # Store scores for all target images
    results = []
    
    # Compare with all images in the target set
    for target_path in target_images:
        # Process target image
        path_str = target_path.numpy().decode('utf-8')
        
        target_img = preprocess(target_path)
        target_img_expanded = tf.expand_dims(target_img, axis=0)
        target_lbp = extract_lbp_tf(target_img)
        target_lbp_expanded = tf.expand_dims(target_lbp, axis=0)
        
        # Get similarity score
        score = model.predict([
            anchor_img_expanded, 
            anchor_lbp_expanded, 
            target_img_expanded, 
            target_lbp_expanded
        ])[0][0]
        
        results.append((path_str, score, target_img))
    
    # Sort by similarity score (highest first)
    results.sort(key=lambda x: x[1], reverse=True)
    
    # Display top 3 matches (or all if less than 3)
    num_to_display = min(3, len(results))
    
    plt.figure(figsize=(12, 4))
    
    # Display anchor image
    plt.subplot(1, num_to_display+1, 1)
    plt.imshow(anchor_img)
    plt.title('Anchor Image')
    plt.axis('off')
    
    # Display top matches
    for i in range(num_to_display):
        plt.subplot(1, num_to_display+1, i+2)
        plt.imshow(results[i][2])
        plt.title(f'Match {i+1}\nScore: {results[i][1]:.3f}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('top_matches_result.png')
    plt.show()
    
    print("\nTop matches:")
    for i in range(num_to_display):
        print(f"{i+1}. Path: {results[i][0]}, Score: {results[i][1]:.3f}")
    
    return results[:num_to_display]

# Function to test with random anchor images
def test_random_anchors(num_tests=3):
    """
    Tests multiple random anchor images against the target image set
    
    Args:
        num_tests: Number of random tests to perform
    """
    # Get anchor images
    anchor_images = list(tf.data.Dataset.list_files(ANC_PATH + '/*.jpg'))
    
    if not anchor_images:
        print("Error: No anchor images found.")
        return
    
    # Select random anchors for testing
    if len(anchor_images) > num_tests:
        test_anchors = random.sample(anchor_images, num_tests)
    else:
        test_anchors = anchor_images
    
    # Test each anchor
    for i, anchor_path in enumerate(test_anchors):
        path_str = anchor_path.numpy().decode('utf-8')
        print(f"\n=== Test {i+1}/{len(test_anchors)}: {os.path.basename(path_str)} ===")
        find_matching_targets_for_anchor(siamese_model, path_str)

# Main execution
if __name__ == "__main__":
    print("\nTraining model on target images...")
    train_and_save_model()
    
    print("\nTesting anchor images against target set...")
    test_random_anchors(2)  # Test 2 random anchor images
    
    print("\nTesting target images against anchor set...")
    test_random_targets(2)  # Test 2 random target images
    
    # To test with a specific anchor image, uncomment and specify path:
    # find_matching_targets_for_anchor(siamese_model, "data/anchor/1a2b3c4d.jpg")
