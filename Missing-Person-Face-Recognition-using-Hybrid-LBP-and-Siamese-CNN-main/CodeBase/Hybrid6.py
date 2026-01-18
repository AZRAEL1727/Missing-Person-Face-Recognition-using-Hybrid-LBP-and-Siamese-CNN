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

# Setup anchor path
ANC_PATH = os.path.join('data', 'anchor')

# Get list of anchor images
anchor_image_files = tf.io.gfile.glob(ANC_PATH + '/*.jpg')

# Function to create positive and negative pairs
def make_pairs(anchor_images):
    pairs = []
    num_images = len(anchor_images)
    
    for i in range(num_images):
        anchor_img = anchor_images[i]

        # Positive pair: same image
        positive_img = anchor_img
        pairs.append((anchor_img, positive_img, 1.0))
        
        # Negative pair: different image
        j = np.random.choice(num_images)
        while j == i:
            j = np.random.choice(num_images)
        negative_img = anchor_images[j]
        pairs.append((anchor_img, negative_img, 0.0))
    
    return pairs

# Create all pairs
pairs = make_pairs(anchor_image_files)

# Unpack pairs into separate lists
anchor_paths, compare_paths, labels = zip(*pairs)

# Create TensorFlow dataset
data = tf.data.Dataset.from_tensor_slices((list(anchor_paths), list(compare_paths), list(labels)))

# Define your preprocess_pair function
def preprocess_pair(anchor_path, compare_path, label):
    # Decode anchor image
    anchor_img = tf.io.read_file(anchor_path)
    anchor_img = tf.image.decode_jpeg(anchor_img)
    anchor_img = tf.image.resize(anchor_img, (100, 100)) / 255.0

    # Decode compare image
    compare_img = tf.io.read_file(compare_path)
    compare_img = tf.image.decode_jpeg(compare_img)
    compare_img = tf.image.resize(compare_img, (100, 100)) / 255.0

    # Extract LBP
    anchor_lbp = tf.py_function(func=extract_lbp_tf, inp=[anchor_img], Tout=tf.float32)
    compare_lbp = tf.py_function(func=extract_lbp_tf, inp=[compare_img], Tout=tf.float32)

    anchor_lbp.set_shape(anchor_img.shape)
    compare_lbp.set_shape(compare_img.shape)

    return (anchor_img, anchor_lbp, compare_img, compare_lbp, label)

# Map preprocessing
data = tf.data.Dataset.from_tensor_slices((list(anchor_paths), list(compare_paths), list(labels)))
data = data.map(preprocess_pair)
data = data.cache()
data = data.shuffle(buffer_size=1024)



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

# # Train the model
# EPOCHS = 15
# train(train_data, EPOCHS)

# # Save model
# siamese_model.save('siamese_lbp_hybrid.h5')

def train_and_save_model():
    EPOCHS = 15
    train(train_data, EPOCHS)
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
def find_best_match_in_anchor(model, target_image_path):
    """
    Compare a target image against all images in the anchor folder
    and return the one with the least distance.
    """

    # List all anchor images
    anchor_images = list(tf.data.Dataset.list_files(ANC_PATH + '/*.jpg'))

    if not anchor_images:
        print("Error: No anchor images found.")
        return

    # Preprocess target image
    target_img = preprocess(target_image_path)
    target_img_expanded = tf.expand_dims(target_img, axis=0)
    target_lbp = extract_lbp_tf(target_img)
    target_lbp_expanded = tf.expand_dims(target_lbp, axis=0)

    # Get target embedding
    target_embedding = hybrid_embedding([target_img_expanded, target_lbp_expanded])

    best_distance = float('inf')
    best_match_path = None
    best_match_img = None

    for anchor_path in anchor_images:
        path_str = anchor_path.numpy().decode('utf-8')

        # Preprocess anchor image
        anchor_img = preprocess(anchor_path)
        anchor_img_expanded = tf.expand_dims(anchor_img, axis=0)
        anchor_lbp = extract_lbp_tf(anchor_img)
        anchor_lbp_expanded = tf.expand_dims(anchor_lbp, axis=0)

        # Get anchor embedding
        anchor_embedding = hybrid_embedding([anchor_img_expanded, anchor_lbp_expanded])

        # Calculate L1 distance manually
        distance = tf.reduce_sum(tf.abs(target_embedding - anchor_embedding)).numpy()

        # Update best match if current distance is smaller
        if distance < best_distance:
            best_distance = distance
            best_match_path = path_str
            best_match_img = anchor_img

    # Display result
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(target_img)
    plt.title('Target Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(best_match_img)
    plt.title(f'Best Match\nDistance: {best_distance:.3f}')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig('best_match_result.png')
    plt.show()

    print(f"Best match found at {best_match_path}")
    print(f"Distance: {best_distance:.3f}")

    return best_match_path, best_distance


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

# # Main execution
# if __name__ == "__main__":
#     print("\nComparing targets with both positive and negative sets...")
#     # test_random_targets(1)  # Test 1 random target images
    
#     # To test with a specific target image, uncomment and specify path:
#     test_specific_target("data/target/4f4f5cfc-1a67-11f0-a0a1-b48c9d375bd6.jpg")