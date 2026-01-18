import numpy as np

# Add compatibility for np.object
if not hasattr(np, 'object'):
    np.object = object