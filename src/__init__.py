import os

# Prevent albumentations from attempting remote version checks with socket timeouts
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

