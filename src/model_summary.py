"""Print a text description of a saved Keras model from the models/ folder.

Usage (from the repository root):
    python src/model_summary.py                      # most recently saved model in models/
    python src/model_summary.py models/base31.h5     # a specific model
"""

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

DOWNLOAD_INSTRUCTIONS = f"""
Trained models are too large to store in this repository, so models/ is empty
after cloning. To get a model:

  1. Download a pretrained model from the repository's Releases page:
         https://github.com/isoh375/agricultural-vision/releases
     and place the file (or unzipped folder) in:
         {MODELS_DIR}

  2. Or train one yourself by running notebooks/main_analysis.ipynb, which
     saves its models into models/.

Then run:
    python src/model_summary.py models/<model file or folder>
"""

# Config keys worth showing in the layer-by-layer description, in display order.
CONFIG_KEYS = ["filters", "units", "kernel_size", "pool_size", "strides", "padding", "activation", "rate", "alpha"]


def is_model(path):
    """True if path is a Keras model file or a SavedModel folder."""
    if os.path.isfile(path):
        return path.lower().endswith((".h5", ".keras"))
    return os.path.isfile(os.path.join(path, "saved_model.pb"))


def find_models():
    """Return every saved model under models/, most recently modified first."""
    found = []
    for root, dirs, files in os.walk(MODELS_DIR):
        if is_model(root):
            found.append(root)
            dirs[:] = []  # don't look inside a SavedModel folder
            continue
        found.extend(os.path.join(root, f) for f in files if is_model(os.path.join(root, f)))
    return sorted(found, key=os.path.getmtime, reverse=True)


def describe_layer(layer):
    """One line of the settings that define a layer, e.g. 'filters=32, kernel_size=(3, 3)'."""
    config = layer.get_config()
    parts = []
    for key in CONFIG_KEYS:
        if key in config and config[key] is not None:
            value = config[key]
            if isinstance(value, list):
                value = tuple(value)
            elif isinstance(value, float):
                value = f"{value:g}"
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def output_shape(layer):
    try:
        return str(layer.output_shape)
    except AttributeError:
        return str(layer.output.shape)


def print_layers(model):
    print("\nLayer-by-layer description")
    print("-" * 26)
    for i, layer in enumerate(model.layers, start=1):
        print(f"{i:>3}. {layer.name} ({layer.__class__.__name__})")
        print(f"       output shape: {output_shape(layer)}")
        print(f"       parameters:   {layer.count_params():,}")
        details = describe_layer(layer)
        if details:
            print(f"       settings:     {details}")


def main():
    if len(sys.argv) > 2:
        sys.exit(__doc__)

    if len(sys.argv) == 2:
        model_path = os.path.abspath(sys.argv[1])
        if not os.path.exists(model_path):
            sys.exit(f"Error: model not found: {model_path}\n{DOWNLOAD_INSTRUCTIONS}")
        if not is_model(model_path):
            sys.exit(f"Error: not a Keras model (.h5, .keras or SavedModel folder): {model_path}")
    else:
        models = find_models()
        if not models:
            sys.exit(f"Error: no saved models found in {MODELS_DIR}\n{DOWNLOAD_INSTRUCTIONS}")
        model_path = models[0]

    import tensorflow as tf  # imported late so the errors above appear instantly

    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as error:
        sys.exit(f"Error: could not load {model_path}\n{type(error).__name__}: {error}")

    print(f"Model: {os.path.relpath(model_path, PROJECT_ROOT)}\n")
    model.summary()

    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    total = model.count_params()
    print(f"\nTotal parameters:         {total:,}")
    print(f"Trainable parameters:     {trainable:,}")
    print(f"Non-trainable parameters: {total - trainable:,}")

    print_layers(model)


if __name__ == "__main__":
    main()
