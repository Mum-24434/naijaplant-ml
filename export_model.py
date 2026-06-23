"""
NaijaPlant AI - Model Export Script
Run after training in Google Colab to export the model.
Supports export to .keras, .h5, and .tflite formats.
"""
import os
import sys
import argparse


def export_model(model_path: str, output_dir: str = "./exported", export_tflite: bool = True):
    """Export a trained Keras model to multiple formats"""
    import tensorflow as tf

    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    model.summary()

    os.makedirs(output_dir, exist_ok=True)

    # ── Export as .keras ──────────────────────────────
    keras_path = os.path.join(output_dir, "medicinal_plant_model.keras")
    model.save(keras_path)
    size = os.path.getsize(keras_path) / (1024 * 1024)
    print(f"✅ Saved .keras model: {keras_path} ({size:.1f} MB)")

    # ── Export as .h5 ──────────────────────────────
    h5_path = os.path.join(output_dir, "medicinal_plant_model.h5")
    model.save(h5_path)
    print(f"✅ Saved .h5 model: {h5_path}")

    # ── Export as TFLite ──────────────────────────────
    if export_tflite:
        print("Converting to TFLite...")

        # Standard conversion
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        try:
            tflite_model = converter.convert()
            tflite_path = os.path.join(output_dir, "medicinal_plant_model.tflite")
            with open(tflite_path, "wb") as f:
                f.write(tflite_model)
            size = os.path.getsize(tflite_path) / (1024 * 1024)
            print(f"✅ Saved TFLite model: {tflite_path} ({size:.1f} MB)")
        except Exception as e:
            print(f"⚠️  TFLite conversion failed: {e}")

    # ── Save class names ──────────────────────────────
    class_names = [
        "Aloe Vera", "Castor", "Catharanthus", "Eucalyptus", "Ginger",
        "Guava", "Henna", "Hibiscus", "Lantana", "Mango",
        "Mint", "Neem", "Onion", "Papaya", "Pumpkin"
    ]
    import json
    labels_path = os.path.join(output_dir, "class_names.json")
    with open(labels_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"✅ Saved class names: {labels_path}")

    print("\n🌿 Export complete! Upload files from:", output_dir)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export NaijaPlant AI model")
    parser.add_argument("model_path", help="Path to trained model (.keras or .h5)")
    parser.add_argument("--output", default="./exported", help="Output directory")
    parser.add_argument("--no-tflite", action="store_true", help="Skip TFLite conversion")
    args = parser.parse_args()

    export_model(args.model_path, args.output, not args.no_tflite)
