import json
from pathlib import Path

import tensorflow as tf
import tf2onnx


PROJECT_ROOT = Path(__file__).resolve().parents[1]

KERAS_MODEL_PATH = PROJECT_ROOT / "best_model_final.keras"
META_PATH = PROJECT_ROOT / "model_meta.json"

MODEL_REPOSITORY = PROJECT_ROOT / "model_repository"
MODEL_NAME = "image_classifier"
ONNX_MODEL_DIR = MODEL_REPOSITORY / MODEL_NAME / "1"
ONNX_MODEL_PATH = ONNX_MODEL_DIR / "model.onnx"
CONFIG_PATH = MODEL_REPOSITORY / MODEL_NAME / "config.pbtxt"


def main():
    ONNX_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    img_size = int(meta.get("img_size", 224))

    model = tf.keras.models.load_model(KERAS_MODEL_PATH, compile=False)

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=[None, img_size, img_size, 3],
                dtype=tf.float32,
                name="input"
            )
        ]
    )
    def model_fn(x):
        return {"output": model(x, training=False)}

    print("Экспорт модели в ONNX...")

    tf2onnx.convert.from_function(
        model_fn,
        input_signature=[
            tf.TensorSpec(
                shape=[None, img_size, img_size, 3],
                dtype=tf.float32,
                name="input"
            )
        ],
        opset=13,
        output_path=str(ONNX_MODEL_PATH),
    )

    output_shape = model.output_shape
    n_classes = int(output_shape[-1])

    config_text = f'''name: "{MODEL_NAME}"
platform: "onnxruntime_onnx"

max_batch_size: 8

input [
  {{
    name: "input"
    data_type: TYPE_FP32
    dims: [ {img_size}, {img_size}, 3 ]
  }}
]

output [
  {{
    name: "output"
    data_type: TYPE_FP32
    dims: [ {n_classes} ]
  }}
]

instance_group [
  {{
    kind: KIND_CPU
  }}
]
'''

    CONFIG_PATH.write_text(config_text, encoding="utf-8")

    print("Готово.")
    print(f"ONNX модель сохранена: {ONNX_MODEL_PATH}")
    print(f"Конфиг Triton сохранён: {CONFIG_PATH}")


if __name__ == "__main__":
    main()