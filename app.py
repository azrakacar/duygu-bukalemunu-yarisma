import base64
import io
import json
import os
import re
import tempfile
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
from deepface import DeepFace

from train_text_emotion import LABELS, build_and_train, clean_text

app = Flask(__name__)
CORS(app)

ARTIFACTS_DIR = "model_artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "text_emotion_model.keras")
VEC_PATH = os.path.join(ARTIFACTS_DIR, "vectorizer.json")
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "metrics.json")

EMOTION_MAP = {
    "happy": "happy",
    "angry": "angry",
    "sad": "sad",
    "surprise": "surprised",
    "surprised": "surprised",
    "neutral": "neutral",
    "fear": "surprised",
    "disgust": "angry",
}

_TEXT_MODEL = None
_VECTORIZER = None
_METRICS_CACHE = None


def _load_vectorizer(vec_path: str) -> TfidfVectorizer:
    with open(vec_path, "r", encoding="utf-8") as f:
        vec_data = json.load(f)

    ngram_range = tuple(vec_data.get("ngram_range", [1, 1]))
    vocab = {k: int(v) for k, v in vec_data["vocabulary_"].items()}

    vec = TfidfVectorizer(
        ngram_range=ngram_range,
        lowercase=False,
        vocabulary=vocab,
    )
    sample_docs = list(vocab.keys()) if vocab else [""]
    vec.fit(sample_docs)

    if "idf_" in vec_data and vec_data["idf_"] is not None:
        idf_arr = np.asarray(vec_data["idf_"], dtype=np.float64)
        if len(idf_arr) == len(vec.vocabulary_):
            vec._tfidf._idf_diag = None
            vec.idf_ = idf_arr

    return vec


def _build_fallback_model(input_dim: int, num_classes: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    return model


def _load_text_model_safely(model_path: str, input_dim: int) -> tf.keras.Model:
    try:
        return tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
    except TypeError:
        return tf.keras.models.load_model(model_path, compile=False)
    except Exception:
        fallback = _build_fallback_model(input_dim=input_dim, num_classes=len(LABELS))
        try:
            fallback.load_weights(model_path)
            return fallback
        except Exception:
            build_and_train(ARTIFACTS_DIR)
            return tf.keras.models.load_model(model_path, compile=False)


def ensure_text_model_loaded():
    global _TEXT_MODEL, _VECTORIZER, _METRICS_CACHE

    if not (
        os.path.exists(MODEL_PATH)
        and os.path.exists(VEC_PATH)
        and os.path.exists(METRICS_PATH)
    ):
        build_and_train(ARTIFACTS_DIR)

    if _VECTORIZER is None:
        _VECTORIZER = _load_vectorizer(VEC_PATH)

    if _TEXT_MODEL is None:
        input_dim = len(_VECTORIZER.vocabulary_)
        _TEXT_MODEL = _load_text_model_safely(MODEL_PATH, input_dim=input_dim)

    if _METRICS_CACHE is None:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            _METRICS_CACHE = json.load(f)

    return _TEXT_MODEL, _VECTORIZER, _METRICS_CACHE


def predict_text_emotion_nn(text: str):
    model, vec, _ = ensure_text_model_loaded()
    cleaned = clean_text(text)

    override_label = None
    if re.search(r"\b(sinirli değil|kızgın değil|öfkeli değil)\b", cleaned):
        override_label = "angry"
    elif re.search(r"\b(mutlu değil|sevinçli değil|neşeli değil)\b", cleaned):
        override_label = "happy"
    elif re.search(r"\b(üzgün değil|kötü değil)\b", cleaned):
        override_label = "sad"

    features = vec.transform([cleaned]).toarray().astype(np.float32)
    probs = model.predict(features, verbose=0)[0]

    scores = {
        label: int(round(float(probs[i]) * 100))
        for i, label in enumerate(LABELS)
    }
    diff = 100 - sum(scores.values())
    top_label = max(scores, key=scores.get)
    scores[top_label] = max(0, scores[top_label] + diff)

    if override_label:
        top_label = override_label
        scores[top_label] = max(scores[top_label], 82)
        total = sum(scores.values())
        if total > 0:
            scores = {k: int(round((v / total) * 100)) for k, v in scores.items()}
            d2 = 100 - sum(scores.values())
            scores[top_label] = max(0, scores[top_label] + d2)

    confidence = int(scores[top_label])
    return top_label, confidence, scores


def decode_base64_image(data_url: str) -> Image.Image:
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url
    image_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    try:
        _, _, metrics = ensure_text_model_loaded()
        return jsonify(metrics)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/analyze-text", methods=["POST"])
def analyze_text():
    try:
        data = request.get_json(silent=True) or {}
        text = (data.get("text") or "").strip()
        if not text:
            return jsonify({"ok": False, "error": "Metin boş olamaz."}), 400

        emotion, confidence, scores = predict_text_emotion_nn(text)
        return jsonify({
            "ok": True,
            "emotion": emotion,
            "confidence": confidence,
            "scores": scores,
            "model": "Keras Dense NN",
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/analyze", methods=["POST"])
def analyze():
    temp_path = None
    try:
        data = request.get_json(silent=True) or {}
        image_data = data.get("image")
        if not image_data:
            return jsonify({"ok": False, "error": "Görüntü verisi bulunamadı."}), 400

        img = decode_base64_image(image_data)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            temp_path = tmp.name
        img.save(temp_path, format="JPEG", quality=85)

        results = DeepFace.analyze(
            img_path=temp_path,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="opencv",
            silent=True,
        )

        face_res = results[0] if isinstance(results, list) and len(results) > 0 else results
        raw_emotions = face_res.get("emotion", {}) or {}

        mapped_scores = {
            "happy": 0.0,
            "angry": 0.0,
            "sad": 0.0,
            "surprised": 0.0,
            "neutral": 0.0,
        }
        for raw_key, val in raw_emotions.items():
            target_key = EMOTION_MAP.get(raw_key.lower())
            if target_key:
                mapped_scores[target_key] += float(val)

        total = sum(mapped_scores.values())
        if total > 0:
            normalized = {k: round((v / total) * 100) for k, v in mapped_scores.items()}
            diff = 100 - sum(normalized.values())
            top_key = max(normalized, key=normalized.get)
            normalized[top_key] = max(0, normalized[top_key] + diff)
        else:
            normalized = {
                "happy": 10,
                "angry": 10,
                "sad": 10,
                "surprised": 10,
                "neutral": 60,
            }
            top_key = "neutral"

        confidence = int(normalized[top_key])

        return jsonify({
            "ok": True,
            "emotion": top_key,
            "confidence": confidence,
            "scores": normalized,
            "raw_dominant": face_res.get("dominant_emotion", top_key),
        })

    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)