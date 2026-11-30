import json
import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

LABELS = ["happy", "angry", "sad", "surprised", "neutral"]
LABEL_TO_IDX = {label: idx for idx, label in enumerate(LABELS)}

SAMPLE_DATA = [
    # happy
    ("Bugün harika ve enerjik hissediyorum", "happy"),
    ("Çok mutluyum, her şey yolunda gidiyor", "happy"),
    ("Harika bir haber aldım, aşırı sevindim", "happy"),
    ("Süper bir gün, moralim çok yüksek", "happy"),
    ("Bayılıyorum bu atmosfere, şahane", "happy"),
    ("Keyfim yerinde, neşeli hissediyorum", "happy"),
    ("Projemiz çok güzel oldu, coşkuluyum", "happy"),
    ("Güzel bir sürpriz ve büyük sevinç", "happy"),
    ("Harika sonuç aldık, kutlamaya değer", "happy"),
    ("İçim kıpır kıpır, çok keyifli geçiyor", "happy"),
    ("Bugün gerçekten şahane hissediyorum", "happy"),
    ("Çok keyifliyim, harika bir başlangıç oldu", "happy"),

    # angry
    ("Bu duruma aşırı sinir oldum, çok saçma", "angry"),
    ("Bıktım artık bu aksiliklerden, yeter", "angry"),
    ("Berbat bir durum, gerçekten öfkeliyim", "angry"),
    ("Delireceğim şimdi, hiç adil değil", "angry"),
    ("Kızgınım, söylenenler tamamen saygısızca", "angry"),
    ("Tansiyonum çıktı, bu kadar da olmaz", "angry"),
    ("Nefret ediyorum bu karmaşadan ve gürültüden", "angry"),
    ("Çıldıracağım, sürekli aynı hata yapılıyor", "angry"),
    ("Çok öfkeliyim, kimse dinlemiyor", "angry"),
    ("Gıcık kaptım bu tavra, hiç hoş değil", "angry"),
    ("Sinirlerim bozuldu, sabrım kalmadı", "angry"),
    ("Çok kızgınım, haksızlığa gelemiyorum", "angry"),

    # sad
    ("Bugün çok üzgünüm, moralim bozuk", "sad"),
    ("Çok yorgunum ve içimde buruk bir hüzün var", "sad"),
    ("Maalesef istediğimiz gibi olmadı, hayal kırıklığı", "sad"),
    ("Kendimi yalnız ve kırgın hissediyorum", "sad"),
    ("Ağlamak istiyorum, gerçekten çok kötü bir gün", "sad"),
    ("Bitkin düştüm, hiç enerjim kalmadı", "sad"),
    ("Sınav kötü geçti, moralim çok düşük", "sad"),
    ("Hüzünlü bir akşam, içim daralıyor", "sad"),
    ("Beklediğim sonucu alamadım, çok üzüldüm", "sad"),
    ("Yorgunluktan gözlerim kapanıyor, keyifsizim", "sad"),
    ("Kırgınım ama belli etmemeye çalışıyorum", "sad"),
    ("İçimde derin bir burukluk ve halsizlik var", "sad"),

    # surprised
    ("Oha bunu hiç beklemiyordum, inanılmaz", "surprised"),
    ("Nasıl yani, gerçekten mi bu?", "surprised"),
    ("Vay canına, bir anda her şey değişti", "surprised"),
    ("Şok oldum, beklemediğim bir sürprizdi", "surprised"),
    ("İnanamıyorum, böyle bir şey nasıl olur", "surprised"),
    ("Acayip şaşırdım, hiç tahmin etmezdim", "surprised"),
    ("Gerçekten mi, bu kadar hızlı mı bitti", "surprised"),
    ("Böyle bir dönüş beklemiyordum, şaşkınım", "surprised"),
    ("Aman Allah'ım, bu ne büyük sürpriz", "surprised"),
    ("Gözlerime inanamıyorum, çok şaşırtıcı", "surprised"),
    ("Hiç aklıma gelmezdi, şoktayım", "surprised"),
    ("Bu nasıl bir sürpriz böyle, hayret ettim", "surprised"),

    # neutral
    ("Toplantı saat üçte başlayacak", "neutral"),
    ("Dosyayı klasöre kaydettim", "neutral"),
    ("Bugün hava parçalı bulutlu görünüyor", "neutral"),
    ("Sunumun ikinci slaydına geçiyoruz", "neutral"),
    ("Kütüphaneden iki kitap aldım", "neutral"),
    ("Saat dokuzda derse gireceğim", "neutral"),
    ("Listeyi güncelledim ve kontrol ettim", "neutral"),
    ("Otobüs durağa yaklaşıyor", "neutral"),
    ("Raporun taslağı hazırlandı", "neutral"),
    ("Bilgisayarı yeniden başlattım", "neutral"),
    ("Notları deftere yazdım", "neutral"),
    ("Sıradaki maddeye geçebiliriz", "neutral"),
]


def _to_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    return obj


def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\wçğıöşü\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset():
    json_path = os.path.join("data", "text_emotions.json")
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        items = [
            (row["text"], row["label"])
            for row in raw
            if row.get("text") and row.get("label") in LABEL_TO_IDX
        ]
        if len(items) >= 25:
            return items, "data/text_emotions.json"
    return SAMPLE_DATA, "built-in-tr-emotion-dataset"


def build_and_train(output_dir: str = "model_artifacts"):
    os.makedirs(output_dir, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    dataset, source_name = load_dataset()
    texts = [clean_text(t) for t, _ in dataset]
    labels = np.array([LABEL_TO_IDX[lbl] for _, lbl in dataset], dtype=np.int32)

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=1200,
        lowercase=False,
    )
    x_train = vectorizer.fit_transform(x_train_raw).toarray().astype(np.float32)
    x_test = vectorizer.transform(x_test_raw).toarray().astype(np.float32)

    model = keras.Sequential([
        layers.Input(shape=(x_train.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(len(LABELS), activation="softmax"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=35,
        batch_size=8,
        verbose=0,
    )

    test_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(test_probs, axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(LABELS)))).tolist()
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    model_path = os.path.join(output_dir, "text_emotion_model.keras")
    vocab_path = os.path.join(output_dir, "vectorizer.json")
    metrics_path = os.path.join(output_dir, "metrics.json")

    model.save(model_path)

    vocab_data = {
        "vocabulary_": {str(k): int(v) for k, v in vectorizer.vocabulary_.items()},
        "idf_": [float(x) for x in vectorizer.idf_.tolist()],
        "ngram_range": [int(x) for x in vectorizer.ngram_range],
    }
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab_data, f, ensure_ascii=False)

    metrics_payload = {
        "ok": True,
        "model_name": "TF-IDF + Keras Dense NN (Metin Duygu Ağı)",
        "dataset_source": str(source_name),
        "total_samples": int(len(dataset)),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "epochs": 35,
        "test_accuracy": float(round(acc * 100, 2)),
        "test_macro_f1": float(round(macro_f1 * 100, 2)),
        "final_train_acc": float(round(float(history.history["accuracy"][-1]) * 100, 2)),
        "final_val_acc": float(round(float(history.history["val_accuracy"][-1]) * 100, 2)),
        "labels": list(LABELS),
        "confusion_matrix": [[int(cell) for cell in row] for row in cm],
        "classification_report": _to_json_safe(report),
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    print(
        f"Eğitim tamamlandı | Test Accuracy: %{metrics_payload['test_accuracy']} | "
        f"Macro F1: %{metrics_payload['test_macro_f1']}"
    )
    return metrics_payload


if __name__ == "__main__":
    build_and_train("model_artifacts")