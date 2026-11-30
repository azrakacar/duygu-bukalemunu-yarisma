# 🎭 Duygu Bukalemunu & DeepFace Stüdyosu (Yarışma Sürümü)

Flask, DeepFace, Keras Yapay Sinir Ağı ve HTML/CSS/JavaScript ile geliştirilmiş etkileşimli duygu analizi ve ifade karşılaştırma uygulamasıdır.

## 🌐 Canlı Demo
- **Canlı Uygulama (Render):** https://duygu-bukalemunu-yarisma.onrender.com

## Özellikler
- **Canlı Ayna (Bukalemun):** Kamera veya görsel yükleme üzerinden DeepFace ile yüz duygu analizi yapar; duyguya göre tema, arka plan ve Web Audio API ses tepkilerini günceller.
- **Yüzün Yalan Makinesi (Keras Metin Sinir Ağı):** Girilen metindeki duygu durumunu eğitilmiş Keras Dense sinir ağı ile tahmin eder ve yüz ifadesiyle karşılaştırır; her denemeyi **yazılan cümle**, **yakalanan hal** ve **kısa not** içeren kartlar halinde biriktirir.
- **Hızlı Oyunculuk Yarışması:** Hedef duyguları yakalayarak puan ve hız bonusu üretir; oturum/oyun sonunda stres, gerginlik ve uyku düzenine dair dengeli kapanış notunu sunar.
- **Model Eğitimi, Test ve Değerlendirme Metrikleri:** `train_text_emotion.py` ile veri hazırlama, eğitim, test bölünmesi, `Accuracy`, `Macro F1` ve `Confusion Matrix` çıktıları üretilir ve arayüzde görüntülenir.

## Kurulum ve Çalıştırma
1. Sanal ortamı oluşturun ve aktif edin:
   ```bash
   python -m venv venv
   venv\Scripts\activate
