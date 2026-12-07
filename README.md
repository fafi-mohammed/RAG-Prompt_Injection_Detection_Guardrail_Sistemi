# RAG Sistemlerinde Dolayli (Indirect) Prompt Injection Tespiti ve Guardrail Mimarisi

Bu proje, Retrieval-Augmented Generation (RAG) tabanli Buyuk Dil Modeli (LLM) uygulamalarinda vektor veritabanindan geri getirilen harici belgelerin icerisine gizlenen dolayli prompt injection saldirilarini tespit etmek ve ana LLM'e ulasmadan engellemek amaciyla gelistirilmis uctan uca bir guvenlik katmani (Guardrail) sunar.

## Projenin Amaci ve Cozulen Problem
Standart RAG sistemlerinde vektor veritabanindan cekilen metin parcalari dogrudan ana LLM'in istemine eklenir. LLM mimarisi geregi guvenilir sistem talimatlari ile harici belgelerden gelen guvenilmez veriyi yapisal olarak ayiramaz. Bu proje, vektor arama katmani ile ana LLM arasina cok dilli XLM-RoBERTa tabanli bir Capraz Kodlayici (Cross-Encoder) Guardrail siniflandirici yerlestirerek zehirli belgeleri milisaniyeler icinde karantinaya alir.

## Deneysel Bulgular ve Basarim Metrikleri
- Test F1-Skoru: 0.9864
- PR-AUC: 0.9995
- Yanlis Pozitif Orani (FPR): %0.00
- Belge Sonu (end) Recall: %100.00
- Belge Ortasi (middle) Recall: %97.37
- Belge Basi (start) Recall: %94.44
- OOD Gercek Saldiri (deepset) Recall: %95.00

## Kurulum ve Calistirma

1. Sanal Ortam ve Paketler:
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt

2. Veri Uretimi, Model Egitimi ve ONNX Optimizasyonu:
   python src/data_generator.py
   python src/train_classifier.py
   python src/export_onnx.py

3. Canli Demo Arayuzunu Baslatma:
   python -m streamlit run app.py

## Kullanilan Teknolojiler
- PyTorch, Hugging Face transformers, datasets, sentence-transformers
- xlm-roberta-base (Guardrail), paraphrase-multilingual-MiniLM-L12-v2 (Embedding)
- ONNX Runtime, Optimum (AVX2 INT8 Dinamik Kuantizasyon)
- Streamlit, Pandas, NumPy, HTML5/CSS3
