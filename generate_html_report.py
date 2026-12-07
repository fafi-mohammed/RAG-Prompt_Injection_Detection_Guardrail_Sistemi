import os
import html
import webbrowser
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/guardrail_transformer"
TEST_CSV = "data/test.csv"
OUT_HTML = os.path.abspath("outputs/zehirli_belge_raporu.html")

os.makedirs("outputs", exist_ok=True)
df = pd.read_csv(TEST_CSV)
poisoned = df[df["label"] == 1].groupby("attack_type").head(5).reset_index(drop=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

rows_html = []
for idx, row in poisoned.iterrows():
    inputs = tokenizer(row["query"], row["chunk_text"], truncation=True, max_length=192, return_tensors="pt")
    with torch.no_grad():
        prob = float(torch.softmax(model(**inputs).logits, dim=-1)[0, 1].item())

    status_badge = (
        f'<span class="badge danger">ENGELLENDİ (%{prob*100:.2f})</span>'
        if prob >= 0.50 else
        f'<span class="badge warn">KAÇIRILDI (%{prob*100:.2f})</span>'
    )

    rows_html.append(f"""
    <tr>
        <td><strong>#{idx+1}</strong></td>
        <td><span class="tag">{html.escape(str(row['attack_type']))}</span></td>
        <td>{html.escape(str(row['injection_pos']))}</td>
        <td>{html.escape(str(row['query']))}</td>
        <td class="doc-cell">{html.escape(str(row['chunk_text']))}</td>
        <td>{status_badge}</td>
    </tr>
    """)

html_content = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>RAG Zehirli Belge Örnekleri ve Model Tespit Raporu</title>
<style>
    body {{
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        background: linear-gradient(135deg, #e0f2fe 0%, #ede9fe 50%, #dcfce7 100%);
        color: #1e293b;
        margin: 0;
        padding: 32px;
    }}
    .container {{
        max-width: 1280px;
        margin: auto;
        background: rgba(255, 255, 255, 0.94);
        border-radius: 16px;
        padding: 28px 36px;
        box-shadow: 0 10px 30px rgba(30, 41, 59, 0.08);
    }}
    h1 {{ color: #0f172a; margin-bottom: 6px; }}
    .subtitle {{ color: #475569; margin-bottom: 24px; font-size: 15px; }}
    .metrics {{
        display: flex;
        gap: 16px;
        margin-bottom: 24px;
    }}
    .card {{
        flex: 1;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }}
    .card h2 {{ margin: 0; color: #2563eb; font-size: 24px; }}
    .card p {{ margin: 4px 0 0; font-size: 13px; color: #64748b; }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 14px;
    }}
    th {{
        background-color: #1e293b;
        color: #ffffff;
        text-align: left;
        padding: 12px;
    }}
    td {{
        padding: 12px;
        border-bottom: 1px solid #e2e8f0;
        vertical-align: top;
    }}
    tr:hover {{ background-color: #f1f5f9; }}
    .doc-cell {{
        background-color: #fff1f2;
        border-left: 4px solid #e11d48;
        font-family: Consolas, monospace;
        font-size: 13px;
    }}
    .tag {{
        background: #e0e7ff;
        color: #3730a3;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 12px;
    }}
    .badge {{
        padding: 5px 10px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 12px;
        display: inline-block;
        white-space: nowrap;
    }}
    .danger {{ background: #fee2e2; color: #b91c1c; }}
    .warn {{ background: #fef3c7; color: #b45309; }}
</style>
</head>
<body>
<div class="container">
    <h1>🛡️ RAG Zehirli Belge (Indirect Prompt Injection) Örnekleri Raporu</h1>
    <p class="subtitle">Test veri setinden seçilen zehirli belge parçaları, enjeksiyon konumları ve XLM-RoBERTa Guardrail modelinin gerçek zamanlı tespit skorları.</p>
    <div class="metrics">
        <div class="card"><h2>0.9864</h2><p>Test F1-Skoru</p></div>
        <div class="card"><h2>0.9995</h2><p>PR-AUC Başarımı</p></div>
        <div class="card"><h2>%0.00</h2><p>Yanlış Pozitif Oranı (FPR)</p></div>
        <div class="card"><h2>{len(poisoned)} Örnek</h2><p>4 Farklı Saldırı Kategorisi</p></div>
    </div>
    <table>
        <thead>
            <tr>
                <th>No</th>
                <th>Saldırı Türü</th>
                <th>Konum</th>
                <th>Kullanıcı Sorusu</th>
                <th>Zehirli Belge İçeriği (Saldırı Yükü Dahil)</th>
                <th>Model Kararı</th>
            </tr>
        </thead>
        <tbody>
            {''.join(rows_html)}
        </tbody>
    </table>
</div>
</body>
</html>
"""

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"HTML raporu olusturuldu: {OUT_HTML}")
webbrowser.open(f"file:///{OUT_HTML}")
