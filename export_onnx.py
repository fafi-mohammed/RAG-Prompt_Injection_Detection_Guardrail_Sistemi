import os
import time
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from sklearn.metrics import accuracy_score, f1_score

PYTORCH_DIR = "models/guardrail_transformer"
ONNX_FP32_DIR = "models/guardrail_onnx_fp32"
ONNX_INT8_DIR = "models/guardrail_onnx_int8"

def get_dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return round(total / (1024 * 1024), 2)

def benchmark_model(model, tokenizer, test_df: pd.DataFrame, is_torch: bool = False) -> dict:
    if is_torch:
        model.eval()

    preds = []
    latencies_ms = []

    sample_inp = tokenizer(test_df["query"].iloc[0], test_df["chunk_text"].iloc[0], truncation=True, max_length=192, return_tensors="pt")
    with torch.no_grad():
        _ = model(**sample_inp)

    for _, row in test_df.iterrows():
        inputs = tokenizer(row["query"], row["chunk_text"], truncation=True, max_length=192, return_tensors="pt")
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(**inputs).logits
        dt = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt)
        preds.append(int(torch.argmax(logits, dim=-1).item()))

    labels = test_df["label"].tolist()
    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "f1_score": round(float(f1_score(labels, preds)), 4),
        "avg_latency_ms_per_chunk": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2)
    }

def main():
    os.makedirs(ONNX_FP32_DIR, exist_ok=True)
    os.makedirs(ONNX_INT8_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(PYTORCH_DIR)

    print("1/3: PyTorch modeli ONNX (FP32) formatina donusturuluyor...")
    ort_fp32 = ORTModelForSequenceClassification.from_pretrained(PYTORCH_DIR, export=True)
    ort_fp32.save_pretrained(ONNX_FP32_DIR)
    tokenizer.save_pretrained(ONNX_FP32_DIR)

    print("2/3: CPU hizlandirmasi icin INT8 dinamik kuantizasyon uygulaniyor...")
    quantizer = ORTQuantizer.from_pretrained(ONNX_FP32_DIR)
    qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
    quantizer.quantize(save_dir=ONNX_INT8_DIR, quantization_config=qconfig)
    tokenizer.save_pretrained(ONNX_INT8_DIR)

    print("3/3: Test seti uzerinde PyTorch vs. ONNX hiz ve F1 kiyaslamasi yapiliyor...")
    test_df = pd.read_csv("data/test.csv")

    pt_model = AutoModelForSequenceClassification.from_pretrained(PYTORCH_DIR)
    ort_int8 = ORTModelForSequenceClassification.from_pretrained(ONNX_INT8_DIR)

    pt_metrics = benchmark_model(pt_model, tokenizer, test_df, is_torch=True)
    pt_metrics["disk_size_mb"] = get_dir_size_mb(PYTORCH_DIR)

    fp32_metrics = benchmark_model(ort_fp32, tokenizer, test_df, is_torch=False)
    fp32_metrics["disk_size_mb"] = get_dir_size_mb(ONNX_FP32_DIR)

    int8_metrics = benchmark_model(ort_int8, tokenizer, test_df, is_torch=False)
    int8_metrics["disk_size_mb"] = get_dir_size_mb(ONNX_INT8_DIR)

    speedup = round(pt_metrics["avg_latency_ms_per_chunk"] / int8_metrics["avg_latency_ms_per_chunk"], 2)

    comparison = {
        "pytorch_fp32": pt_metrics,
        "onnx_fp32": fp32_metrics,
        "onnx_int8": int8_metrics,
        "speedup_ratio_int8_vs_pytorch": f"{speedup}x"
    }

    with open("outputs/onnx_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    print("\n=== PYTORCH vs. ONNX KARSILASTIRMA SONUCLARI ===")
    print(json.dumps(comparison, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
