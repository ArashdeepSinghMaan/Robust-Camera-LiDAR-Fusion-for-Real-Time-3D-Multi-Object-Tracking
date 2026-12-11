#!/usr/bin/env bash
# PyTorch -> ONNX -> TensorRT FP16 engine. Run on the target Jetson Orin (engines are device-specific).
set -euo pipefail
MODEL=${1:-yolo11n.pt}
IMGSZ=${2:-640}
yolo export model="$MODEL" format=onnx imgsz="$IMGSZ" opset=17 simplify=True
ONNX="${MODEL%.*}.onnx"
/usr/src/tensorrt/bin/trtexec --onnx="$ONNX" --saveEngine="models/${MODEL%.*}_fp16.engine" --fp16 \
    --memPoolSize=workspace:2048 | tee results/metrics/trtexec_$(basename "${MODEL%.*}").log
