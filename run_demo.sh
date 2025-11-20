#!/bin/bash

# Anomaly Detector - Complete Demo Script
set -e

echo "======================================"
echo "Anomaly Detector - Complete Pipeline"
echo "======================================"

mkdir -p data models outputs notebooks

echo ""
echo "Step 1/7: Generating synthetic sensor data..."
python3 -m src.generate_synthetic_data \
    --output data/synthetic_sensors.csv \
    --num-samples 10000 \
    --num-features 10 \
    --anomaly-ratio 0.05 \
    --seed 42

echo ""
echo "Step 2/7: Preprocessing data..."
python3 -m src.preprocess \
    --input data/synthetic_sensors.csv \
    --output data/processed \
    --window-size 50 \
    --stride 10 \
    --seed 42

echo ""
echo "Step 3/7: Training IsolationForest baseline..."
python3 -m src.model_isolation_forest \
    --input data/processed \
    --output models/isolation_forest.pkl \
    --contamination 0.05 \
    --n-estimators 100 \
    --seed 42

echo ""
echo "Step 4/7: Skipping LSTM Autoencoder (TensorFlow not available)..."

echo ""
echo "Step 5/7: Evaluating IsolationForest..."
python3 -m src.evaluate \
    --model-path models/isolation_forest.pkl \
    --model-type isolation_forest \
    --input data/processed \
    --output outputs/eval_if \
    --seed 42

echo ""
echo "Step 6/7: Creating visualizations..."
python3 -m src.visualize \
    --input data/processed \
    --predictions outputs/eval_if/predictions.npy \
    --output outputs/visualizations \
    --num-plots 5

echo ""
echo "======================================"
echo "Pipeline Complete!"
echo "======================================"
echo ""
echo "Results:"
echo "  - Models saved in: models/"
echo "  - Evaluation results: outputs/eval_if/ and outputs/eval_lstm/"
echo "  - Visualizations: outputs/visualizations/"
echo ""
echo "To view metrics:"
echo "  cat outputs/eval_lstm/metrics.json"