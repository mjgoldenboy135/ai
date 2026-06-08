"""Unit tests for LSTM model components."""
import numpy as np
import pytest
import torch

from models.lstm_model import AttentionLayer, NSELSTMModel, StockDataset


def test_attention_output_shape():
    attn = AttentionLayer(hidden_size=64)
    lstm_out = torch.randn(4, 10, 64)  # batch=4, seq=10, hidden=64
    out = attn(lstm_out)
    assert out.shape == (4, 64)


def test_lstm_model_forward():
    model = NSELSTMModel(input_size=15, hidden_size=32, num_layers=1)
    x = torch.randn(8, 60, 15)  # batch=8, seq=60, features=15
    out = model(x)
    assert out.shape == (8, 1)


def test_stock_dataset_length():
    features = np.random.randn(200, 15).astype(np.float32)
    targets = np.random.randn(200).astype(np.float32)
    ds = StockDataset(features, targets, seq_len=60)
    assert len(ds) == 200 - 60


def test_stock_dataset_item_shapes():
    features = np.random.randn(100, 15).astype(np.float32)
    targets = np.random.randn(100).astype(np.float32)
    ds = StockDataset(features, targets, seq_len=30)
    x, y = ds[0]
    assert x.shape == (30, 15)
    assert y.shape == ()
