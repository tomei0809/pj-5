"""
systems/transformer_text_l6.py ― 層の数を試す用（字幕・6層）。本家には入れない（transformer.md 3.5）
使い方: python train.py --system transformer_text_l6 --modality text --seed 0
"""
from systems.transformer import make

CFG = {"in_norm": True, "dropout": 0.3, "n_layers": 6}  # 完成版の設定で層の数だけ変える
build_model, train_one_epoch = make(CFG, modality="text")
