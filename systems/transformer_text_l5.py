"""
systems/transformer_text_l5.py ― 層の数を試す用（字幕・5層）。本家には入れない（transformer.md 3.5）
使い方: python train.py --system transformer_text_l5 --modality text --seed 0
"""
from systems.transformer import make

CFG = {"in_norm": True, "dropout": 0.3, "n_layers": 5}  # 完成版の設定で層の数だけ変える
build_model, train_one_epoch = make(CFG, modality="text")
