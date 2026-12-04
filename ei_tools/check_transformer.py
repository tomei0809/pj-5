"""
ei_tools/check_transformer.py ― systems/transformer.py の②③の変更を確かめる（EI 個人用）

使い方（サーバの ~/pj-5 で。GPU はなくても動く）:
    source .venv/bin/activate
    python ei_tools/check_transformer.py

確かめること
  1. 変更前（コミット cfdc6ab）と同じ重みで、出力が一致する（今の best.pt がそのまま使える）
  2. encode の出力が（バッチ, 秒数, 128）、head が Linear(128, 1)
  3. パラメータ数が 363777（入力768次元）
  4. transformer_text を --modality visual で学習しようとすると止まる
  5. in_norm・conv を入れても動き、知らない設定は止まる
"""
import os
import subprocess
import sys
import types
from argparse import Namespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from systems import transformer as new  # noqa: E402
from systems import transformer_text  # noqa: E402

OLD_COMMIT = "cfdc6ab"  # 変更前の transformer.py

torch.manual_seed(0)
B, T, D = 3, 50, 768
X = torch.randn(B, T, D)
M = torch.ones(B, T, dtype=torch.bool)
M[1, 30:] = False  # 詰め物あり
M[2, 10:] = False

# 1. 変更前と出力が一致する
src = subprocess.run(["git", "show", f"{OLD_COMMIT}:systems/transformer.py"],
                     capture_output=True, text=True, check=True).stdout
old = types.ModuleType("transformer_old")
exec(compile(src, "transformer_old.py", "exec"), old.__dict__)
m_old = old.build_model(D).eval()
m_new = new.build_model(D).eval()
m_new.load_state_dict(m_old.state_dict(), strict=True)  # 重みの名前と形が同じなら通る
with torch.no_grad():
    p_old, p_new = m_old(X, M), m_new(X, M)
assert torch.allclose(p_old[M], p_new[M], atol=1e-6), (p_old - p_new).abs().max()
print("1. OK 変更前と出力が一致（最大の差 %.2e）" % (p_old - p_new)[M].abs().max())

# 2. encode / head の形
with torch.no_grad():
    h = m_new.encode(X, M)
assert h.shape == (B, T, 128), h.shape
assert isinstance(m_new.head, torch.nn.Linear) and m_new.head.in_features == 128 and m_new.head.out_features == 1
print("2. OK encode の出力", tuple(h.shape), "/ head =", m_new.head)

# 3. パラメータ数
n = sum(p.numel() for p in m_new.parameters())
assert n == 363777, n
print("3. OK パラメータ数", n)

# 4. モダリティの取り違えで止まる
model = transformer_text.build_model(D)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
try:
    transformer_text.train_one_epoch(model, [], opt, Namespace(modality="visual", batch_size=2), "cpu", None)
    raise AssertionError("止まらなかった")
except ValueError as e:
    print("4. OK 止まった:", e)

# 5. 設定を変えても動く・知らない設定は止まる
m_cfg = new.HighlightTransformer(D, {"in_norm": True, "conv": True, "n_layers": 1, "dropout": 0.3}).eval()
with torch.no_grad():
    assert m_cfg.encode(X, M).shape == (B, T, 128)
try:
    new.HighlightTransformer(D, {"convv": True})
    raise AssertionError("止まらなかった")
except ValueError as e:
    print("5. OK 設定を変えても動く / 知らない設定で止まった:", e)

print("すべて OK")
