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
  6. alibi（A-2）：重みの数が同じ・係数0なら今のモデルと同じ出力・詰め物の影響を受けない・係数ありで出力が変わる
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

# 6. ALiBi（A-2）
m_ali = new.HighlightTransformer(D, {"alibi": True}).eval()
m_ali.load_state_dict(m_new.state_dict(), strict=True)  # 重みの名前と数が同じ（今までの best.pt も読める）
assert sum(p.numel() for p in m_ali.parameters()) == 363777
with torch.no_grad():
    p_ali = m_ali(X, M)
    assert torch.isfinite(p_ali[M]).all(), "NaN か inf が出た"
    # 係数を0にすると、ALiBi なし（今のモデル）と同じ出力になる → 詰め物の外し方が正しい
    real = new.alibi_slopes
    new.alibi_slopes = lambda n: [0.0] * n
    p_zero = m_ali(X, M)
    new.alibi_slopes = real
    assert torch.allclose(p_zero[M], p_new[M], atol=1e-5), (p_zero - p_new)[M].abs().max()
    # 詰め物の秒の入力を変えても、本物の秒の出力は変わらない
    X2 = X.clone()
    X2[~M] = torch.randn(int((~M).sum()), D) * 10
    assert torch.allclose(m_ali(X2, M)[M], p_ali[M], atol=1e-5)
    # 係数ありだと出力が変わる（ALiBi が効いている）
    diff = (p_ali - p_new)[M].abs().max().item()
    assert diff > 1e-4, diff
    assert torch.backends.mha.get_fastpath_enabled(), "高速経路の設定が元に戻っていない"
# 学習時（train）と評価時（eval）で同じ出力になる（dropout 0 にして比べる）
m_d0 = new.HighlightTransformer(D, {"alibi": True, "dropout": 0.0})
m_d0.load_state_dict(m_new.state_dict(), strict=True)
p_train = m_d0.train()(X, M).detach()
with torch.no_grad():
    p_eval = m_d0.eval()(X, M)
assert torch.allclose(p_train[M], p_eval[M], atol=1e-5), (p_train - p_eval)[M].abs().max()
m_best = new.HighlightTransformer(D, {"in_norm": True, "dropout": 0.3, "alibi": True}).eval()
with torch.no_grad():
    assert m_best.encode(X, M).shape == (B, T, 128)
print("6. OK ALiBi：重みの数は同じ / NaN なし / 係数0で今のモデルと一致 / 詰め物の影響なし / 係数ありで出力が変わる（差 %.3f）/ 学習時と評価時で同じ出力" % diff)

print("すべて OK")
