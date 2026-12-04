"""
systems/transformer.py ― Transformer Encoder（自己注意で動画全体を見る）

使い方: python train.py --system transformer --modality visual --seed 0
自分のモデルは systems/{自分のシステム名}.py に作る（このファイルは EI 担当）

ファインチューニングへの渡し方の決まり（encode / head）
  encode(X, M) → （バッチ, 秒数, 128）
  head = nn.Linear(128, 1) だけ（後ろに sigmoid などの関数は入れない）
  forward(X, M) = head(encode(X, M)) の値をそのまま返す

モダリティごとの設定
  このファイル単体（SYSTEM=transformer）は改善前の設定（BASE）のまま。比較の基準にする
  モダリティごとの設定は systems/transformer_{visual,audio,text}.py に書く（make(設定, modality=...)）
  例: python train.py --system transformer_text --modality text --seed 0
  ファイルと違う --modality を指定すると、学習の最初で止まる
"""
import math

import torch
import torch.nn as nn

from train import batches

D_MODEL = 128  # Transformer の幅（encode の出力が128次元という決まりのため、全モダリティで固定）
N_HEAD = 4  # 注意のヘッド数（D_MODEL を割り切れる数）
D_FF = 256  # 各層の全結合の幅
CLIP = 1.0  # 勾配クリッピングの上限（lr=1e-3 固定でも暴れにくくする）

# モダリティごとに変えてよい設定。この値のままなら、今までと同じモデル（best.pt もそのまま読める）
BASE = dict(
    n_layers=2,  # 層の数
    dropout=0.1,
    in_norm=False,  # True：入力を √128 倍する代わりに LayerNorm で大きさをそろえる
    conv=False,  # True：前後1秒を混ぜる畳み込みを足す
)


def positional_encoding(T, d, dev):
    """sin/cos の位置エンコーディング（T, d）。秒数に合わせて毎回作るので最大長を決めなくてよい"""
    pos = torch.arange(T, device=dev, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=dev, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=dev)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class HighlightTransformer(nn.Module):
    def __init__(self, in_dim, cfg=None):
        super().__init__()
        unknown = set(cfg or {}) - set(BASE)
        if unknown:
            raise ValueError(f"知らない設定です: {sorted(unknown)}（使えるのは {sorted(BASE)}）")
        c = {**BASE, **(cfg or {})}
        self.inp = nn.Linear(in_dim, D_MODEL)
        # 既定（False）のときは層を作らない → 重みの名前と数が今までと同じになる
        self.in_norm = nn.LayerNorm(D_MODEL) if c["in_norm"] else None
        self.conv = nn.Conv1d(D_MODEL, D_MODEL, 3, padding=1) if c["conv"] else None
        self.drop = nn.Dropout(c["dropout"])
        layer = nn.TransformerEncoderLayer(D_MODEL, N_HEAD, D_FF, c["dropout"],
                                           batch_first=True, norm_first=True)  # Pre-LN：学習が安定しやすい
        self.encoder = nn.TransformerEncoder(layer, c["n_layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D_MODEL)  # Pre-LN は最後の出力が正規化されないので、ここで正規化
        self.head = nn.Linear(D_MODEL, 1)

    def encode(self, X, M):
        # X:（バッチ, 秒数, 768） M:（バッチ, 秒数） 本物の秒が True
        h = self.inp(X)
        h = self.in_norm(h) if self.in_norm is not None else h * math.sqrt(D_MODEL)
        h = h + positional_encoding(X.shape[1], D_MODEL, X.device)
        if self.conv is not None:
            h = h * M.unsqueeze(-1)  # 詰め物の秒を0にする（畳み込みで混ざらないように）
            h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)  # 前後1秒を混ぜて足す
        h = self.encoder(self.drop(h), src_key_padding_mask=~M)  # 詰め物（False）は注意の対象から外す
        return self.norm(h)  # （バッチ, 秒数, 128）

    def forward(self, X, M):
        return self.head(self.encode(X, M)).squeeze(-1)  # （バッチ, 秒数）。head の値をそのまま返す（sigmoid なし）


def make(cfg=None, modality=None):
    """設定とモダリティから build_model と train_one_epoch を作る（モダリティ別ファイル用）"""

    def build_model(in_dim):
        return HighlightTransformer(in_dim, cfg)

    def train_one_epoch(model, data, opt, args, dev, rng):
        if modality and args.modality != modality:
            raise ValueError(f"このシステムは {modality} 用です（--modality {args.modality} が指定された）")
        model.train()
        total, n = 0.0, 0
        for _, X, Y, M in batches(data, args.batch_size, dev, rng):
            P = model(X, M)
            loss = ((P - Y) ** 2)[M].mean()  # 詰め物の秒は除いて平均二乗誤差
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            total += loss.item(); n += 1
        return total / n

    return build_model, train_one_epoch


build_model, train_one_epoch = make()  # SYSTEM=transformer のときは今までの設定（改善前の基準）
