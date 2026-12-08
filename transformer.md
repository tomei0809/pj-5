# transformer.md ― Transformer 担当のメモ

`systems/transformer.py` に入れる3つの変更と、その進み具合。

- ① 改善（モダリティごとに精度を上げる）
- ② ファインチューニングの形（encode / head）に合わせる
- ③ モダリティごとにファイルを分ける

進める順番は **② → ③ → ①**。②は形を変えるだけで出力は変わらず、③でモダリティごとに設定を変えられるようにし、①はその設定を1つずつ試す。

**今の状態（2026-12-06）**

| 変更 | 状態 |
| ---- | ---- |
| ② encode / head | 実装済み。自分のリポジトリ（フォーク）には push 済み（fad250b）、チームのリポジトリには未push。サーバの GPU テスト（ジョブ 13730、`transformer_text`）で、3エポック最後まで動き、パラメータ数 363777 を確認（2.2 の 2）。`check_transformer.py`（2.2 の 1）は流したか未確認 |
| ③ モダリティ分割 | 同上 |
| ① 改善 | **字幕は `{"in_norm": True, "dropout": 0.3}` に決めた**（cod で ρ 平均 0.390、基準 0.367。3シードとも基準より高く、安定）。5回試した（2.6「試した結果」）：`conv` は改善せず（0.356）、`in_norm` だけはわずかに良いが不安定（0.374）、`dropout 0.5`（0.387）と `n_layers 3`（0.392）は 0.3・2層と変わらず。今の設定で変えられるものでは約 0.39 で頭打ち。GRU（0.424）との差を埋めるには、モデルの作りを変える必要がありそう。映像・音声はまだ試していない。データは cod（`data_cod/`、train 1,189本・val 142本。8章と同じ）。基準は同じ条件で学習し直した値（ρ 0.367。8章の 0.369 とほぼ同じで、比べてよいことも確認。2.5） |

- **担当**：字幕（暫定）。GRU 担当との合意はまだ（2.3）
- **`systems/transformer_text.py`**：手元は `CFG = {"in_norm": True, "dropout": 0.3}`（決めた設定。未commit）。サーバは最後の試し（`n_layers 3`）のままなので、次に使う前に送り直す。commit するのは一番良い `CFG` が決まってから（2.7）
- **`ja_holdout.txt`**：まだない。チームのリポジトリに入った `ja_exclude.txt` は「プレイ動画でないので人手評価に使わない動画」の一覧で、別のもの（2.4）
- **チームのリポジトリの取り込み**：2026-12-06 に upstream/main を自分の main に merge し、フォークに push（15fc666）。重なるファイルはなく、`transformer*.py` は変わっていない

---

# 1. 行ったこと

## 1.1 ファインチューニング担当への質問と回答（2026-12-04）

②の形はこのままで問題なし。聞いた3点の回答は次のとおり。

- **モダリティの分け方**
  - どのモデルがどのモダリティを担当するかは、学習の2人（自分と GRU 担当）で決める
  - FT 側の条件は、encode が（バッチ, 秒数, 128）、head が `Linear(128, 1)`（後ろに関数なし）であることだけ。モダリティごとに違うモデルが混ざっていてよい
  - 最終的に使うモデルは、`ja_holdout.txt` を外したデータで学習したもの（回答の「--excludelist」は、実際のオプション名 `--exclude_list` のこと）
- **ファイルの分け方**
  - `{モデル名}_{モダリティ}.py` で統一（`gru_text.py` なども）
  - モダリティごとに設定を変えないモデルは、分けずに `gru.py` のままでよい
  - 設定なしの本体（`transformer.py`・`gru.py`）を改善前の基準として残す形にも賛成
  - ファイルと違うモダリティを指定したら止まる仕組みは、ほかのモデルにも入れてほしい
- **渡し方**：モダリティごとに4つ（フォルダの場所・システム名・コミットID・確認用の ρ）。使ったファイルは必ず GitHub に入れる（2.8）

## 1.2 ② encode / head の形にした

`systems/transformer.py` の `forward` の中身を `encode` に移した。

```python
    def encode(self, X, M):
        # X:（バッチ, 秒数, 768） M:（バッチ, 秒数） 本物の秒が True
        ...（入力の射影 → 位置エンコーディング → Transformer Encoder → LayerNorm）
        return self.norm(h)  # （バッチ, 秒数, 128）

    def forward(self, X, M):
        return self.head(self.encode(X, M)).squeeze(-1)  # head の値をそのまま返す（sigmoid なし）
```

- `head` は今までどおり `nn.Linear(128, 1)` だけ。後ろに sigmoid などの関数はない
- 層の名前（`inp`・`encoder`・`norm`・`head`）は変えていない。そのため、これまでの `best.pt` もそのまま読めて、出力も変わらない（はず。2.2 で確かめる）
- もともと sigmoid を使っていないので、②だけなら学習し直さなくてよい（GRU は sigmoid を外すので学習し直しが必要）

## 1.3 ③ モダリティごとにファイルを分けた

| ファイル | 中身 |
| -------- | ---- |
| `systems/transformer.py` | 本体。設定の辞書を受け取ってモデルを作る。単体（`SYSTEM=transformer`）では今までの設定のまま＝改善前の基準 |
| `systems/transformer_visual.py` | 映像用。`CFG` と `make(CFG, modality="visual")` だけ（数行） |
| `systems/transformer_audio.py` | 音声用（同じ形） |
| `systems/transformer_text.py` | 字幕用（同じ形） |

**本体（transformer.py）の仕組み**

- 変えてよい設定を `BASE` にまとめた

  ```python
  BASE = dict(n_layers=2, dropout=0.1, in_norm=False, conv=False)  # 今までの設定
  ```

  | 設定 | 意味 |
  | ---- | ---- |
  | `n_layers` | Transformer の層の数 |
  | `dropout` | dropout の割合 |
  | `in_norm` | True：入力を √128 倍（約11倍）する代わりに LayerNorm で大きさをそろえる |
  | `conv` | True：前後1秒を混ぜる畳み込みを足す |

- `make(設定, modality=...)` が `build_model` と `train_one_epoch` を作る
- `in_norm`・`conv` がオフのときは層そのものを作らない。そのため `SYSTEM=transformer` は今までと同じモデル（パラメータ数 363777）
- 次のときはエラーで止まる
  - ファイルと違う `--modality` を指定したとき（例：`transformer_text` を `--modality visual` で学習）
  - 知らない設定名（打ち間違い）を渡したとき
- `D_MODEL = 128` は全モダリティで固定（encode の出力は128次元という決まり）。`N_HEAD`・`D_FF`・`CLIP` も定数のまま
- `train.py`・`jobs/` などの共通部分は変えていない

**モダリティ別ファイルの中身**（例：transformer_text.py）

```python
from systems.transformer import make

CFG = {}  # 今は本体（transformer.py）と同じ設定。①ではここだけを書き替える
build_model, train_one_epoch = make(CFG, modality="text")
```

- 学習するときは `SYSTEM=` と `MODALITY=` をそろえる（例：`SYSTEM=transformer_text,MODALITY=text`）
- チーム側は、この4つのファイルを pull するだけで使える。ほかのファイルの変更はいらない
- FT 側は `systems.transformer_text` を読み込めば、`build_model(768)` で同じ形のモデルを作り、`best.pt` を読める

## 1.4 確認用のツール `ei_tools/check_transformer.py` を作った

**何のためのものか**

②③の変更で、モデルの中身や予測が変わっていないことを**一度だけ**確かめるためのスクリプト。学習や予測には使わない。

- 個人用（`ei_tools/`）なので、**チームのリポジトリには入れない**
- チーム側の適用には不要（チームは `systems/transformer*.py` を pull するだけ）
- サーバで1回流して「すべて OK」と出れば、それ以降は使わない（`transformer.py` をまた大きく書き替えたときにだけ使う）

**確かめること**

1. 変更前（コミット cfdc6ab の `transformer.py`）と変更後に同じ重みを入れ、出力が一致する → 今の `best.pt` がそのまま使える
2. `encode` の出力が（バッチ, 秒数, 128）、`head` が `Linear(128, 1)`
3. パラメータ数が 363777（入力768次元）
4. `transformer_text` を `--modality visual` で学習しようとすると止まる
5. `in_norm`・`conv` などを入れても動き、知らない設定名では止まる

**使い方**（サーバの `~/pj-5` で。GPU はいらないので、ログインノードでよい）

```bash
cd ~/pj-5
git pull                                  # または scp で systems/transformer*.py と ei_tools/check_transformer.py を送る
source .venv/bin/activate
python ei_tools/check_transformer.py
```

- 最後に「すべて OK」と出ればよい。どこかで止まったら、その番号の確認が失敗している
- 変更前のコードは `git show cfdc6ab:systems/transformer.py` で読むので、サーバのリポジトリにそのコミットが入っている必要がある（`git pull` 済みなら入っている）
- 手元の PC には torch がないので、手元では文法チェック（`python -m py_compile`）だけ通してある

## 1.5 懸念点と対応

| 懸念 | 何が困るか | 対応 |
| ---- | ---------- | ---- |
| `build_model(in_dim)` にモダリティが届かない | 3つとも768次元なので、1つのファイルの中ではモダリティごとに設定を変えられない | ファイルを分けた（1.3） |
| ファイルとモダリティの取り違え | `transformer_text` を `--modality visual` で学習してしまう | `train_one_epoch` の最初で確かめ、違えば止める（1.3） |
| 結果のフォルダ名が重なる | `runs_nojp/transformer_text_text_seed0/` になる | 見た目だけの問題なのでそのまま。渡すときはこのフォルダ名をそのまま伝える |
| 設定を変えると、前の `best.pt` が読めない | 層を足すと重みの名前が変わる | `best.pt` を学習したときの `CFG` と、GitHub に入れる `CFG` を必ず一致させる（2.7） |
| `ja_holdout.txt` がまだない | 学習し直すデータが作れない | チームで同じものを使い、学習側が commit してよい。作る人は確認する（2.4） |
| 共通の `train.py` を直してモダリティを渡す方法もある | 全員のコードに関わる | 変えるなら先に相談（回答でも確認）。今回はしない |

## 1.6 元に戻す方法

| いつ | どうするか |
| ---- | ---------- |
| commit する前 | `git restore systems/transformer.py` と、新しい3ファイルの削除（`rm systems/transformer_visual.py systems/transformer_audio.py systems/transformer_text.py`） |
| commit した後・push する前 | `git reset HEAD~1`（コミットだけ取り消し、ファイルは残る）→ 必要なら上の行 |
| push した後 | `git revert <コミットID>` → push（取り消しのコミットを作る。履歴を書き換えないので、ほかの人に影響しない）。`reset --hard` や `push --force` は使わない |
| transformer.py だけ戻す | `git restore --source=cfdc6ab systems/transformer.py` |

## 1.7 ① 字幕の改善を試した（2026-12-05〜12-08）

### 流れ

| 日付 | やったこと | 結果 |
| ---- | ---------- | ---- |
| 12-05 | サーバで GPU テスト（ジョブ 13730、`SYSTEM=transformer_text`） | 3エポック最後まで動き、パラメータ数 363777（2.2 の 2）。`check_transformer.py`（2.2 の 1）は流したか未確認 |
| 12-06 | チームのリポジトリを取り込んだ（`git merge upstream/main` → フォークに push、15fc666） | 重なるファイルはなく、`transformer*.py` は変わらない |
| 12-06 | 担当を字幕に（暫定） | GRU 担当との合意はまだ（2.3） |
| 12-06 | 試し用のデータ `data_cod/` を作った（2.5） | train 1,189本・val 142本。8章の cod と同じ動画 |
| 12-06 | 基準を学習し直した（ジョブ 13826、`SYSTEM=transformer`） | ρ 0.367（8章は 0.369）。正解の作り方も評価の仕方も8章と同じで、比べてよいことを確認 |
| 12-06〜12-08 | `transformer_text.py` の `CFG` を5通り試した（2.6） | 下の表 |

### 試した設定（cod・字幕）

変えられる4つの設定（`transformer.py` の `BASE`）を、回ごとにどうしたか。太字が、その回で変えたところ。

| 回 | `conv` | `in_norm` | `dropout` | `n_layers` | 前の回から変えたところ | パラメータ数 | OUT |
| -- | ------ | --------- | --------- | ---------- | ---------------------- | ------------ | --- |
| 基準 | False | False | 0.1 | 2 | —（`CFG = {}`） | 363,777 | `runs_check_base` |
| 1 | **True** | False | 0.1 | 2 | 基準に `conv` を足した | 413,057 | `runs_try_conv` |
| 2 | **False** | **True** | 0.1 | 2 | `conv` をやめ、`in_norm` を入れた | 364,033 | `runs_try_innorm` |
| 3 | False | True | **0.3** | 2 | 2の `dropout` を 0.1 → 0.3 | 364,033 | `runs_try_innorm_do3` |
| 4 | False | True | **0.5** | 2 | 3の `dropout` を 0.3 → 0.5 | 364,033 | `runs_try_innorm_do5` |
| 5 | False | True | 0.3 | **3** | 3の `n_layers` を 2 → 3 | 496,513 | `runs_try_innorm_do3_l3` |

- `conv`：前後1秒を混ぜる畳み込みを足す。`in_norm`：入力を √128 倍（約11倍）する代わりに LayerNorm で大きさをそろえる。`dropout`：学習中にランダムに値を0にする割合。`n_layers`：Transformer の層の数
- `dropout` は重みを増やさないので、2・3・4 のパラメータ数は同じ

### 学習結果（`highlight_eval.py compare`、val 142本）

| 回 | ρ シード0 | ρ シード1 | ρ シード2 | **ρ 平均** | 基準との差 | シードによる差 | MAE 平均 | top10 平均 | 結果 |
| -- | --------- | --------- | --------- | ---------- | ---------- | -------------- | -------- | ---------- | ---- |
| 基準 | 0.375 | 0.356 | 0.371 | **0.367** | — | 0.019 | 0.189 | 0.367 | 8章（0.369）とほぼ同じ |
| 1 | 0.327 | 0.379 | 0.363 | **0.356** | −0.011 | 0.052 | 0.203 | 0.367 | **下がった**。MAE も悪化 |
| 2 | 0.391 | 0.345 | 0.386 | **0.374** | +0.006 | 0.046 | 0.196 | 0.369 | **変化なし**（差がばらつきより小さい）。当たり外れが大きい |
| 3 | 0.394 | 0.388 | 0.387 | **0.390** | **+0.022** | **0.007** | 0.192 | **0.371** | **上がった。採用**。3シードとも基準の最高（0.375）より高い |
| 4 | 0.388 | 0.379 | 0.395 | **0.387** | +0.020 | 0.015 | **0.186** | 0.371 | **3から変化なし**（−0.002）。MAE だけわずかに良い |
| 5 | 0.391 | 0.396 | 0.389 | **0.392** | +0.024 | 0.007 | 0.198 | 0.370 | **3から変化なし**（+0.002）。MAE はわずかに悪い |

- ρ は高いほど良い（主な指標）。MAE は低いほど良い。top10 は高いほど良い
- 「シードによる差」は、3シードの最高と最低の差。基準では 0.019 なので、平均の差がこれより小さいときは「変化なし（偶然の範囲）」とした
- 全部の値（`mean_peak_error_sec` なども）は、サーバの `eval_cod/scores_text.csv` に並んでいる

### 数値が変わらなかった変更

| 変えたところ | 比べた相手 | ρ 平均 | わかること |
| ------------ | ---------- | ------ | ---------- |
| `in_norm` を入れた（2） | 基準 | 0.367 → 0.374 | 平均はほぼ同じだが、シード 0.345〜0.391 と当たり外れが大きくなった。単独では使えない |
| `dropout` 0.3 → 0.5（4） | 3 | 0.390 → 0.387 | dropout は 0.3 で十分。これ以上強めても伸びない（残る課題は過学習ではない） |
| `n_layers` 2 → 3（5） | 3 | 0.390 → 0.392 | 層を増やしても伸びない。重みが約13万個増え、学習も遅くなるだけ |

**決めた設定**：3の `{"in_norm": True, "dropout": 0.3}`（`conv` なし・2層）。手元の `systems/transformer_text.py` に入れてある（未commit）

### わかったこと

- **効いたのは「入力の大きさを LayerNorm でそろえる（`in_norm`）」と「dropout 0.3」の組み合わせ**。`in_norm` だけでは、うまくいくと一番良くなるが当たり外れが大きかった。dropout で、それが安定した
- 前後1秒を混ぜる `conv` は効かなかった（字幕のない秒に近くの情報を混ぜても、良くならない）
- dropout をさらに強めても、層を増やしても変わらない。**今の `CFG` で変えられるものでは、約 0.39 で頭打ち**。GRU（0.424）との差 0.034 は残る（この先の候補は 2.9）
- 同じ設定・同じシードでも、GPU の計算で ±0.02 くらい動く。なので比べるのは3シードの平均で、相手は同じ条件で学習し直した基準にする
- a100_1g と a100_3g で結果は変わらない（同じ A100 を分割したもの。速さとメモリだけが違う）

### つまずいたこと

| 起きたこと | 原因と直し方 |
| ---------- | ------------ |
| `sbatch: error: Unable to open file jobs/gpu_test.sbatc` | ファイル名の打ち間違い（`.sbatch`） |
| `sbatch: error: Unable to open file  --export=...` | 1行にまとめたコマンドに改行用の `\` が残っていた。1行にするなら `\` を消す |
| `Command 'python' not found` | `source .venv/bin/activate` を忘れた。`python3` に替えない（h5py・torch がない） |
| `mosu/vocabulary.csv がない` | タグで絞るにはタグの一覧が要る。`curl` で取ってくる（2.5） |
| `compare` で「必須列 ['video_id', 't', 'score'] がありません」 | `--output` を `--pred-dir` の中に置いたので、2回目から結果の表まで予測として読まれた。表はフォルダの外に出す |
| ログが見つからない | ログの名前は `-J` のジョブ名で決まる（`logs/<ジョブ名>-<ジョブID>.out`）。待ち（`PD`）の間はまだない |
| ジョブが `PD (Resources)` のまま進まない | GPU がほかの人のジョブで埋まっている。`squeue -u $USER --start` で見込み、急ぐなら a100_1g に替える |

---

# 2. これから行うこと

## 2.1 全体の順番

| 順 | やること | 節 |
| -- | -------- | -- |
| 1 | サーバで②③を確かめる | 2.2 |
| 2 | GRU 担当と、担当するモダリティを決める | 2.3 |
| 3 | 試し用のデータ（cod）を作り、8章の結果を基準にする | 2.5 |
| 4 | ①の改善を cod で1つずつ試す | 2.6 |
| 5 | `ja_holdout.txt` を外したデータを作り、一番良い設定で学習し直す | 2.4・2.6 の最後 |
| 6 | 一番良い設定で commit・push する | 2.7 |
| 7 | ファインチューニング担当に4つを渡す | 2.8 |

## 2.2 サーバで②③を確かめる

1. `python ei_tools/check_transformer.py` を流す（使い方は 1.4）。「すべて OK」を確かめる
2. 小さいジョブで、モダリティ別ファイルが `train.py` から動くか確かめる

   ```bash
   sbatch -J gpu_test -p a100_1g --gres=gpu:1g.10gb:1 --qos=low \
     --export=ALL,SYSTEM=transformer_text,MODALITY=text jobs/gpu_test.sbatch
   ```

   ログに `パラメータ数 363777` が出ればよい（`CFG = {}` のうちは本体と同じ数）

## 2.3 担当するモダリティを決める

- GRU 担当と相談して、どちらがどのモダリティを担当するかを決める
- 自分の希望は**字幕**。今の結果で GRU との差が一番小さく（ρ：Transformer 0.369 / 0.307、GRU 0.424 / 0.361）、動画全体を一度に見られる自己注意が、文単位で値が入る字幕に合うと考えるため
- そのときに、「ファイルと違うモダリティなら止める仕組み」を GRU にも入れてもらうよう伝える。`gru.py` の sigmoid を外すなら学習し直しが必要で、`systems/grusplit.py` は消してよいことも伝える
- 決まるまでは、3モダリティとも試す

## 2.4 学習データを作る（`ja_holdout.txt` を外す）

- 最終的に渡すモデルは、人手評価用の動画（`ja_holdout.txt`）を外したデータで学習したものにする
- `ja_holdout.txt` はまだリポジトリにない。作る人を確かめ、届いたらリポジトリのルートに置く（学習側が commit してよい）
- 3つのモダリティを、**同じ値**で1つずつ作る（同じ値なら同じ動画が選ばれる）

  ```bash
  cd ~/pj-5
  source .venv/bin/activate
  for m in visual audio text; do
    python tools/prepare_mosu.py --modality $m --n_train 200 --n_val 50 --remote \
      --exclude_list ja_holdout.txt --out data_nojp
  done
  ```

  - `--n_train`・`--n_val`・タグなどは、8章（cod / game）と同じ値にそろえる（上は例）
  - 「ja_holdout.txt の 〇本は使わない」と表示されれば外れている

## 2.5 試し用のデータと基準（cod・8章の結果）

①の試しは **cod**（Call of Duty のタグの動画）で行い、EI.md 8章の cod の結果を改善前の基準にする。

- **cod にする理由**
  - 本数が少なく（train 1,189本・val 142本）、学習が速い
  - 8章と同じ動画のデータが作れるので、8章の結果をそのまま基準にでき、基準を学習し直さなくてよい
  - 人手評価はゲームの動画で行うので、MoSu 全体から選んだ `data_mosu`（train 200本・val 50本）よりも近い
- **比べるのは必ず同じデータどうし**。動画が変わると、評価する動画（val）も、覚える見どころの特徴も変わるので、ρ の値がずれる。`data_mosu` の結果や game の結果とは比べない

### データを作る（サーバのログインノード、1回だけ）

```bash
cd ~/pj-5
source .venv/bin/activate        # これを忘れると「python が見つからない」と出る
# タグで絞るにはタグの一覧が要る（なければ取ってくる）
curl -fL -o mosu/vocabulary.csv https://research.google.com/youtube8m/csv/2/vocabulary.csv

# 本数だけ数える：train 1189本 / val 142本 なら8章と同じ（2026-12-06 に確認済み）
python tools/prepare_mosu.py --modality text --include_tags "Call of Duty" \
  --n_train 0 --n_val 0 --remote --count_only

# 作る
python tools/prepare_mosu.py --modality text --include_tags "Call of Duty" \
  --n_train 0 --n_val 0 --remote --out data_cod
ls data_cod/features/text | wc -l    # 1331 になればよい
```

- `--n_train 0 --n_val 0` は「条件に合う動画を全部使う」。乱数で選ばないので、誰が作っても同じ動画になる
- 字幕以外も試すときは、`--modality` を変えて同じ値で作る（同じ `data_cod/` に足される）

### 基準（8章、cod、`CFG = {}`）

`outcome/compare_cod.csv` の値。

| モダリティ | シード0 | シード1 | シード2 | 平均 |
| ---------- | ------- | ------- | ------- | ---- |
| 字幕 | 0.376 | 0.375 | 0.358 | **0.369** |
| 映像 | 0.184 | 0.160 | 0.073 | **0.139** |
| 音声 | 0.143 | 0.097 | 0.123 | **0.121** |

- 映像・音声はシードによる差が大きい（映像 0.11、音声 0.05）。改善と言うには、それより大きく上がる必要がある
- **正解の作り方が8章と同じかの確認**：`CFG = {}` のまま `DATA=data_cod` で学習し、8章の値と比べる。大きくずれたら、8章の数字とは比べられない

### 基準（同じ条件で学習し直した値。こちらと比べる）

字幕は 2026-12-06 に確認した（`SYSTEM=transformer`、`OUT=runs_check_base`、ジョブ 13826）。

| モダリティ | シード0 | シード1 | シード2 | 平均 |
| ---------- | ------- | ------- | ------- | ---- |
| 字幕 | 0.375 | 0.356 | 0.371 | **0.367** |

- 平均は8章（0.369）とほぼ同じなので、正解の作り方も評価の仕方も8章と同じ
- シードごとの値は8章と ±0.02 くらいずれる。GPU の計算は毎回完全には同じにならないため。なので**比べる相手は、同じ条件で学習し直したこの値**にする
- 字幕のシードによる差は最大 0.019。3シード平均が **0.39 くらいを超えれば**、偶然ではなく良くなったと言える

## 2.6 ①の改善を進める

### 試す案

今の ρ は EI.md 8章の結果（cod / game）。試しで比べるのは cod の値（2.5）。**自分の担当は字幕（暫定）なので、字幕の行から進める**。

| モダリティ | 今の ρ | 参考：GRU | 1回目に試す `CFG` | 2回目以降 |
| ---------- | ------ | --------- | ----------------- | --------- |
| 映像 | 0.139 / 0.176 | 0.406 / 0.383 | `{"in_norm": True}`（√128 倍をやめて LayerNorm） | 良ければそのまま。だめなら `{"dropout": 0.3}` |
| 音声 | 0.121 / 0.217 | 0.392 / 0.360 | `{"in_norm": True}` | 過学習なら `{"in_norm": True, "dropout": 0.3}` か `{"in_norm": True, "n_layers": 1}` |
| 字幕 | 0.369 / 0.307 | 0.424 / 0.361 | ~~`{"conv": True}`~~（前後1秒を混ぜる。字幕のない秒が多いため）→ **改善せず**（下の「試した結果」） | `{"in_norm": True}`（`conv` は外す）→ わずかに良いが不安定 → **`{"in_norm": True, "dropout": 0.3}` で改善**（0.390）。`dropout 0.5`・`n_layers 3` は変わらず → **`{"in_norm": True, "dropout": 0.3}` に決定** |

- **全モダリティ共通で一番怪しいのは、入力を約11倍にしていること**（EI.md 8.5.4 の 1）。位置の情報が埋もれ、学習が暴れやすい
- **使わないもの**
  - sigmoid：head の後ろに関数を入れない決まりがあるため
  - ウォームアップ：lr は全員共通なので、相談してから

### 進め方（1回分）

1. **1回に1つだけ変える**：そのモダリティのファイルの `CFG` を書き替える（例：`systems/transformer_text.py` を `CFG = {"conv": True}`）
2. **サーバに送る**（手元の PC から）：`scp systems/transformer_text.py s<学籍番号>@<サーバのアドレス>:~/pj-5/systems/`（試しの間は commit しない）
3. **保存先を分けて学習する**：データは `DATA=data_cod`。試すごとに `OUT=` を変える。同じ `OUT=` だと前の結果が上書きされる

   ```bash
   sbatch -J try_text_conv -p a100_3g --gres=gpu:3g.40gb:1 \
     --export=ALL,SYSTEM=transformer_text,MODALITY=text,DATA=data_cod,OUT=runs_try_conv jobs/train.sbatch
   ```

   - `train.sbatch` はシード 0・1・2 を順に回す。まずシード0の結果が出た時点で 4 を見て、だめそうなら `scancel` で止めてよい
4. **比べる**：2.5 の基準と並べて ρ を見る（下の「比べ方」）
5. **記録する**：どの `CFG` で、ρ がいくつになったかを、下の「試した結果」の表に1行書く
6. **次へ**：良ければその `CFG` を残して次の案を重ねる。だめなら `CFG` を戻して別の案を試す

**最後に（一番良い `CFG` が決まり、`ja_holdout.txt` が届いたら）**：渡すモデルは人手評価用の動画を外したデータで学習したものにする（2.4）。2.4 のデータを作り、決まった `CFG` で学習し直す。

```bash
sbatch -J train_transformer_text -p a100_3g --gres=gpu:3g.40gb:1 \
  --export=ALL,SYSTEM=transformer_text,MODALITY=text,DATA=data_nojp,OUT=runs_nojp jobs/train.sbatch
```

- 結果は `runs_nojp/transformer_text_text_seed{0,1,2}/`。これを 2.7・2.8 で使う
- 2.4 のデータを作るときのタグ・本数は、チームで決めた本番用の値にする（cod のままか、「Game から編集の多い動画（Video game console など）を `--exclude_tags` で外したもの」か、などはまだ決まっていない）
- 学習したデータが cod と違うなら ρ も変わるので、cod の結果とは比べない。`CFG = {}` との比較が必要なら、同じデータで `CFG = {}` も学習する

### 比べ方

```bash
cd ~/pj-5
source .venv/bin/activate

# 正解CSV（最初に1回だけ）
python evaluation/highlight_eval.py labels --gt mosu/mosu_gt.h5 --metadata mosu/mosu_metadata.csv \
  --ids data_cod/splits/val.txt --output eval_cod/truth_val.csv

# 比べたい pred_val.csv を、名前を分けて1つのフォルダに集める
mkdir -p eval_cod/text
for s in 0 1 2; do
  cp runs_try_conv/transformer_text_text_seed$s/pred_val.csv eval_cod/text/conv_seed$s.csv
done

# ρ・MAE・top10 を並べる
python evaluation/highlight_eval.py compare --truth eval_cod/truth_val.csv \
  --pred-dir eval_cod/text --output eval_cod/scores_text.csv
```

- 結果の表（`--output`）は `--pred-dir` の**外**に出す。中に置くと、2回目からその表まで予測として読まれ、「必須列 ['video_id', 't', 'score'] がありません」で止まる
- `scores_text.csv` の `spearman` を、2.5 の基準の表（8章の値）と比べる。8章の `pred_val.csv` はサーバにないので、基準は数字で比べる
- 2.5 の確認で `CFG = {}` のシード0を学習したなら、それも `base_seed0.csv` として同じフォルダに入れると、一度に並べられる
- **良くなったと言える目安**：3シード平均の ρ が基準より上がり、その差が基準のシード間のばらつき（字幕なら 0.018）より大きい
- **原因の切り分け**：`summary.json` の `log` を見る
  - loss が下がって val_error が上がる → 過学習（`dropout` を上げる・`n_layers` を減らす）
  - loss も下がらない → 学習が不安定（`in_norm` を試す）
  - `best_epoch` がとても早い（1〜3）→ 過学習の可能性が高い
- `eval_cod/`・`eval_nojp/` は `.gitignore` に入っていないので、`git add -A` で一緒にコミットしないよう注意する

### 試した結果（ここに書いていく）

| 日付 | モダリティ | `CFG` | OUT | ρ（シード0） | ρ（3シード平均） | メモ |
| ---- | ---------- | ----- | --- | ------------ | ---------------- | ---- |
| — | 字幕 | `{}`（基準） | 8章（`outcome/compare_cod.csv`） | 0.376 | 0.369 | cod。2.5 |
| 2026-12-06 | 字幕 | `{}`（基準） | `runs_check_base` | 0.375 | **0.367** | cod。8章とほぼ同じで、比べてよいことを確認。以後の比べる相手 |
| 2026-12-06 | 字幕 | `{"conv": True}` | `runs_try_conv` | 0.327 | 0.356 | **改善せず**（−0.011）。シード 0.327 / 0.379 / 0.363 とばらつき、シード0は MAE も悪化（0.230）。字幕のない秒に近くの情報を混ぜても効かなかった |
| 2026-12-07 | 字幕 | `{"in_norm": True}` | `runs_try_innorm` | 0.391 | 0.374 | **わずかに良いが偶然の範囲**（+0.006）。シード 0.391 / 0.345 / 0.386。シード0・2は全体の1・2位だが、シード1は基準より低く、シードによる差 0.046（基準 0.019）。MAE・top10 は基準と同じ。害はないが不安定 |
| 2026-12-07 | 字幕 | `{"in_norm": True, "dropout": 0.3}` | `runs_try_innorm_do3` | 0.394 | **0.390** | **改善**（+0.022、基準のシードによる差 0.019 を超えた）。シード 0.394 / 0.388 / 0.387 で、3つとも基準の最高（0.375）より高い。シードによる差 0.007 で、`in_norm` だけの不安定さも消えた。top10 もわずかに上（0.371）。**今のところ一番良い**。GRU（0.424）にはまだ届かない |
| 2026-12-08 | 字幕 | `{"in_norm": True, "dropout": 0.5}` | `runs_try_innorm_do5` | 0.388 | 0.387 | **0.3 と変わらず**（−0.002、ばらつきの範囲）。シード 0.388 / 0.379 / 0.395、シードによる差 0.015（0.3 は 0.007）。MAE はわずかに良い（0.186、0.3 は 0.192）。平均と安定さで 0.3 を残す。dropout を強めても伸びないので、残る課題は過学習ではない |
| 2026-12-08 | 字幕 | `{"in_norm": True, "dropout": 0.3, "n_layers": 3}` | `runs_try_innorm_do3_l3` | 0.391 | 0.392 | **2層と変わらず**（+0.002、ばらつきの範囲）。シード 0.391 / 0.396 / 0.389、シードによる差 0.007（2層と同じ）。MAE はわずかに悪化（0.198、2層は 0.192）。重みは 364,033 → 496,513 に増え、学習も遅い。成績が同じなので小さい2層を残す |

## 2.7 commit・push する

- 一番良かった `CFG` を、各モダリティのファイルに残す
- **`best.pt` を学習したときの `CFG` と、GitHub に入れる `CFG` を必ず一致させる**。FT 側は GitHub の `systems/{名前}.py` でモデルを作ってから `best.pt` を読むので、ずれていると読めない

```bash
git pull upstream main          # push の前に必ず最新を取り込む（FT 側も人手評価まわりを近く push する）
git add systems/transformer.py systems/transformer_visual.py systems/transformer_audio.py systems/transformer_text.py
git commit -m "systems/transformer.py を encode / head とモダリティ別の設定に変更"
git push
```

**commit してよいもの（学習システム）**

- `systems/` の中（`transformer.py`、`transformer_visual.py`・`_audio.py`・`_text.py`、`gru.py` など）
- `jobs/` の学習用の sbatch
- `ja_holdout.txt`（学習から外す動画の一覧。チームで同じものを使う）

**commit しないもの**

- `train.py` などの共通部分（変えるなら先に相談）
- データ・学習結果（`data/`、`data_nojp/`、`runs_*/`、`best.pt`、`eval_nojp/` など）
- `finetune/`、`highlight/predict.py`、`tools/make_questions.py` など人手評価・ファインチューニングの部分（FT 側が更新する）
- `evaluation/`（評価統合）、`frontend/`（フロントエンド）
- `ei_tools/`（個人用）

## 2.8 ファインチューニング担当に渡す

担当するモダリティごとに、次の4つを渡す。

| 項目 | 例 | メモ |
| ---- | -- | ---- |
| フォルダの場所 | `runs_nojp/transformer_text_text_seed1` | 中の `best.pt` と `summary.json` をそのまま読んでもらう |
| システム名 | `transformer_text` | `summary.json` に入っているもの。FT 側はここから `systems/{名前}.py` を読む |
| コミットID | `git log --oneline -1 -- systems/` | そのときの `systems/` のコード（2.7 で push したもの） |
| 確認用の ρ | 3シードの平均 / 選んだシードの値 | 2.6 の `compare` で出す |

- 選ぶシードは、3つの中で ρ が一番高いもの（または平均に一番近いもの）。どちらで選んだかも伝える
- 渡す前に、使った `systems/` のファイルが GitHub に入っていることを確かめる

## 2.9 この先の改善の候補（`CFG` の外。まだ決めていない）

字幕は、今の `CFG` で変えられるもの（`in_norm`・`dropout`・`n_layers`・`conv`）では約 0.39 で頭打ちになった（1.7）。GRU（0.424）との差を埋めるには、モデルの作りか学習のしかたを変える必要がある。**Transformer のままで変える案**と、**別の手法に替える案**がある。

### GRU のほうが良い理由の見立て

- 見どころの度合いは秒ごとになだらかに変わる。GRU は1秒ずつ順に読むので、「隣の秒と似た値になる」という性質が最初から組み込まれている
- Transformer はすべての秒を同時に見るので、順番は位置エンコーディングだけが頼り。そのぶん、多くのデータで学ばないと順番の扱いを覚えにくい。cod の学習データ（1,189本）は多くない

### A. Transformer のままで変える（おすすめの順）

| 案 | 何を変えるか | 期待すること | 変える場所 |
| -- | ------------ | ------------ | ---------- |
| ~~1. 順位で学習する損失~~ | **やらない**。損失は平均二乗誤差（MSE）で固定する決まりのため | — | — |
| 2. 相対位置の表し方 | sin/cos の絶対位置に加えて、「何秒離れているか」を注意に入れる（ALiBi：注意の点数から「離れた秒数 × ヘッドごとの係数」を引き、近い秒ほど重く見る） | 隣の秒を重く見るようになり、GRU の強みに近づく | `encode` の中（`TransformerEncoder` の `mask=` に足す値を渡す）。学習する重みは増えない。既定（オフ）なら今のモデルと同じなので、今までの `best.pt` も読める。秒数 × 秒数 × ヘッド数の表を作るので、長い動画ではメモリが少し増える |
| 3. GRU と組み合わせる | Transformer の前に GRU（双方向）を1層入れ、順番の情報を GRU に任せ、遠くの関係を自己注意で見る | 両方の強みを使える | `encode` の中。重みは増える |
| 4. 字幕のない秒の扱い | 字幕のない秒に「字幕なし」の印（0/1）を入力に足す、または注意の対象から外す | 空の秒に引っ張られなくなる | `encode` の入力 |

- 2〜4 は `encode` の中だけの変更で、損失（MSE）・`head`・lr には触れない。決まり（encode の出力（バッチ, 秒数, 128）、`head` = `Linear(128, 1)`、損失は MSE、lr は共通）をすべて守れる
- 2〜4 は `BASE` に新しいキーを足せば、今までどおり `CFG` で切り替えられる（既定では今のモデルと同じになるように作る）
- ウォームアップ（lr を最初だけ小さくする）は lr が全員共通なので、相談してから（2.6）

### B. 別の手法に替える

- **TCN**（何層も重ねた1次元畳み込み）：近くの秒の変化に強い。EI.md 3章の「おすすめの順番」にある
- **字幕は GRU に任せる**：Transformer は別のモダリティを担当する。担当の分け方（2.3）しだい
- 担当は Transformer なので、替えるならチームに相談してから

### おすすめ

まず **A-2（相対位置、ALiBi）**。GRU が強い理由と見立てた「隣の秒を重く見る」性質を、重みを増やさずに足せる。データが少なくても効きやすく、`CFG` で切り替えられるので、今までと同じ手順（2.6）で cod の字幕で試せる。だめなら A-3（GRU と組み合わせる）。

（A-1 の順位で学習する損失は、損失を MSE で固定する決まりのため外した。2026-12-08）
