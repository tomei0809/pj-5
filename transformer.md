# transformer.md ― Transformer 担当のメモ

`systems/transformer.py` に入れる3つの変更と、その進み具合。

- ① 改善（モダリティごとに精度を上げる）
- ② ファインチューニングの形（encode / head）に合わせる
- ③ モダリティごとにファイルを分ける

進める順番は **② → ③ → ①**。②は形を変えるだけで出力は変わらず、③でモダリティごとに設定を変えられるようにし、①はその設定を1つずつ試す。

**今の状態（2026-12-04）**

| 変更 | 状態 |
| ---- | ---- |
| ② encode / head | 実装済み（手元。サーバでの確認と commit・push はまだ） |
| ③ モダリティ分割 | 実装済み（同上） |
| ① 改善 | 設定を切り替える仕組みだけ入れた。**試すのはこれから**（2.6） |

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

---

# 2. これから行うこと

## 2.1 全体の順番

| 順 | やること | 節 |
| -- | -------- | -- |
| 1 | サーバで②③を確かめる | 2.2 |
| 2 | GRU 担当と、担当するモダリティを決める | 2.3 |
| 3 | `ja_holdout.txt` を外したデータを作る | 2.4 |
| 4 | 改善前（`CFG = {}`）の基準を学習する | 2.5 |
| 5 | ①の改善を1つずつ試す | 2.6 |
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

## 2.5 改善前の基準を学習する

`CFG = {}` のまま（＝本体と同じ設定）、3モダリティ × シード 0・1・2 を学習する。これが①の比べる相手になる。

```bash
cd ~/pj-5
for m in visual audio text; do
  sbatch -J train_transformer_${m} -p a100_3g --gres=gpu:3g.40gb:1 \
    --export=ALL,SYSTEM=transformer_${m},MODALITY=${m},DATA=data_nojp,OUT=runs_nojp jobs/train.sbatch
done
```

- 結果は `runs_nojp/transformer_{m}_{m}_seed{0,1,2}/`
- 8章の結果より大きく下がっていないかも見る（データから日本語の動画を外しただけなので、ほぼ同じになるはず）

## 2.6 ①の改善を進める

### 試す案

今の ρ は EI.md 8章の結果（cod / game）。

| モダリティ | 今の ρ | 参考：GRU | 1回目に試す `CFG` | 2回目以降 |
| ---------- | ------ | --------- | ----------------- | --------- |
| 映像 | 0.139 / 0.176 | 0.406 / 0.383 | `{"in_norm": True}`（√128 倍をやめて LayerNorm） | 良ければそのまま。だめなら `{"dropout": 0.3}` |
| 音声 | 0.121 / 0.217 | 0.392 / 0.360 | `{"in_norm": True}` | 過学習なら `{"in_norm": True, "dropout": 0.3}` か `{"in_norm": True, "n_layers": 1}` |
| 字幕 | 0.369 / 0.307 | 0.424 / 0.361 | `{"conv": True}`（前後1秒を混ぜる。字幕のない秒が多いため） | `{"conv": True, "in_norm": True}` |

- **全モダリティ共通で一番怪しいのは、入力を約11倍にしていること**（EI.md 8.5.4 の 1）。位置の情報が埋もれ、学習が暴れやすい
- **使わないもの**
  - sigmoid：head の後ろに関数を入れない決まりがあるため
  - ウォームアップ：lr は全員共通なので、相談してから

### 進め方（1回分）

1. **1回に1つだけ変える**：そのモダリティのファイルの `CFG` を書き替える（例：`systems/transformer_visual.py` を `CFG = {"in_norm": True}`）
2. **サーバに送る**：`scp systems/transformer_visual.py s<学籍番号>@<サーバのアドレス>:~/pj-5/systems/`（試しの間は commit しない）
3. **保存先を分けて学習する**：試すごとに `OUT=` を変える。同じ `OUT=` だと前の結果が上書きされる

   ```bash
   sbatch -J try_visual_innorm -p a100_3g --gres=gpu:3g.40gb:1 \
     --export=ALL,SYSTEM=transformer_visual,MODALITY=visual,DATA=data_nojp,OUT=runs_try_innorm jobs/train.sbatch
   ```

   - `train.sbatch` はシード 0・1・2 を順に回す。まずシード0の結果が出た時点で 4 を見て、だめそうなら `scancel` で止めてよい
4. **比べる**：2.5 の基準と並べて ρ を見る（下の「比べ方」）
5. **記録する**：どの `CFG` で、ρ がいくつになったかを、下の「試した結果」の表に1行書く
6. **次へ**：良ければその `CFG` を残して次の案を重ねる。だめなら `CFG` を戻して別の案を試す

### 比べ方

```bash
cd ~/pj-5
source .venv/bin/activate

# 正解CSV（最初に1回だけ）
python evaluation/highlight_eval.py labels --gt mosu/mosu_gt.h5 --metadata mosu/mosu_metadata.csv \
  --ids data_nojp/splits/val.txt --output eval_nojp/truth_val.csv

# 比べたい pred_val.csv を、名前を分けて1つのフォルダに集める
mkdir -p eval_nojp/visual
cp runs_nojp/transformer_visual_visual_seed0/pred_val.csv       eval_nojp/visual/base_seed0.csv
cp runs_try_innorm/transformer_visual_visual_seed0/pred_val.csv eval_nojp/visual/innorm_seed0.csv

# ρ・MAE・top10 を並べる
python evaluation/highlight_eval.py compare --truth eval_nojp/truth_val.csv \
  --pred-dir eval_nojp/visual --output eval_nojp/visual/scores.csv
```

- **良くなったと言える目安**：3シード平均の ρ が基準より上がり、その差が基準のシード間のばらつきより大きい
- **原因の切り分け**：`summary.json` の `log` を見る
  - loss が下がって val_error が上がる → 過学習（`dropout` を上げる・`n_layers` を減らす）
  - loss も下がらない → 学習が不安定（`in_norm` を試す）
  - `best_epoch` がとても早い（1〜3）→ 過学習の可能性が高い
- `eval_nojp/` は `.gitignore` に入っていないので、`git add -A` で一緒にコミットしないよう注意する

### 試した結果（ここに書いていく）

| 日付 | モダリティ | `CFG` | OUT | ρ（シード0） | ρ（3シード平均） | メモ |
| ---- | ---------- | ----- | --- | ------------ | ---------------- | ---- |
| — | 3つとも | `{}`（基準） | `runs_nojp` | | | 2.5 |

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
