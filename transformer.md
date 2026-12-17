# transformer.md ― Transformer 担当のメモ

`systems/transformer.py` に入れる3つの変更と、その進み具合。

- ① 改善（モダリティごとに精度を上げる）
- ② ファインチューニングの形（encode / head）に合わせる
- ③ モダリティごとにファイルを分ける

進める順番は **② → ③ → ①**。②は形を変えるだけで出力は変わらず、③でモダリティごとに設定を変えられるようにし、①はその設定を1つずつ試す。

**今の状態（2026-12-13）**：**プロジェクトは基本的に終了**。字幕の完成版を本家に入れて FT に渡し、チームのデモ（特徴量変換 → 予測 → `index.html`）も手元で動くことを確かめた。ここにないファイルと人手評価の使い方は 3章

**2026-12-09 時点の状態**

| 変更 | 状態 |
| ---- | ---- |
| ② encode / head | 実装済み。自分のリポジトリ（フォーク）には push 済み（fad250b）。**チームのリポジトリ（本家）にも入れた**（2026-12-09、PR #2、コミット dbf92c5）。サーバの GPU テスト（ジョブ 13730、`transformer_text`）で、3エポック最後まで動き、パラメータ数 363777 を確認（2.2 の 2）。`check_transformer.py`（2.2 の 1）も「すべて OK」（2026-12-08。ALiBi の確認 6 を含む） |
| ③ モダリティ分割 | 同上 |
| ① 改善 | **字幕は `{"in_norm": True, "dropout": 0.3}` に決めた**（cod で ρ 平均 0.390、基準 0.367。3シードとも基準より高く、安定）。5回試した（2.6「試した結果」）：`conv` は改善せず（0.356）、`in_norm` だけはわずかに良いが不安定（0.374）、`dropout 0.5`（0.387）と `n_layers 3`（0.392）は 0.3・2層と変わらず。今の設定で変えられるものでは約 0.39 で頭打ち。GRU（0.424）との差を埋めるには、モデルの作りを変える必要がありそう。映像・音声はまだ試していない。データは cod（`data_cod/`、train 1,189本・val 142本。8章と同じ）。基準は同じ条件で学習し直した値（ρ 0.367。8章の 0.369 とほぼ同じで、比べてよいことも確認。2.5） |
| **完成版（FT に渡すもの）** | **学習済み**（2026-12-09）。`runs_game_nojp/transformer_text_text_seed{0,1,2}`、`CFG = {"in_norm": True, "dropout": 0.3}`、`data_game_nojp`（train 9,056本・val 1,157本）、a100_1g。ρ 平均 **0.329**（シード 0.334 / 0.344 / 0.309）。渡すのは**シード1（0.344）**。8章の game（0.307）より上、GRU の game（0.361）には届かない。**本家に入れた**（2026-12-09、PR #2。`systems/transformer.py`・`transformer_{text,visual,audio}.py`・`ja_holdout.txt` の5つ。コミット **dbf92c5**、マージ 30ac01e）。FT への報告（4つ）は、ほかのアプリで送る（2.8） |

- **担当**：字幕（暫定）。GRU 担当との合意はまだ（2.3）
- **映像・音声は、今は学習しない**（2026-12-09 に決定）：字幕の上がり幅から見て、改善しても GRU を超える見込みがないため
  | モダリティ | Transformer（8章、cod / game） | GRU（8章、cod / game） | GRU との差（game） |
  | ---------- | ------------------------------ | ---------------------- | ------------------ |
  | 字幕 | 0.369 / 0.307 → 改善後 0.390 / 0.329 | 0.424 / 0.361 | 0.032（改善後） |
  | 映像 | 0.139 / 0.176 | 0.406 / 0.383 | 0.207 |
  | 音声 | 0.121 / 0.217 | 0.392 / 0.360 | 0.143 |
  - 字幕の改善は、cod でも game でも +0.022。何通りも試して、これ以上は伸びなかった（ALiBi・crop・center も効かず）
  - 映像・音声の GRU との差は、その 6〜9 倍。同じ直し方で字幕の何倍も伸びたとしても届かない
  - 学習するにはデータ作り（映像・音声の特徴量の取得）から必要で、時間がかかる。期限があるので、字幕の完成版を渡すことを優先する
  - `transformer_visual.py`・`transformer_audio.py` は `CFG = {}`（本体と同じ）のまま本家に入れる。あとで試すときは、`CFG` に `{"in_norm": True, "dropout": 0.3}` を書き、`DATA=data_game_nojp` を `--modality visual`／`audio` でも作ってから学習する
- **完成版のあとに試した改善（2026-12-09）**：どれも完成版を超えず、`CFG` は完成版のまま。ここで改善は区切る
  | 案 | データ | ρ 平均 | 完成版との差 | 結果 |
  | -- | ------ | ------ | ------------ | ---- |
  | ALiBi（A-2、`alibi`） | cod | 0.388 | −0.002（cod の 0.390 と比べて） | 変わらず |
  | 切り出して学習（A-5、`crop: 120`） | `data_game_nojp` | 0.242 | −0.087 | 大きく下がった |
  | 動画の平均との差（A-6、`center`） | `data_game_nojp` | 0.333 | +0.004 | 変わらず（ばらつきの範囲） |
  - 3つとも `transformer.py` に既定オフで残す（オフなら完成版とまったく同じモデル・学習）。詳しくは 2.6「試した結果」・2.9
  - 字幕の Transformer は、`CFG` でもモデルの作りでも、ゲーム全体で 0.33 前後が限界に近い
- **本番のデータ**：FT 担当との取り決め（1.1 の2回目）で、最終モデルは **ゲーム全体（cluster 1）から `ja_holdout.txt` を外したデータ（`data_game_nojp`）** で、cod で決めた設定のまま学習し直した（2.6 の最後）
- **GPU**（1.1 の3回目、2026-12-09）：a100_3g が22時間以上空かないので、**完成版のモデルは a100_1g で学習した**（期限までにそろえるのが最優先）。学習時間は、余裕があればあとで 3g で数エポックだけ測る（2.6 の最後の 6）。間に合わなければ「1g で測った値」と書く
- **評価の注意**：`data_game_nojp` の val には、gt_score が動画の秒数より1秒短い動画がある。`highlight_eval.py labels` はそこで止まるので、正解 CSV は1秒短いのも通すコピー（`ei_tools/highlight_eval_ei.py`、サーバのみ）で作った（1.7「つまずいたこと」）。評価統合の担当に伝える
- **`ja_holdout.txt`**：作成済み（208本、train の日本語の動画すべて。人手評価の問題の動画で元が train のものは全部入っている）。フォークには commit 済み（3dd8e1c）、本家にも入れた（2026-12-09、dbf92c5）。`ja_exclude.txt` は「人手評価に使わない動画」の一覧で、別のもの
- **人手評価の問題ファイル**：手元に `questions_tune_r1〜r5.json`（tune、重複を除いて27本）と `questions_eval.json`（17本）がそろった（commit しない）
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

### 2回目の回答（2026-12-09、進捗報告への返事）

- **`ja_holdout.txt`**
  - 学習側で作ってよい。範囲は「**train に入っている日本語の動画すべて**」
  - 作り方：`find_ja_videos.py` の最新の出力 `ja_game_videos.csv` から、`split` が train の `video_id` を並べる（`ei_tools/make_ja_holdout.py` で行う。2.4）
  - 確認：人手評価の問題の動画のうち、元が train のものが全部入っていること。元が test の動画は、もともと学習に使わないので入っていなくてよい
  - PV や BGM などで人手評価から外した動画（`ja_exclude.txt`）も、日本語なら外したままでよい（学習から少し外れるだけで害はない）
- **最終的に使うモデル**
  - 人手評価の動画は FPS・格闘・GTA・ポケモンにまたがっているので、cod だけでなく **ゲーム全体（cluster 1）から `ja_holdout.txt` を外したデータ** で学習したものが必要
  - cod で決めた設定のまま、ゲーム全体で学習し直す（2.4・2.6 の最後）
- **コミット**
  - `systems/` だけを、pull してから push する流れでよい
  - 入れる前に、encode の出力が（バッチ, 秒数, 128）、head が `Linear(128, 1)` で後ろに関数がないことを確認する（畳み込みや ALiBi を入れた場合も）。`check_transformer.py` の 2・6 で確かめられる
  - 使うモデルが決まったら、4つ（フォルダの場所・システム名・コミットID・確認用の ρ）を伝える

### 3回目の回答（2026-12-09、GPU の相談への返事）

a100_3g が長いジョブで埋まり、22時間待っても順番が来なかったので、a100_1g に替えてよいかを相談した。

- **完成版のモデルは、2人（自分と GRU 担当）とも a100_1g で学習する**。期限までにモデルをそろえることを最優先にする
- **学習時間の比較**：余裕があれば、あとで 3g が空いたときに、完成版と同じ設定で数エポックだけ回して、1エポックの時間を測る。**重みは 1g で学習したものをそのまま使う**（3g で測るのは時間だけ。2.6 の最後の 6）
- 間に合わなければ、学習時間は「1g で測った値」として書けばよい
- 1g も 3g も同じ A100 を分けたものなので、ρ は変わらない（変わるのは速さとメモリだけ。1.7「わかったこと」）
- チームの決まり「学習時間を比べるので全員 a100_3g にそろえる」（EI.md 4・7.8）は、完成版の学習ではこの回答に置き換わる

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
| 結果のフォルダ名が重なる | `runs_game_nojp/transformer_text_text_seed0/` になる | 見た目だけの問題なのでそのまま。渡すときはこのフォルダ名をそのまま伝える |
| 設定を変えると、前の `best.pt` が読めない | 層を足すと重みの名前が変わる | `best.pt` を学習したときの `CFG` と、GitHub に入れる `CFG` を必ず一致させる（2.7） |
| ~~`ja_holdout.txt` がまだない~~ | 学習し直すデータが作れない | **解決**（2026-12-09）：学習側で作ることになった。範囲は train の日本語の動画すべて（1.1 の2回目、2.4） |
| 試しと本番が同じ `transformer_text.py` を使う | `train.sbatch` はシードごとにファイルを読み直すので、試しの途中で `CFG` を変えると、残りのシードが別の設定で学習される | 試しのジョブが3シードとも終わってから、サーバの `transformer_text.py` を変える（2.6 の最後） |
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
| `labels` で「fODJ: gt_score長=222, ceil(duration)=223。1秒単位ではない可能性」（`data_game_nojp`、2026-12-09） | `highlight_eval.py` は gt_score の長さが ceil(duration) か +1 のときだけ通すが、1秒**短い**動画があった（cod には無かった）。学習の正解（`labels/*.npy`）は gt_score をそのまま使っていて、予測もその長さなので、正解 CSV も gt_score をそのまま使えば時間軸は合う。`evaluation/` は評価統合の担当なので書き替えず、1秒短いのも通すコピー `ei_tools/highlight_eval_ei.py` を sed で作って `labels` だけそれで行う（2.6 の最後の 5）。評価統合の担当にも伝える |
| ジョブが `PD (Resources)` のまま進まない | GPU がほかの人のジョブで埋まっている。`squeue -u $USER --start` で見込み、急ぐなら a100_1g に替える（取り消して出し直す。2.6「ALiBi の試しを a100_1g に移す」）。完成版は a100_1g で学習することに決まった（1.1 の3回目） |

---

# 2. これから行うこと

## 2.1 全体の順番

| 順 | やること | 節 |
| -- | -------- | -- |
| 1 | サーバで②③を確かめる | 2.2 |
| 2 | GRU 担当と、担当するモダリティを決める | 2.3 |
| 3 | 試し用のデータ（cod）を作り、8章の結果を基準にする | 2.5 |
| 4 | ①の改善を cod で1つずつ試す | 2.6 |
| 5 | `ja_holdout.txt` と本番のデータ（ゲーム全体から外したもの）を作り、一番良い設定で学習し直す | 2.4・2.6 の最後 |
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

## 2.4 `ja_holdout.txt` と本番のデータを作る

FT 担当との取り決め（1.1 の2回目、2026-12-09）：

- `ja_holdout.txt` は**学習側で作る**。範囲は「**train に入っている日本語の動画すべて**」（人手評価に使う動画もこれに含まれる）
- 最終的に渡すモデルは、**ゲーム全体（cluster 1）から `ja_holdout.txt` を外したデータ（`data_game_nojp`）** で、cod で決めた設定のまま学習したもの
- GPU を使わないので、ALiBi などの試しと並行して作ってよい（`systems/` も使わない）

### 使うもの

| もの | 中身 | 置き場所 |
| ---- | ---- | -------- |
| `tools/find_ja_videos.py` | ゲームの動画から、タイトルが日本語のもの（かなを含む）を探し、`ja_game_videos.csv` に書く。YouTube からタイトルを取るので 30分〜1時間。止まっても再実行で続きから | チーム共通（本家にある） |
| `ei_tools/make_ja_holdout.py` | `ja_game_videos.csv` の `split == train` の `video_id` を `ja_holdout.txt` に書く。人手評価の問題の動画のうち、元が train のものが全部入っているかを確かめ、無いものがあれば止まる（終了コード 1） | 個人用（2026-12-09 に作った） |
| `questions_tune_r1〜r5.json`・`questions_eval.json` | 人手評価の問題。tune は評価者ごとに分かれている（1問を5人のうち3人が答える）ので全部使う。重複を除いて tune 27本・eval 17本 | 手元からサーバの `~/pj-5/` に `scp` で送る。commit しない |
| `mosu/mosu_split.json` | 問題ファイルの `split` は tune / eval なので、元の split（train / test）はここで調べる | サーバにある |

返信の確認コマンドは `questions_tune.json`（全問の版）と `ja_game_videos_sets.csv` を使う前提だった。どちらもないので、`make_ja_holdout.py` では r1〜r5＋eval と `mosu_split.json` で同じことを確かめる。

### 手順

1. **手元から送る**（c:\pj-5\pj-5 で）

   ```bash
   scp ei_tools/make_ja_holdout.py s6324057@<サーバのアドレス>:~/pj-5/ei_tools/
   scp questions_eval.json questions_tune_r1.json questions_tune_r2.json questions_tune_r3.json questions_tune_r4.json questions_tune_r5.json s6324057@<サーバのアドレス>:~/pj-5/
   ```

2. **サーバで、tmux の中で1回打つ**（時間がかかるので、接続が切れても止まらないように tmux を使う）

   ```bash
   tmux new -s holdout
   cd ~/pj-5
   source .venv/bin/activate
   python tools/find_ja_videos.py && python ei_tools/make_ja_holdout.py && python tools/prepare_mosu.py --cluster 1 --n_train 0 --n_val 0 --modality text --exclude_list ja_holdout.txt --remote --out data_game_nojp
   ```

   - `&&` でつないでいるので、どこかで失敗するとそこで止まる。`make_ja_holdout.py` で人手評価の動画が足りなければ、データは作られない
   - `Ctrl+B` → `D` で tmux から抜けても動き続ける。戻るときは `tmux attach -t holdout`

3. **確かめる**

   - `make_ja_holdout.py` の最後が「OK：人手評価の動画で、元が train のものは全部 ja_holdout.txt に入っている」
   - `prepare_mosu.py` の「ja_holdout.txt の N本は使わない」の N が、`wc -l ja_holdout.txt` と同じ
   - 外す前の本数と比べたいときは、`--exclude_list` を外して `--count_only` を付けると、本数だけ見られる（train が外した本数だけ減っていればよい）
   - `ls data_game_nojp/features/text | wc -l` が train＋val の本数

4. **`ja_holdout.txt` を手元に持ってくる**（手元で）

   ```bash
   scp s6324057@<サーバのアドレス>:~/pj-5/ja_holdout.txt .
   ```

   本家に出すときに `systems/` と一緒に commit する（2.7。チームで同じものを使う）

### うまくいかないとき

| 起きたこと | どうするか |
| ---------- | ---------- |
| `make_ja_holdout.py` が「NG」で止まる | 表示された `video_id` を `ja_holdout.txt` に1行ずつ足し、`prepare_mosu.py` から続きを打つ。YouTube のタイトル取得の間に消えた動画などで、日本語と判定できなかった可能性がある |
| `prepare_mosu.py` が `502, message='Bad Gateway'` で止まる（2026-12-09 に 8,163本目で起きた） | Hugging Face の配信サーバの一時的なエラーで、こちらのコードの問題ではない。`prepare_mosu.py` は途中から再開できないので、**`ei_tools/prepare_mosu_resume.py` を同じ引数で打つ**。できている動画は飛ばし、一時的なエラーは待って読み直す（30秒〜8分、5回まで）。また止まっても、打ち直せば続きから。出力は `prepare_mosu.py` と同じ（作り物のデータで確認済み） |
| `mosu/vocabulary.csv がない` | `curl -fL -o mosu/vocabulary.csv https://research.google.com/youtube8m/csv/2/vocabulary.csv`（2.5） |
| 字幕以外のモデルも本番で学習する | `--modality visual`・`audio` に変えて、同じ値で `prepare_mosu.py` を打つ（同じ `data_game_nojp/` に足される） |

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

### ALiBi の試しを a100_1g に移す（2026-12-09）

a100_3g で順番待ち（`PD`）の ALiBi の試しを、いったん取り消して a100_1g で出し直す（1.1 の3回目）。待っている間はまだ何も始まっていないので、取り消しても失うものはない。サーバの `~/pj-5` で1行ずつ打つ。

```bash
cd ~/pj-5

# 1. ALiBi の試しのジョブIDを確かめる（ST が PD のもの）
squeue -u $USER

# 2. 取り消す（<ジョブID> は 1 で見た番号）
scancel <ジョブID>

# 3. 消えたことを確かめる
squeue -u $USER

# 4. 設定が ALiBi 入りのままかを確かめる（{"in_norm": True, "dropout": 0.3, "alibi": True} と出ればよい）
grep "^CFG" systems/transformer_text.py

# 5. a100_1g で出し直す（OUT は前と同じ runs_try_alibi）
sbatch -J try_text_alibi -p a100_1g --gres=gpu:1g.10gb:1 --qos=low --export=ALL,SYSTEM=transformer_text,MODALITY=text,DATA=data_cod,OUT=runs_try_alibi jobs/train.sbatch

# 6. 入ったことを確かめる（PARTITION が a100_1g）
squeue -u $USER
```

- 変えるのは `-p`・`--gres`・`--qos=low` の3つだけ。`--export=` は前と同じ
- **もう `R`（実行中）になっていたら、取り消さない**。シードの途中で止めると、やり直しになる
- `scontrol update` で待っているジョブのパーティションを替える方法もあるが、GPU の種類（`--gres`）と `--qos` も替える必要があり、権限で断られることがある。取り消して出し直すほうが確実
- **メモリが足りるか**：1g は GPU メモリ 10GB・メインメモリ 30GiB。ALiBi は（バッチ × ヘッド × 秒数 × 秒数）の表を作るので、長い動画でメモリが増える。シード0の始めに `tail -f logs/try_text_alibi-<新しいジョブID>.out` で、エポックの行（`{'epoch': 0, ...}`）が出るかを見る
  - `CUDA out of memory` で止まったら：1g では足りない。3g に戻して待つか、チームに相談する（`train.sbatch` からは `--batch_size` を渡せず、変えると試しの条件も変わる）
  - `Killed` で止まったら：メインメモリ不足（`docs/server_setup.md` のうまくいかないとき）
- 3シード終わったら、いつもどおり比べる（下の「比べ方」。`runs_try_alibi` → `eval_cod/text/alibi_seed{0,1,2}.csv`）。1g でも ρ は変わらないので、3g の結果とそのまま比べてよい

**最後に（ALiBi の試しの結果が出て、2.4 の `data_game_nojp` ができたら）**：本番のデータで、決めた `CFG` のまま学習し直す。**GPU は a100_1g**（1.1 の3回目）。

1. **`CFG` を決める**：ALiBi の試し（`runs_try_alibi`）の3シード平均が今の最良 0.390 を超えたら `{"in_norm": True, "dropout": 0.3, "alibi": True}`、超えなければ `{"in_norm": True, "dropout": 0.3}` → **0.388 で超えなかったので `{"in_norm": True, "dropout": 0.3}` に決定（2026-12-09）**
2. **ALiBi の試しが3シードとも終わっているか確かめる**（`squeue -u $USER` に無い）。`train.sbatch` はシードごとに `systems/transformer_text.py` を読み直すので、試しの途中で書き替えると、残りのシードが別の設定で学習されてしまう
3. **手元とサーバの `transformer_text.py` をそろえる**（手元で書き替えて `scp`。サーバで `grep CFG systems/transformer_text.py`）
4. **学習する**

   ```bash
   sbatch -J final_text_game -p a100_1g --gres=gpu:1g.10gb:1 --qos=low --export=ALL,SYSTEM=transformer_text,MODALITY=text,DATA=data_game_nojp,OUT=runs_game_nojp jobs/train.sbatch
   ```

   - データが cod の約8倍なので、1g だと時間がかかる。`tail -f logs/final_text_game-<ジョブID>.out` の `sec` で1エポックの時間を見ておく
   - メモリで止まったときは、上の「ALiBi の試しを a100_1g に移す」の「メモリが足りるか」と同じ

5. **確認用の ρ を出す**

   ```bash
   # gt_score が1秒短い動画があり、そのままだと止まるので、それも通すコピーで正解 CSV を作る（1.7「つまずいたこと」）
   sed 's/if len(scores) not in (n, n + 1):/if len(scores) not in (n - 1, n, n + 1):/' evaluation/highlight_eval.py > ei_tools/highlight_eval_ei.py
   grep -n "n - 1, n, n + 1" ei_tools/highlight_eval_ei.py   # 1行出ればよい
   python ei_tools/highlight_eval_ei.py labels --gt mosu/mosu_gt.h5 --metadata mosu/mosu_metadata.csv --ids data_game_nojp/splits/val.txt --output eval_game_nojp/truth_val.csv
   mkdir -p eval_game_nojp/text
   for s in 0 1 2; do cp runs_game_nojp/transformer_text_text_seed$s/pred_val.csv eval_game_nojp/text/final_seed$s.csv; done
   python evaluation/highlight_eval.py compare --truth eval_game_nojp/truth_val.csv --pred-dir eval_game_nojp/text --output eval_game_nojp/scores_text.csv
   ```

- 結果は `runs_game_nojp/transformer_text_text_seed{0,1,2}/`。これを 2.7・2.8 で使う
- `grep n_params runs_game_nojp/transformer_text_text_seed*/summary.json` が 364033 ならよい（ALiBi も重みは増えないので同じ）
- データが cod と違うので ρ も変わる。**cod の結果とは比べない**。`CFG = {}` との比較が必要なら、同じ `data_game_nojp` で `SYSTEM=transformer`（本体）も学習する
- 8章の game（ρ 0.307）とは、`ja_holdout.txt` を外したぶん val の動画が少し違うが、目安にはなる（大きく下がっていなければよい）

6. **学習時間を測る（余裕があれば。あとで 3g が空いたとき）**：1.1 の3回目の回答どおり、完成版と同じ設定で、3g で数エポックだけ回して1エポックの時間を測る。**重みは 1g の `runs_game_nojp` のものをそのまま使い、こちらの重みは使わない**

   ```bash
   # transformer_text.py は完成版の CFG のまま（変えない）。保存先は runs_time3g に分ける
   sbatch -J time3g_text -p a100_3g --gres=gpu:3g.40gb:1 -o logs/%x-%j.out --wrap "source .venv/bin/activate && python -u train.py --system transformer_text --modality text --seed 0 --data_dir data_game_nojp --out_dir runs_time3g --max_epochs 3"
   ```

   終わったら、1g と 3g の1エポックの時間を並べる（1エポック目は準備の時間が入るので、2エポック目からの平均）

   ```bash
   python - <<'EOF'
   import json
   for d in ["runs_game_nojp/transformer_text_text_seed0", "runs_time3g/transformer_text_text_seed0"]:
       s = json.load(open(d + "/summary.json"))
       sec = [e["sec"] for e in s["log"]][1:]
       print(d, "|", s["gpu"], "| 1エポック", round(sum(sec) / len(sec), 1), "秒")
   EOF
   ```

   - `--max_epochs 3` は時間を測るためだけ（本番の学習では付けない）。`--wrap` は sbatch のファイルを作らずにコマンドを渡す書き方
   - **間に合わなければ測らない**。そのときは、`runs_game_nojp` の `summary.json` の時間を「1g で測った値」として書く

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
- `eval_cod/`・`eval_game_nojp/` は `.gitignore` に入っていないので、`git add -A` で一緒にコミットしないよう注意する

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
| 2026-12-09 | 字幕（**本番**、`data_game_nojp`、val 1,157本） | `{"in_norm": True, "dropout": 0.3}` | `runs_game_nojp` | 0.334 | **0.329** | 完成版。a100_1g。シード 0.334 / 0.344 / 0.309。8章の game（`CFG = {}`、0.307）より +0.022、GRU の game（0.361）には届かない。cod より低いのは、ジャンルが混ざって難しいため（8章でも cod 0.369 → game 0.307）。シード2は MAE 0.332 と大きい（ほかは 0.22〜0.25）。**渡すのは ρ が一番高いシード1（0.344）** |
| 2026-12-09 | 字幕（`data_game_nojp`） | `{"in_norm": True, "dropout": 0.3, "center": True}` | `runs_game_center` | 0.348 | 0.333 | **完成版と変わらず**（+0.004、ばらつきの範囲）。シード 0.348 / 0.308 / 0.343、シードによる差 0.040（完成版 0.035）。MAE 0.247（完成版 0.266）、top10 0.283（完成版 0.283）。重みが 16,512 個増えるだけなので**入れない**。動画の平均との差を足す（2.9 の A-6）。a100_1g |
| 2026-12-09 | 字幕（`data_game_nojp`） | `{"in_norm": True, "dropout": 0.3, "crop": 120}` | `runs_game_crop120` | 0.281 | **0.242** | **大きく下がった**（完成版 0.329 から −0.087）。シード 0.281 / 0.224 / 0.221 で、3つとも完成版のどのシードより低い。MAE はわずかに良い（0.217、完成版 0.266）が、順位は崩れた。**入れない**。切り出して学習（2.9 の A-5）。cod ではなく `data_game_nojp` で直接試した（完成版と同じ val で比べられ、良ければそのまま完成版にできるため）。a100_1g |
| 2026-12-09 | 字幕 | `{"in_norm": True, "dropout": 0.3, "alibi": True}` | `runs_try_alibi` | 0.378 | 0.388 | **ALiBi なしと変わらず**（−0.002、ばらつきの範囲）。シード 0.378 / 0.391 / 0.394、シードによる差 0.016（なしは 0.007）。MAE は良い（0.183、なしは 0.192）、top10 は同じ（0.371）。0.390 を超えなかったので**本番は ALiBi なし**。a100_1g（ジョブ 14040、1エポック約4秒）で学習。3g で22時間以上待ったため移した（1.1 の3回目） |

## 2.7 commit・push する

- 一番良かった `CFG` を、各モダリティのファイルに残す
- **`best.pt` を学習したときの `CFG` と、GitHub に入れる `CFG` を必ず一致させる**。FT 側は GitHub の `systems/{名前}.py` でモデルを作ってから `best.pt` を読むので、ずれていると読めない

- **本家（チームのリポジトリ）に入れるのは `systems/` と `ja_holdout.txt` だけ**（FT 担当の回答、1.1 の2回目）。自分のフォークの `main` には `EI.md`・`transformer.md`・`ei_tools/`・`outcome/`・`powerpoint/` も入っているので、フォークの `main` をそのまま本家に出さない
- `transformer_text.py` は `transformer.py` の `make` を読み込んで使うので、**`transformer.py` も同じコミットで入れる**（ALiBi を使うなら、ALiBi 入りの `transformer.py` が要る）
- 入れる前に、サーバで `python ei_tools/check_transformer.py` が「すべて OK」になることを確かめる（2：encode の出力が（バッチ, 秒数, 128）・head が `Linear(128, 1)`、6：ALiBi を入れても同じ形）

```bash
git fetch upstream
git switch -c to-upstream upstream/main          # 本家の最新から作業用のブランチを作る
git restore --source=main systems/transformer.py systems/transformer_visual.py systems/transformer_audio.py systems/transformer_text.py
cp <ja_holdout.txt の場所> ja_holdout.txt
git add systems/transformer.py systems/transformer_visual.py systems/transformer_audio.py systems/transformer_text.py ja_holdout.txt
git commit -m "Transformer をモダリティ別の設定に（字幕の CFG を決定）、ja_holdout.txt を追加"
git push upstream to-upstream:main               # 本家に push する権限があるとき。ないときはフォークに push して PR
git switch main
```

**プルリクエスト（PR）で出すとき**（本家に直接 push しない場合。2026-12-09 時点で本家との差はこの5ファイルだけ）

```bash
git fetch upstream
git switch -c to-upstream upstream/main
git restore --source=main systems/transformer.py systems/transformer_visual.py systems/transformer_audio.py systems/transformer_text.py ja_holdout.txt
git status --short                                # この5つだけが出ればよい
git add systems/transformer.py systems/transformer_visual.py systems/transformer_audio.py systems/transformer_text.py ja_holdout.txt
git commit -m "Transformer をモダリティ別の設定に（字幕の CFG を決定）、ja_holdout.txt を追加"
git push origin to-upstream                       # 自分のフォークに作業用ブランチを出す
git switch main
```

- そのあと GitHub の自分のフォーク（tomei0809/pj-5）を開くと「Compare & pull request」が出るので押す。行き先が `tkg-tus/pj-5` の `main`、元が `tomei0809/pj-5` の `to-upstream` になっていることを確かめて作る
- FT 担当に伝えるコミットIDは、本家に取り込まれたあとのもの（`git fetch upstream` → `git log --oneline -1 upstream/main -- systems/`）。取り込み方（merge / squash）でIDが変わることがあるので、PR の時点のIDではなく取り込まれたあとのIDを伝える

**commit してよいもの（学習システム）**

- `systems/` の中（`transformer.py`、`transformer_visual.py`・`_audio.py`・`_text.py`、`gru.py` など）
- `jobs/` の学習用の sbatch
- `ja_holdout.txt`（学習から外す動画の一覧。チームで同じものを使う）

**commit しないもの**

- `train.py` などの共通部分（変えるなら先に相談）
- データ・学習結果（`data/`、`data_cod/`、`data_game_nojp/`、`runs_*/`、`best.pt`、`eval_cod/`・`eval_game_nojp/` など）
- 人手評価の問題ファイル（`questions_*.json`）と `ja_game_videos.csv`
- `finetune/`、`highlight/predict.py`、`tools/make_questions.py` など人手評価・ファインチューニングの部分（FT 側が更新する）
- `evaluation/`（評価統合）、`frontend/`（フロントエンド）
- `ei_tools/`（個人用）

## 2.8 ファインチューニング担当に渡す

担当するモダリティごとに、次の4つを渡す。

| 項目 | 例 | メモ |
| ---- | -- | ---- |
| フォルダの場所 | `runs_game_nojp/transformer_text_text_seed1` | 中の `best.pt` と `summary.json` をそのまま読んでもらう。回答の例（`transformer_text_seed1`）と違い、モダリティ名が2回並ぶ |
| システム名 | `transformer_text` | `summary.json` に入っているもの。FT 側はここから `systems/{名前}.py` を読む |
| コミットID | `git log --oneline -1 -- systems/` | そのときの `systems/` のコード（2.7 で push したもの） |
| 確認用の ρ | 3シードの平均 / 選んだシードの値 | 2.6 の最後の `compare`（`eval_game_nojp/scores_text.csv`）で出す |

- 選ぶシードは、3つの中で ρ が一番高いもの（または平均に一番近いもの）。どちらで選んだかも伝える
- 渡す前に、使った `systems/` のファイルが GitHub に入っていることを確かめる

**字幕で渡したもの（2026-12-09）**

| 項目 | 値 |
| ---- | -- |
| フォルダの場所 | `runs_game_nojp/transformer_text_text_seed1` |
| システム名 | `transformer_text` |
| コミットID | `dbf92c5`（本家に PR #2 で入れたもの。マージのコミットは 30ac01e。`git log --oneline -1 upstream/main -- systems/` で出る） |
| 確認用の ρ | 3シード平均 0.329 / シード1 0.344（ρ が一番高いシードで選んだ） |

- 本家に入れたのは `systems/transformer.py`・`transformer_text.py`・`transformer_visual.py`・`transformer_audio.py` と `ja_holdout.txt` の5つだけ（2.7 の PR の手順。直接 push ではなく、フォークの `to-upstream` ブランチから PR #2 を作り、「Create a merge commit」でマージした）。md・`ei_tools/`・`questions_*.json` は入れていない
- 報告はほかのアプリで送る（4つに加えて、入れたもの・映像と音声を学習しない理由・1秒短い gt_score の件を、FT 担当・GRU 担当・評価統合の担当に）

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

| 6. 動画の平均との差（center） | 各秒の特徴から「その動画の全秒の平均」を引いたものを、小さな全結合（128→128）に通して足す | ρ は動画の中での順位なので、「この動画の中で目立つ秒か」を直接見せる。自己注意で平均を作るより確実 | `encode` の入力のすぐ後。重みが 16,512 個増える |
| 5. 切り出して学習（crop） | 学習のとき、長い動画からランダムに `crop` 秒を切り出して使う。エポックごとに場所を変える。評価・予測は全体のまま | 同じ動画でも毎回違う区間を見るので水増しになり、過学習しにくい。1エポックも速くなる | `train_one_epoch`（`crop_data`）と、位置エンコーディングを元の秒から数えるための `pos0`（`encode` の省略できる引数）。重みは変わらない |

- 2〜4 は `encode` の中だけの変更で、損失（MSE）・`head`・lr には触れない。決まり（encode の出力（バッチ, 秒数, 128）、`head` = `Linear(128, 1)`、損失は MSE、lr は共通）をすべて守れる
- 2〜4 は `BASE` に新しいキーを足せば、今までどおり `CFG` で切り替えられる（既定では今のモデルと同じになるように作る）
- ウォームアップ（lr を最初だけ小さくする）は lr が全員共通なので、相談してから（2.6）

### B. 別の手法に替える

- **TCN**（何層も重ねた1次元畳み込み）：近くの秒の変化に強い。EI.md 3章の「おすすめの順番」にある
- **字幕は GRU に任せる**：Transformer は別のモダリティを担当する。担当の分け方（2.3）しだい
- 担当は Transformer なので、替えるならチームに相談してから

### おすすめ

**A-2 は実装済み（2026-12-08、手元。未commit）**：`transformer.py` の `BASE` に `alibi=False` を足し、`CFG` に `"alibi": True` で使える。

- 仕組み：注意の点数から「係数 × 離れた秒数」を引く（`alibi_mask`）。係数はヘッドごとに 1/4・1/16・1/64・1/256（ALiBi の論文と同じ決め方）。1/4 のヘッドは20秒離れると点数が −5 になり近くだけを見る。1/256 のヘッドは動画全体を見る。sin/cos の位置エンコーディングはそのまま残す
- 詰め物の秒を外す処理も同じ値の中に入れた（−∞）。`alibi=False` のときは今までと同じ処理（`src_key_padding_mask`）
- **注意**：PyTorch の評価時（eval・勾配なし）の高速経路は、注意に渡す表を「外すかどうか」の真偽として扱うので、ALiBi の表だと NaN になった（2026-12-08、確認ツールの 6 で発見。学習時は通らない経路なので、学習は正しいが予測がおかしくなる）。ALiBi のときだけ `torch.backends.mha.set_fastpath_enabled(False)` で止め、終わったら元に戻す
- 確認：`python ei_tools/check_transformer.py` の 6（重みの数が同じ・係数0なら今のモデルと同じ出力・詰め物の影響を受けない・係数ありで出力が変わる）。手元に torch がないので、サーバで流す
- メモリ：バッチ（32）× ヘッド（4）× 秒数 × 秒数 の表を作る。長い動画が入ると増えるので、試しは a100_3g（40GB）で行う（→ 3g が空かないため a100_1g（10GB）に移した。2026-12-09、2.6「ALiBi の試しを a100_1g に移す」）。足りなければ `--batch_size` を下げる

**A-2 の結果（2026-12-09）**：cod の字幕で ρ 平均 0.388（シード 0.378 / 0.391 / 0.394）。ALiBi なし（0.390）と変わらず、本番には入れない。MAE は少し良く（0.192 → 0.183）、予測のメリハリ（`mean_pred_std`）も大きくなったが、順位（ρ）は伸びなかった。近くの秒を重く見るだけでは GRU（0.424）との差は埋まらない。`alibi` のキーは既定オフのまま `transformer.py` に残す（オフなら今までと同じモデル）。

まず **A-2（相対位置、ALiBi）**。GRU が強い理由と見立てた「隣の秒を重く見る」性質を、重みを増やさずに足せる。データが少なくても効きやすく、`CFG` で切り替えられるので、今までと同じ手順（2.6）で cod の字幕で試せる。だめなら A-3（GRU と組み合わせる）。

（A-1 の順位で学習する損失は、損失を MSE で固定する決まりのため外した。2026-12-08）

**A-5 は実装済み（2026-12-09、手元。未commit）**：`transformer.py` の `BASE` に `crop=0` を足し、`CFG` に `"crop": 120` のように使う。

- 決まりとの関係：`encode` の中や `head`・損失（MSE）・lr は変えない。チームの決まりは「Transformer の形」ではなく、出入口（encode の出力（バッチ, 秒数, 128）、`head` = `Linear(128, 1)`）と、損失・lr・`train.py` の共通部分だけ。`systems/transformer.py` の中身（幅・層・学習のしかた）は自分で変えてよい
- 切り出すのは学習のときだけ（`train_one_epoch` の中）。`crop` 秒より短い動画はそのまま。val・予測（`train.py` の `predict`）は全体を見る
- 位置エンコーディングは、切り出した区間の最初を0秒目にせず、元の動画の秒から数える（`pos0`）。0秒目からにすると、学習で120秒より後ろの位置を一度も見ないまま、評価で長い動画を見ることになるため
- `encode(X, M, pos0=None)` の `pos0` は省略でき、省略すると今までと同じ（FT 側は `encode(X, M)` のままでよい）
- 120秒にした理由：cod・game の val は平均約290秒なので、多くの動画で半分以下を切り出す形になる
- 確認：`check_transformer.py` の 7（pos0=0 で今までと同じ出力・位置が元の秒のまま・切り出しが正しい・学習が回る・重みの数は同じ）。手元の CPU で「すべて OK」（2026-12-09）
- 戻し方：`CFG` から `"crop"` を消す（既定の0なら今までとまったく同じ学習）
- **結果（2026-12-09）**：`data_game_nojp` で ρ 平均 **0.242**（シード 0.281 / 0.224 / 0.221）。完成版 0.329 から −0.087 と大きく下がったので**入れない**（`transformer_text.py` は完成版の `CFG` に戻した）。見立て：自己注意は「見ている秒の中での比べ合い」なので、学習で120秒の中だけを比べることに慣れると、評価で動画全体（平均約280秒、長いものはもっと）を一度に見たときに注意の配り方がずれる。動画全体の流れ（どこが一番の山か）をつかむのが Transformer の役目なので、そこを切ってしまったのが効いた。`crop` のキーは既定0のまま残す
- 試すデータ：完成版のデータ（`data_game_nojp`）ができたので、ここからは cod ではなく直接これで試す。比べる相手は完成版（`runs_game_nojp`、ρ 平均 0.329、同じ val 1,157本）。良ければ、その学習結果をそのまま完成版として渡せる（cod で試すと、良かったときにもう一度学習し直すことになる）
  - `sbatch -J try_game_crop -p a100_1g --gres=gpu:1g.10gb:1 --qos=low --export=ALL,SYSTEM=transformer_text,MODALITY=text,DATA=data_game_nojp,OUT=runs_game_crop120 jobs/train.sbatch`
  - 比べ方：`runs_game_crop120/transformer_text_text_seed{0,1,2}/pred_val.csv` を `eval_game_nojp/text/crop120_seed{0,1,2}.csv` にコピーして `compare`（`--truth eval_game_nojp/truth_val.csv`）
  - 注意：設定を選ぶのにも、渡すときの ρ にも同じ val を使うので、ρ は少し甘めになる（cod で選んでいたときも同じ）。本当の評価は FT 側の人手評価で行う

**A-6 は実装済み（2026-12-09、手元。未commit）**：`transformer.py` の `BASE` に `center=False` を足し、`CFG` に `"center": True` で使う。

- 仕組み：入力を128次元にしたすぐ後で、動画ごとに全秒の平均（詰め物の秒は除く）を出し、「各秒 − 平均」を `Linear(128, 128)` に通して足す。そのあとは今までどおり（`in_norm` → 位置 → 自己注意）
- `encode` の出力（バッチ, 秒数, 128）・`head`・損失・lr は変わらない。重みは `center.weight`・`center.bias` の 16,512 個増える（`in_norm` ありで 364,033 → 380,545）。FT 側は `CFG` からモデルを作ってから `best.pt` を読むので、`CFG` と `best.pt` が合っていれば読める
- 確認：`check_transformer.py` の 8（重みの数・形・詰め物の影響なし・平均は動画ごと・重み0なら center なしと同じ・学習が回る）。手元の CPU で「すべて OK」（2026-12-09）
- 試すデータは `data_game_nojp`（完成版 0.329 と比べる）
  - `sbatch -J try_game_center -p a100_1g --gres=gpu:1g.10gb:1 --qos=low --export=ALL,SYSTEM=transformer_text,MODALITY=text,DATA=data_game_nojp,OUT=runs_game_center jobs/train.sbatch`
- 戻し方：`CFG` から `"center"` を消す（既定の False なら今までと同じモデル）
- **結果（2026-12-09）**：`data_game_nojp` で ρ 平均 0.333（シード 0.348 / 0.308 / 0.343）。完成版 0.329 と変わらず（+0.004 は、シードによる差 0.035〜0.040 よりずっと小さい）。重みが増えるだけなので**入れない**（`transformer_text.py` は完成版の `CFG` に戻した）。見立て：自己注意がすでに動画全体を見比べているので、平均との差を別に渡しても新しい情報にならなかった。`center` のキーは既定 False のまま残す
- 一番高いシード（0.348）は完成版のシード1（0.344）より少し上だが、3シードの中から一番良いものを拾って比べると偶然を拾うだけなので、平均で判断した

---

# 3. プロジェクトの終わり（2026-12-13）

**プロジェクトは、これで基本的に終了**。学習・ファインチューニング・特徴量変換・フロントエンドまで、一通りつながって動くことを確かめた。

## 3.1 最後に確かめたこと

| 日付 | 確かめたこと | 結果 |
| ---- | ------------ | ---- |
| 2026-12-09 | 字幕の完成版を本家に入れた（PR #2、`dbf92c5`）。FT 担当に4つを伝えた（2.8） | 済 |
| 2026-12-12 | 本家の最新（GRU の映像・音声の完成版、FT の学習・交差検証、`predict.py`、特徴量変換、`highlight_eval.py` の1秒短い動画の修正）を自分の main に取り込んだ（709ad95）。衝突なし。`systems/`・`evaluation/` は本家と同じ | 済 |
| 2026-12-13 | チームが作ったデモ（動画 → `tools/pj5_evaluation.py extract` で特徴量 → `highlight/predict.py` で調整前・調整後の JSON → `frontend/index.html` で表示）の `demo` フォルダを、手元の `index.html` で開いた。グラフ・区間・区間の再生が動いた | 済 |

- FT 側の交差検証（`finetune/run_cv_all.sh`）は、字幕にこちらの完成版 `runs_game_nojp/transformer_text_text_seed1` を、映像・音声に GRU（`gru_visual_visual_seed2`・`gru_audio_audio_seed1`）を使っている
- デモの動画は著作権的にグレーなので、確認用だけにする。**動画ファイルはほかの場所に上げない**（リポジトリの中・共有フォルダ・チーム外に置かない。`demo` フォルダはリポジトリの外 `c:\pj-5\demo\` などに置く）。スライドには映像や画面キャプチャを入れず、スコアのグラフだけ（`index.html` のグラフ部分だけを切り取る、または JSON からグラフを描く）にし、動画の名前も出さない

## 3.2 このリポジトリにはないが、ほかの場所にあるもの

必要なのにここにないのは、大きい・個人情報や著作権がからむ・チームの決まりで commit しない、のどれかのため。

| もの | どこにあるか | 何に使う |
| ---- | ------------ | -------- |
| **人手評価のデータ**：問題ファイル（`questions_tune.json`・`questions_eval.json`・`questions_tune_r1〜r5.json`）、回答（`votes_tune_r*.csv`・`votes_eval_r*.csv`） | FT 担当の手元・サーバ（問題ファイルの一部は手元にもあるが `.gitignore` で外れている） | FT（最終層の調整と、その効果の測定）。下の 3.3 |
| MoSu の元データ（`mosu/`：`mosu_gt.h5`・`mosu_metadata.csv`・`mosu_split.json`・`vocabulary.csv`）と特徴量 | サーバ（特徴量は Hugging Face から取る） | 学習データ作り・正解 CSV |
| 学習データ（`data_cod/`・`data_game_nojp/`） | サーバ | 学習 |
| 学習済みのベースモデル（`runs_game_nojp/` の `best.pt`・`summary.json`。字幕はこちら、映像・音声は GRU 担当） | サーバ | FT の入力、`predict.py` の `--models` |
| まとめて送られたモデル一式（`final_models`） | チームから共有 | `predict.py`（`--models`・`--ft`） |
| FT の結果（`runs_ft/{名前}/head_ft.pt`・`report.json`・`cv_report.json`・`cv_questions.csv`、`logs/*.log`） | FT 担当のサーバ | `predict.py` の `--ft`、報告の数字 |
| 問題に使う動画の特徴量（`outputs/features/{video_id}.npz`） | FT 担当・評価統合の担当 | `train_head.py` の `--features_dir`、`predict.py` |
| デモ（`demo` フォルダ：`○○__base.json`・`○○__ft.json`・動画） | チームから共有（手元ではリポジトリの外） | `index.html` での確認。**動画は外に出さない** |
| 日本語の動画の一覧（`ja_game_videos.csv`） | サーバ（`tools/find_ja_videos.py` の出力） | `ja_holdout.txt` を作る（`ei_tools/make_ja_holdout.py`） |
| 自分の評価の結果（`eval_cod/`・`eval_game_nojp/`） | サーバ | 2.6 の ρ の表 |
| 特徴量変換のモデル（CLIP・AST・RoBERTa・Whisper）と `.venv` | 使う人の環境（Hugging Face のキャッシュ、`uv sync`） | `pj5_evaluation.py extract` |

## 3.3 人手評価のデータの使い方

人手評価は、「モデルが選ぶ見どころが、人が見て良いと思う場面と合っているか」を確かめ、合うように最終層を調整するためのもの。MoSu の正解（よく見返された度合い）とは別の、人の判断のデータ。

1. **問題を作る**（`tools/make_questions.py`）：1問 = 1本の動画と、そこから切り出した15秒の候補3つ（MoSu でよく見返された区間の1位・2位、ランダムな区間。並びは MR1・MR2・R）。動画は `ja_holdout.txt` の日本語の動画（学習に使っていない動画）から選ぶ。`tune`（調整用）と `eval`（評価用）に分け、`tune` は5人分（r1〜r5）
2. **答えてもらう**（`human_eval.html`）：評価者が問題ファイルを読み込み、3つの候補を見て1〜3位をつける。結果は CSV（`votes_○○.csv`、rank 1〜3。飛ばした問題は status=skipped で、使わない）
3. **最終層を調整する**（`finetune/train_head.py`）：ベースモデルの本体（`encode`）は固定し、モダリティごとに `head`（`Linear(128, 1)`）と温度だけを、人の順位に合うように学び直す。段階A（温度だけ＝もともとどれくらい人と合っているか）→ 段階B（最終層も＝調整の効果）。結果は `runs_ft/{名前}/head_ft.pt`
   - ここで encode / head の形（（バッチ, 秒数, 128）・`Linear(128, 1)`）が要る。学習側が形をそろえたのはこのため
   - 学習側が `ja_holdout.txt` の動画を学習から外したのは、人手評価の動画をベースモデルが一度も見ていない状態で比べるため
4. **効果を測る**（`finetune/cross_validate.py`、まとめて回すのは `finetune/run_cv_all.sh`）：問題をチャンネル単位で分けて交差検証し、「モデルの1位が人の1位と一致した割合」を出す。比べる相手は、ランダム（0.333）・いつも MR1・調整前・調整後・人どうし（1人を外した多数決）。`--split fixed` なら、もともとの計画どおり tune で学習・eval で評価を1回だけ
5. **使う**（`highlight/predict.py --ft head_ft.pt`）：調整前と調整後の両方の JSON を書き出し、`frontend/index.html` で並べて見る

## 3.4 モデルの作り（発表で聞かれたときのために。2026-12-18）

### 何で作っているか

Python で Transformer を作る方法はいくつかある。

| 方法 | 例 | 特徴 |
| ---- | -- | ---- |
| **PyTorch の部品を使う** | `nn.TransformerEncoderLayer`・`nn.TransformerEncoder`・`nn.MultiheadAttention` | **今回はこれ**。ブロックが1行で作れる |
| PyTorch で自分で書く | 注意を行列計算から書く | 中身を自由に変えられるが手間がかかる |
| TensorFlow / Keras | `keras.layers.MultiHeadAttention`・KerasHub | PyTorch と同じ立場の別ライブラリ |
| JAX / Flax | `flax.linen.MultiHeadDotProductAttention` | 研究でよく使われる |
| Hugging Face Transformers | BERT・GPT-2 など | 学習済みのモデルを使える。設定だけ書いて一から学習もできる |
| 高速化のライブラリ | FlashAttention・xFormers | 注意の計算を速くする。上と組み合わせて使う |

今回は `nn.TransformerEncoderLayer` を `nn.TransformerEncoder` で `n_layers` 個積み重ねている（`systems/transformer.py` の `HighlightTransformer`）。

### Transformer ブロック

`nn.TransformerEncoderLayer` 1つが Transformer ブロック1つ。**ブロック数 L = 2**（改善前も完成版も）。

| ブロックの中身 | 今回 |
| -------------- | ---- |
| 自己注意（Multi-Head Attention） | ヘッド4つ、幅128（1ヘッド32次元） |
| 全結合（Feedforward） | 128 → 256 → 128、活性化は ReLU（PyTorch の既定） |
| 残差接続 | 注意と全結合のそれぞれ（部品に組み込み済み） |
| 正規化 | LayerNorm。Pre-LN（`norm_first=True`）。ブロックの後にもう1つ（`self.norm`） |

- 全結合は「予測の層」ではない。見どころの点数を出すのは、ブロックの後ろの `head`（`Linear(128, 1)`）
- GPT-3 Small との比較：GPT-3 Small はデコーダ（前の単語だけを見る）で L=12・幅768・ヘッド12・全結合3072・重み約1.25億。こちらはエンコーダ（全部の秒を前後とも見る）で L=2・幅128・ヘッド4・全結合256・重み約36万（364,033）。データが小さいので小さいモデルにしている

### 変えられるところ

| 項目 | 変えられるか |
| ---- | ------------ |
| ブロック数 L | `CFG` の `n_layers` |
| dropout | `CFG` の `dropout`（完成版 0.3） |
| 注意のかかり方 | `CFG` の `alibi`（近い秒を重く見る）だけ |
| ヘッド数 | ファイル先頭の定数 `N_HEAD = 4`（`CFG` にはない） |
| 全結合の幅 | 定数 `D_FF = 256`（`CFG` にはない） |
| 幅 | `D_MODEL = 128`。encode の出力は128次元という決まり（1.2）なので変えない |
| 残差接続・正規化の位置・活性化 | 部品の中で固定（Pre-LN・ReLU）。変えるなら `nn.TransformerEncoderLayer` の引数（`activation="gelu"` など）か、ブロックを自分で書く |

### L = 2 にした理由

- 最初の2は、ベースコードに入っていた値。なぜ2かは記録にない（データが小さい・幅128と小さい・速くメモリも少ない、のためと考えられる）
- 完成版も2のままにしたのは実験から：cod・字幕で3層を試し、0.390 → 0.392（+0.002。学習ごとの揺れの範囲）。重みは 364,033 → 496,513 に増え、学習も遅くなる。成績が同じなので小さい2層を残した（1.7、2.6 の 2026-12-08）
- 発表での答え方：「最初はベースの設定。3層も試したが変わらなかったので、軽い2層にした」

### ヘッドとは、4 にした理由

- **ヘッド**＝注意の計算1回分。各秒が Query（何を探すか）・Key（どんな秒か）・Value（渡す中身）を作り、Query と全部の秒の Key を比べて「どの秒にどれだけ注目するか」を決め、その割合で Value を混ぜる
- **Multi-Head**＝これを何通りか並べて計算し、最後につなげる。ヘッドごとに別の見方（近くの秒・似た場面・動画全体など）を学べる
- 幅128を4つに分け、1ヘッド32次元で計算する。ヘッド数を変えても重みの数は変わらない（見方の数と、1つの見方の細かさを分け合う）
- 4にした理由も記録にない（ベースコードの値）。考えられる理由：
  - 幅128はヘッド数で割り切れる必要がある（1・2・4・8・16…）
  - 8なら16次元、16なら8次元になり、1つの見方が粗くなる。論文や GPT-3 Small は1ヘッド64次元前後（768 ÷ 12 = 64）
  - データが小さく、見方を増やしても学ぶ材料が足りない
- **ヘッド数は実験で比べていない**。聞かれたら「幅128を割り切れて、1ヘッドの次元が小さくなりすぎない4にした。比べてはいない」と答える

## 3.5 層の数を増やして試す方法（4〜8層で行う。2026-12-18 にファイルを作った）

**可能**。`n_layers` は好きな数にでき、`transformer.py` は変えなくてよい。

### 見込み

| L | 重みの数 |
| - | -------- |
| 2（完成版） | 364,033 |
| 3（試し済み） | 496,513 |
| 4 | 628,993 |
| 5 | 761,473 |
| 6 | 893,953 |
| 7 | 1,026,433 |
| 8 | 1,158,913 |
| 9 | 1,291,393 |

- 1層増えるごとに重みが 132,480 個増える。学習の時間とメモリも、層の数にほぼ比例して増える（9層なら2層の3〜4倍くらい）
- 3層で変わらなかったので、大きく伸びる見込みは低い。データが小さいので、深くすると過学習しやすい
- メモリ：注意は（バッチ × ヘッド × 秒数 × 秒数）の表を層ごとに作る。a100_1g（10GB）で足りるかは試さないとわからない。`CUDA out of memory` で止まったら a100_3g に替える

### 手順

1. **層の数ごとに別のファイルを作る**。`transformer_text.py` の `CFG` を書き替えて回すと、`train.sbatch` がシードごとにファイルを読み直すので、途中で別の設定に変わってしまう（1.5）。別ファイルなら5つを同時に出せる。`train.py` は `systems.{--system の名前}` を読むので、名前は自由に付けられる

   ```python
   # systems/transformer_text_l5.py（l4〜l8 を作ってある。数字だけ違う）
   from systems.transformer import make

   CFG = {"in_norm": True, "dropout": 0.3, "n_layers": 5}  # 完成版の設定で層の数だけ変える
   build_model, train_one_epoch = make(CFG, modality="text")
   ```

2. **サーバに送る**（`scp` で `systems/` に置く）

3. **5つ出す**（データは 1.7 の表と比べられる cod。比べる相手は2層 0.390・3層 0.392）

   ```bash
   for L in 4 5 6 7 8; do
     sbatch -J try_text_l$L -p a100_1g --gres=gpu:1g.10gb:1 --qos=low \
       --export=ALL,SYSTEM=transformer_text_l$L,MODALITY=text,DATA=data_cod,OUT=runs_try_layers jobs/train.sbatch
   done
   ```

   - 結果は `runs_try_layers/transformer_text_l5_text_seed0` のように、層の数ごとに分かれて残る
   - 3シード × 5つ＝15回の学習になる。GPU が混んでいるなら、まず 4 と 8 だけ出して、差があれば間を埋める

4. **比べる**：2.6「比べ方」と同じ。`pred_val.csv` を1つのフォルダに名前を分けて集め、`compare` で ρ・MAE・top10 を並べる。3シードの平均で、2層（0.390）と比べる

5. **後片付け**：`transformer_text_l*.py` は試し用なので本家には入れない（PR に含めない。終わったら消す）
