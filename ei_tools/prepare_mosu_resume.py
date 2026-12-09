"""
ei_tools/prepare_mosu_resume.py ― tools/prepare_mosu.py を、途中から再開できるようにしたもの（EI 個人用）

使い方: tools/prepare_mosu.py とまったく同じ引数で、ファイル名だけ替えて打つ（サーバの ~/pj-5 で）
    python ei_tools/prepare_mosu_resume.py --cluster 1 --n_train 0 --n_val 0 --modality text \
        --exclude_list ja_holdout.txt --remote --out data_game_nojp

prepare_mosu.py との違い（動画の選び方・出力の形・splits の書き方は同じ。選び方は prepare_mosu.py の関数をそのまま使う）
  ・特徴量と正解の .npy がもう両方あって、ちゃんと読める動画は飛ばす → 途中で止まっても、打ち直せば続きから
  ・ネット越しの読み込みで一時的なエラー（Hugging Face の 502 Bad Gateway など）が出たら、待ってから読み直す
    （30秒・1分・2分・4分・8分。5回続けて失敗したら止まる。打ち直せば、そこから続く）
  ・.npy は一時ファイルに書いてから名前を変える → 書いている途中で止まっても、壊れたファイルが残らない

tools/prepare_mosu.py（チーム共通）は書き替えない。サーバで git pull するときにぶつからないようにするため
"""
import os, sys, time

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import prepare_mosu as pm  # noqa: E402

WAITS = [30, 60, 120, 240, 480]  # 読み直すまでの待ち時間（秒）


def done(path):
    """.npy が最後まで書かれていて、読めるか（ヘッダと大きさだけ見る）"""
    try:
        np.load(path, mmap_mode="r")
        return True
    except Exception:
        return False


def save(path, a):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, a)
    os.replace(tmp, path)


def main():
    args = pm.parse_args()
    if args.count_only:
        return pm.main()  # 本数だけなら元のものをそのまま使う

    # 動画の選び方は prepare_mosu.py の main() と同じ（関数もそのまま使う）
    import ast, csv, json
    split = json.load(open(pm.fetch_small("mosu_split.json", args.mosu_dir)))
    with open(pm.fetch_small("mosu_metadata.csv", args.mosu_dir), encoding="utf-8-sig") as f:
        meta = {r["video_id"]: r for r in csv.DictReader(f)}
    include = pm.tag_indices(args.include_tags, args.mosu_dir) if args.include_tags else set()
    exclude = pm.tag_indices(args.exclude_tags, args.mosu_dir) if args.exclude_tags else set()
    held_out = set()
    if args.exclude_list:
        with open(args.exclude_list, encoding="utf-8-sig") as f:
            held_out = {line.strip().split(",")[0] for line in f if line.strip()}
        print(f"{args.exclude_list} の {len(held_out)}本は使わない")

    def ok(vid):
        if vid in held_out:
            return False
        if args.cluster is not None and int(meta[vid]["cluster_id"]) != args.cluster:
            return False
        tags = set(ast.literal_eval(meta[vid]["labels"]))
        if include and not tags & include:
            return False
        return not tags & exclude

    rng = np.random.default_rng(args.seed)
    chosen = {"train": pm.pick(split["train_keys"], args.n_train, ok, rng),
              "val": pm.pick(split["val_keys"], args.n_val, ok, rng)}
    test = set(split["test_keys"])
    assert not test & (set(chosen["train"]) | set(chosen["val"])), "testの動画が混ざっている"
    print(f"使う: train {len(chosen['train'])}本 / val {len(chosen['val'])}本")

    for d in [f"features/{args.modality}", "labels", "splits"]:
        os.makedirs(f"{args.out}/{d}", exist_ok=True)

    feat = pm.open_features(args)

    def read(vid):
        nonlocal feat
        for n, wait in enumerate(WAITS + [None]):
            try:
                return np.asarray(feat[vid], dtype=np.float32)
            except Exception as e:  # 502 など。ファイルを開き直して読み直す
                if wait is None:
                    raise
                print(f"  読み込みエラー（{type(e).__name__}: {str(e)[:80]}）。{wait}秒待って読み直す（{n + 1}/{len(WAITS)}）", flush=True)
                time.sleep(wait)
                try:
                    feat.close()
                except Exception:
                    pass
                feat = pm.open_features(args)

    skipped = 0
    with h5py.File(pm.fetch_small("mosu_gt.h5", args.mosu_dir), "r") as gt:
        for name, keys in chosen.items():
            for i, vid in enumerate(keys):
                fx = f"{args.out}/features/{args.modality}/{vid}.npy"
                fy = f"{args.out}/labels/{vid}.npy"
                if done(fx) and done(fy):
                    skipped += 1
                    continue
                x = read(vid)
                y = np.asarray(gt[vid]["gt_score"], dtype=np.float32)
                save(fx, x)
                save(fy, y)
                print(f"{name} {i + 1}/{len(keys)} {vid} 特徴量{x.shape} 正解{y.shape}", flush=True)
            with open(f"{args.out}/splits/{name}.txt", "w") as f:
                f.write("\n".join(keys))
            print(f"{name} の {len(keys)}本が終わった（splits/{name}.txt を書いた）", flush=True)
    feat.close()
    print(f"完了: train {len(chosen['train'])}本 / val {len(chosen['val'])}本 → {args.out}/（testは未使用。"
          f"前回までにできていて飛ばしたのは {skipped}本）")


if __name__ == "__main__":
    main()
