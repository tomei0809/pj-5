"""
ei_tools/make_ja_holdout.py ― ja_holdout.txt（学習から外す日本語の動画の一覧）を作り、人手評価の動画が全部入っているかを確かめる（EI 個人用）

使い方（サーバの ~/pj-5 で。先に python tools/find_ja_videos.py で ja_game_videos.csv を作っておく）:
    source .venv/bin/activate
    python ei_tools/make_ja_holdout.py

決まり（FT 担当の回答、2026-12-09）
  ・範囲は「train に入っている日本語の動画すべて」＝ ja_game_videos.csv の split が train の video_id
  ・人手評価の問題に出る動画のうち、元が train のものが全部入っていること（元が test の動画は、もともと学習に使わないので入らなくてよい）
  ・PV や BGM などで人手評価から外した動画（ja_exclude.txt）も、日本語なら外したままでよい

入力:   ja_game_videos.csv（find_ja_videos.py の出力）
        questions_tune_r*.json・questions_eval.json（人手評価の問題。tune は評価者ごとに分かれているので全部読む）
        mosu/mosu_split.json（問題ファイルの split は tune / eval なので、元の split はここで調べる）
出力:   ja_holdout.txt（1行に1つの video_id。prepare_mosu.py --exclude_list で読む）
        人手評価の動画に、ja_holdout.txt に無いものがあれば、表示して終了コード 1 で止まる
"""
import argparse, csv, glob, json, sys
from collections import Counter


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", default="ja_game_videos.csv")
    p.add_argument("--out", default="ja_holdout.txt")
    p.add_argument("--questions", nargs="*", default=None)  # 指定なしなら questions_tune_r*.json と questions_eval.json
    p.add_argument("--split", default="mosu/mosu_split.json")
    return p.parse_args()


def main():
    args = parse_args()

    # 1. ja_holdout.txt を作る
    with open(args.videos, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    holdout = sorted({r["video_id"] for r in rows if r["split"] == "train"})
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(holdout) + "\n")
    print(f"{args.videos}：日本語の動画 {len(rows)}本（{dict(Counter(r['split'] for r in rows))}）")
    print(f"→ {args.out} に train の {len(holdout)}本を書いた")

    # 2. 人手評価の動画のうち、元が train のものが全部入っているか
    files = args.questions or sorted(glob.glob("questions_tune_r*.json")) + ["questions_eval.json"]
    split = json.load(open(args.split, encoding="utf-8"))
    split_of = {v: s for s in ("train", "val", "test") for v in split[f"{s}_keys"]}
    h = set(holdout)
    missing = {}
    for name in files:
        qs = json.load(open(name, encoding="utf-8"))["questions"]
        vids = sorted({q["video_id"] for q in qs})
        orig = Counter(split_of.get(v, "?") for v in vids)
        train = [v for v in vids if split_of.get(v) == "train"]
        miss = [v for v in train if v not in h]
        missing.update({v: name for v in miss})
        print(f"{name}：動画 {len(vids)}本（元の split {dict(orig)}）、元が train {len(train)}本、うち {args.out} に無い: {miss}")

    if missing:
        print(f"\nNG：人手評価の動画のうち {len(missing)}本が {args.out} に入っていない。"
              f"取得の間に消えた動画などで日本語と判定できなかった可能性がある。{args.out} に足してから続ける")
        sys.exit(1)
    print(f"\nOK：人手評価の動画で、元が train のものは全部 {args.out} に入っている")


if __name__ == "__main__":
    main()
