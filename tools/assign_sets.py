"""
assign_sets.py ― 人手評価の動画を、ジャンルごとに「調整用（tune）」と「評価用（eval）」に分ける

使い方: python tools/assign_sets.py --eval_per_genre 5
入力:   ja_game_videos.csv（find_ja_videos.py の出力）
出力:   ja_game_videos_sets.csv（genre 列と、split 列 = tune / eval / 空 を書き込んだもの。元の split は orig_split 列に残す）
        → make_questions.py --videos ja_game_videos_sets.csv --splits tune（または eval）で問題を作る
        画面に、ジャンル × 調整用・評価用の本数

決まり:
  ・使うのは train と test の日本語の動画（val は試行で使ったので使わない）。
    train の日本語の動画はベースモデルの学習から外す（ja_holdout.txt）ので、test と同じく「見たことのない動画」として扱える
  ・ジャンルはタグから決める（下の GENRES。上から順に、最初に当てはまったもの）
  ・maybe_not_play=1（PV など）は使わない
  ・同じチャンネルの動画は、必ず同じ側（調整用か評価用のどちらか）に入れる（似た動画で評価して甘くならないように）
  ・評価用はジャンルごとに --eval_per_genre 本まで。チャンネルの動画を全部入れても枠を超えないときだけ評価用に入れる
    （1つのチャンネルが評価用を占めないように。動画の多いチャンネルは調整用になる）。残りは調整用
"""
import argparse, csv, random
from collections import Counter, defaultdict

GENRES = [  # （ジャンル名, タグに含まれていれば当てはまる文字列）
    ("GTA", ["Grand Theft Auto"]),  # GTA を FPS より先に（「GTA5 の FPS 視点」の動画が FPS に入らないように）
    ("FPS", ["Call of Duty", "Battlefield", "First-person shooter"]),
    ("格闘", ["Fighting game", "Dragon Ball", "Street Fighter", "Smash"]),
    ("ストラテジー", ["Strategy video game", "Clash of Clans"]),
    ("ポケモン", ["Pokémon"]),
]
USE_SPLITS = {"train", "test"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", default="ja_game_videos.csv")
    p.add_argument("--out", default="ja_game_videos_sets.csv")
    p.add_argument("--eval_per_genre", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def genre_of(r):
    tags = f"{r.get('genre_tags', '')}|{r.get('other_tags', '')}"
    return next((g for g, keys in GENRES if any(k in tags for k in keys)), "")


def main():
    args = parse_args()
    with open(args.videos, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(args.seed)
    by_genre = defaultdict(lambda: defaultdict(list))  # ジャンル → チャンネル → 行
    for r in rows:
        r["orig_split"], r["genre"], r["split"] = r["split"], genre_of(r), ""
        if r["orig_split"] in USE_SPLITS and r.get("maybe_not_play", "0") != "1" and r["genre"]:
            by_genre[r["genre"]][r.get("channel", "") or r["video_id"]].append(r)

    side_of = {}  # チャンネル → tune / eval（ジャンルをまたいでも、同じチャンネルは同じ側）
    for g, _ in sorted(GENRES, key=lambda x: sum(len(v) for v in by_genre[x[0]].values())):  # 動画の少ないジャンルから決める
        chans = by_genre[g]
        n_eval = sum(len(v) for ch, v in chans.items() if side_of.get(ch) == "eval")
        names = sorted(ch for ch in chans if ch not in side_of)
        rng.shuffle(names)
        for ch in names:
            # 評価用に入れるのは、そのチャンネルの動画を全部入れても枠を超えないときだけ（動画の多いチャンネルは調整用へ）
            fits = n_eval + len(chans[ch]) <= args.eval_per_genre
            side_of[ch] = "eval" if fits else "tune"
            if fits:
                n_eval += len(chans[ch])
        for ch, v in chans.items():
            for r in v:
                r["split"] = side_of[ch]

    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        fields = list(rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    count = Counter((r["genre"], r["split"]) for r in rows if r["split"])
    print(f"{'ジャンル':8s} {'調整用':>6s} {'評価用':>6s}  （元の split：評価用のうち test の本数）")
    for g, _ in GENRES:
        ev_test = sum(1 for r in rows if r["genre"] == g and r["split"] == "eval" and r["orig_split"] == "test")
        print(f"{g:8s} {count[(g, 'tune')]:6d} {count[(g, 'eval')]:6d}  （{ev_test}）")
    print(f"合計     {sum(v for (g, s), v in count.items() if s == 'tune'):6d} "
          f"{sum(v for (g, s), v in count.items() if s == 'eval'):6d}")
    shared = {r.get("channel") for r in rows if r["split"] == "eval"} & {r.get("channel") for r in rows if r["split"] == "tune"}
    shared.discard("")
    print("調整用と評価用の両方にいるチャンネル:", sorted(shared) if shared else "なし")
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
