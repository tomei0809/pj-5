"""
split_for_raters.py ― 問題ファイルを評価者ごとに分ける（1問を5人のうち3人が答える形）

使い方: python tools/split_for_raters.py --questions questions_tune.json
        python tools/split_for_raters.py --questions questions_tune.json --raters r1 r2 r3 r4 r5 --per_question 3
入力:   make_questions.py が作った問題ファイル
出力:   questions_tune_r1.json, questions_tune_r2.json, ...（評価者は自分のファイルだけを回答ページで読み込む）
        set_id は元のまま（回答の CSV は votes_tune_r1.csv … になり、まとめて train_head.py に渡せる）

割り振り:
  5人から3人を選ぶ組み合わせ（10通り）を、問題に順番に割り当てる
  → 1人が答えるのは全体の6割、どの2人も同じ数の問題で一緒になる
  ジャンルが偏らないように、ジャンルごとに並べてから順に割り当てる
"""
import argparse, itertools, json, os, random
from collections import Counter, defaultdict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", required=True)
    p.add_argument("--raters", nargs="+", default=["r1", "r2", "r3", "r4", "r5"])
    p.add_argument("--per_question", type=int, default=3)  # 1問に答える人数
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.questions, encoding="utf-8") as f:
        qset = json.load(f)
    qs = list(qset["questions"])
    rng = random.Random(args.seed)
    by_genre = defaultdict(list)
    for q in qs:
        by_genre[q.get("genre", "")].append(q)
    ordered = []
    for g in sorted(by_genre):
        rng.shuffle(by_genre[g])
        ordered += by_genre[g]
    combos = list(itertools.combinations(args.raters, args.per_question))
    rng.shuffle(combos)

    assigned = defaultdict(list)
    pairs = Counter()
    for i, q in enumerate(ordered):
        who = combos[i % len(combos)]
        for r in who:
            assigned[r].append(q)
        for a, b in itertools.combinations(sorted(who), 2):
            pairs[(a, b)] += 1

    base, _ = os.path.splitext(args.questions)
    for r in args.raters:
        mine = sorted(assigned[r], key=lambda q: q["question_id"])
        with open(f"{base}_{r}.json", "w", encoding="utf-8") as f:
            json.dump({**{k: v for k, v in qset.items() if k != "questions"}, "rater": r, "questions": mine},
                      f, ensure_ascii=False, indent=1)
        genres = dict(Counter(q.get("genre", "") for q in mine))
        print(f"{r}: {len(mine)}問（約{len(mine) * 1.5:.0f}分） → {base}_{r}.json  {genres}")
    print(f"問題 {len(qs)}問、1問 {args.per_question}人（組み合わせ {len(combos)}通りを順に割り当て）")
    print("2人が一緒に答える問題の数:", min(pairs.values()), "〜", max(pairs.values()))


if __name__ == "__main__":
    main()
