"""Replay base manifests using the audited implementation's RNG call order."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys


def replay(corpus_path, bases_path):
    digest = sha256(corpus_path.read_bytes()).hexdigest()
    if digest != "5e5ddc10a7c706256a257ba068f8cf62038f04e01b620f8a454f57fd405a0f37":
        raise ValueError("Unexpected corpus SHA-256")
    groups = defaultdict(lambda: defaultdict(list))
    with corpus_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            tag = (row["id"], row["domain"], row["intent"])
            groups[tag[1]][tag[2]].append(tag)
    with bases_path.open() as stream:
        manifest = [json.loads(line) for line in stream]
    if len(manifest) != 200:
        raise ValueError("Expected 200 bases")
    cases = [(n, local_id) for n in (300, 600) for local_id in range(100)]
    differences = []
    compared = 0
    for t, ((n, local_id), record) in enumerate(zip(cases, manifest, strict=True)):
        seed = 200000 + t
        rng = Random(seed)
        order = rng.sample(sorted(groups), 10)
        predicted = []
        for domain in order:
            intent, = rng.sample(sorted(groups[domain]), 1)
            predicted.extend(rng.sample(groups[domain][intent], n // 10))
        observed = [(r["id"], r["domain"], r["intent"]) for r in record["samples"]]
        if (record["t"], record["sample_size"], record["base_id"], record["seed"]) != (t, n, local_id, seed):
            differences.append((t, "metadata"))
        if len(observed) != n:
            differences.append((t, "size"))
        for pos, (expected, actual) in enumerate(zip(predicted, observed)):
            if expected != actual:
                differences.append((t, pos, tuple(k for k, a, b in
                                    zip(("id", "domain", "intent"), expected, actual) if a != b)))
            compared += 1
    print(f"Python {sys.version.split()[0]}; corpus SHA-256 {digest}")
    print(f"逐位置核對 {len(manifest)} 個基底、{compared} 筆 ID／領域／意圖；"
          f"差異 {len(differences)} 處。")
    if differences:
        raise ValueError(f"First differences (base, position, fields): {differences[:20]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--bases", type=Path, required=True)
    args = parser.parse_args()
    print("""第二階段實作審查
sampling_pool 依清洗列序附加同意圖語句。draw 以 Random(200000+t) 對排序領域做一次全抽，對每個抽出領域的排序意圖做一次單抽，隨即從該意圖清洗列序清單做一次無放回抽樣。各領域都入選且位置等機率，各域 15 個意圖等機率，給定意圖後，各語句以 b/該意圖句數的機率入選。同一基底各意圖互斥，母體 ID 與文字全域唯一。149 和 150 句意圖的語句邊際機率略有不同，源自規格的等意圖、等配額設計。未見造成分布偏離的實作路徑。
plan 的規模與編號、replaced 的 m=rb、build_records 的 200000+t 與 210000+3t+j 均符合規格。替換以 default_rng 每類排列一次，由 copies 取分離的目標與來源片段並循環。build_records 為記錄排列另開同種子的 RNG，來源函式的亂數流不受影響。區間常數符合 280000、280001、280002，實際區間呼叫未在審查範圍。
check_records 驗證清單覆蓋、標籤、配額、類別連續、配對與集中度。其驗證範圍未涵蓋種子欄位、已存 permutations 的一致性與跨清單基底去重。第一階段另核對前述種子及去重，並直接由種子比對全部所用來源索引。permutations 欄位未獨立驗證。
以下基底重建借用實作定義的 RNG、排序及呼叫次序。重建腳本獨立逐筆比對，未匯入實作，亂數次序來自程式。""", flush=True)
    replay(args.corpus, args.bases)


if __name__ == "__main__":
    main()
