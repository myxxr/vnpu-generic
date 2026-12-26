#!/usr/bin/env python3
"""bge-base-zh-v1.5 Chinese semantic retrieval on Allwinner A733 NPU (int16, 1 NBG)."""
import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from _common import ROOT, load_engine

DEFAULT_CORPUS = [
    "全志A733芯片内置3TOPS算力的NPU神经网络处理器",
    "香橙派4 Pro开发板可以运行Ubuntu操作系统",
    "红烧肉是一道经典的中式家常菜，主要原料是五花肉",
    "今天北京天气晴朗，最高气温二十五摄氏度",
    "中国队在足球比赛中取得了胜利",
    "苹果手机由位于美国库比蒂诺的苹果公司设计生产",
    "Python是一种简单易学的高级编程语言",
    "北京故宫是明清两代的皇家宫殿，位于北京中轴线中心",
    "机器学习是人工智能的一个重要分支领域",
    "周末我们打算去爬山和露营",
]
DEFAULT_QUERIES = ["NPU算力是多少", "怎么做红烧肉", "北京的天气怎么样", "哪家公司做手机", "Python是什么"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(ROOT / "models/bge_zh"))
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--query", action="append", help="query text(s); default runs 5 demo queries")
    ap.add_argument("--text", action="append", help="custom corpus sentence(s) to index")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lib", default=None)
    args = ap.parse_args()

    tok_path = args.tokenizer or str(Path(args.model) / "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    eng = load_engine(args.model, args.lib)
    seq = args.seq
    onm = eng.manifest["model_output_names"][0]

    def encode(text):
        ids = list(tok.encode(text).ids)[:seq]
        n = len(ids)
        feeds = {
            "input_ids": np.array(ids + [0] * (seq - n), dtype=np.int64)[None],
            "attention_mask": np.array([1] * n + [0] * (seq - n), dtype=np.int64)[None],
            "token_type_ids": np.zeros((1, seq), dtype=np.int64),
        }
        import time
        t0 = time.perf_counter()
        out = eng.run(feeds)
        ms = (time.perf_counter() - t0) * 1000.0
        h = out[onm]
        vec = h.reshape(-1, h.shape[-1])[0]  # CLS token
        return vec / (np.linalg.norm(vec) + 1e-12), ms

    corpus = args.text if args.text else DEFAULT_CORPUS
    # warmup
    encode("warmup")
    cvecs, cms = [], []
    for s in corpus:
        v, ms = encode(s)
        cvecs.append(v); cms.append(ms)
    cmat = np.stack(cvecs)

    print(f"bge-base-zh-v1.5 on NPU (seq={seq}): corpus encode mean={np.mean(cms):.1f}ms ({len(corpus)} docs)")
    for q in (args.query or DEFAULT_QUERIES):
        qv, qms = encode(q)
        sims = cmat @ qv
        top = np.argsort(-sims)[:3]
        print(f"\nQuery ({qms:.1f}ms): {q}")
        for r, i in enumerate(top):
            print(f"  #{r+1} sim={sims[i]:.4f}  {corpus[i]}")


if __name__ == "__main__":
    main()
