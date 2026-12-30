import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from veri import kelimeler, yukle

ADAY = 20


class Bm25:
    def __init__(self, metinler):
        self.bm = BM25Okapi([kelimeler(m) for m in metinler])

    def ara(self, soru):
        return self.bm.get_scores(kelimeler(soru))


class Yogun:
    def __init__(self, ad, metinler):
        self.model = SentenceTransformer(ad, device="cuda")
        self.model.half()
        # ince ayarli model 256 ile kaydedilmis, uzun paragraflarin sonu kesiliyordu
        self.model.max_seq_length = 512
        # e5 modelleri query: / passage: on ekiyle egitilmis, eklemeyince sonuc bozuluyor
        self.belge = self.model.encode(["passage: " + m for m in metinler], batch_size=32,
                                       normalize_embeddings=True, convert_to_numpy=True)

    def ara(self, soru):
        q = self.model.encode(["query: " + soru], normalize_embeddings=True, convert_to_numpy=True)[0]
        return self.belge @ q


def rrf(*skorlar, k=60):
    # sira tabanli birlestirme, skorlarin olcegi farkli oldugu icin dogrudan toplamiyorum
    toplam = np.zeros(len(skorlar[0]))
    for s in skorlar:
        sira = np.empty(len(s))
        sira[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
        toplam += 1.0 / (k + sira)
    return toplam


def siralama(skor):
    return np.argsort(-skor, kind="stable")


def olc(siralar, dogrular):
    konum = []
    for sira, d in zip(siralar, dogrular):
        yer = np.where(sira == d)[0]
        konum.append(int(yer[0]) + 1 if len(yer) else 10 ** 6)
    konum = np.array(konum)
    return {
        "R@1": float(np.mean(konum <= 1)), "R@5": float(np.mean(konum <= 5)),
        "R@10": float(np.mean(konum <= 10)), "R@20": float(np.mean(konum <= 20)),
        "MRR@10": float(np.mean(np.where(konum <= 10, 1.0 / konum, 0.0))),
    }, konum.tolist()


def calistir(duzey, ince_ayar, sonuc_dir):
    paragraflar, cumleler, sorular = yukle()
    belgeler = paragraflar if duzey == "paragraf" else cumleler
    metinler = [b["metin"] for b in belgeler]
    test = [s for s in sorular if s["taraf"] == "test"]
    dogrular = [s[duzey] for s in test]
    print(duzey, len(metinler), "belge,", len(test), "test sorusu")

    yontemler = {"BM25": Bm25(metinler)}
    yontemler["e5-small"] = Yogun("intfloat/multilingual-e5-small", metinler)
    yontemler["e5-base"] = Yogun("intfloat/multilingual-e5-base", metinler)
    if ince_ayar:
        yontemler["e5-small ince ayar"] = Yogun(ince_ayar, metinler)

    skorlar, sureler = {}, {}
    for ad, y in yontemler.items():
        y.ara(test[0]["soru"])
        t = time.perf_counter()
        skorlar[ad] = [y.ara(s["soru"]) for s in test]
        sureler[ad] = (time.perf_counter() - t) / len(test) * 1000

    skorlar["Hibrit (BM25 + e5-base)"] = [rrf(a, b) for a, b in zip(skorlar["BM25"], skorlar["e5-base"])]
    sureler["Hibrit (BM25 + e5-base)"] = sureler["BM25"] + sureler["e5-base"]
    if ince_ayar:
        skorlar["Hibrit (BM25 + e5-small ince ayar)"] = [rrf(a, b) for a, b in zip(skorlar["BM25"], skorlar["e5-small ince ayar"])]
        sureler["Hibrit (BM25 + e5-small ince ayar)"] = sureler["BM25"] + sureler["e5-small ince ayar"]

    siralar = {ad: [siralama(s) for s in sk] for ad, sk in skorlar.items()}

    # yeniden siralama icin kucuk modelleri bellekten atiyorum, 4 gb kart icin
    for y in yontemler.values():
        if hasattr(y, "model"):
            del y.model
    torch.cuda.empty_cache()
    rer = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=512)
    rer.model.half()
    for taban in ["Hibrit (BM25 + e5-base)", "e5-base"]:
        yeni, t = [], None
        for i, (s, sira) in enumerate(zip(test, siralar[taban])):
            if i == 1:
                t = time.perf_counter()
            aday = sira[:ADAY]
            p = rer.predict([(s["soru"], metinler[j]) for j in aday], batch_size=ADAY)
            yeni.append(np.concatenate([aday[np.argsort(-p, kind="stable")], sira[ADAY:]]))
        ad = taban + " + yeniden sıralama"
        siralar[ad] = yeni
        sureler[ad] = sureler[taban] + (time.perf_counter() - t) / (len(test) - 1) * 1000

    sonuc, konumlar = {}, {}
    for ad, sr in siralar.items():
        m, konumlar[ad] = olc(sr, dogrular)
        m["ms"] = sureler[ad]
        sonuc[ad] = m
        print(f"{ad:45s} " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))

    sonuc_dir.mkdir(exist_ok=True)
    (sonuc_dir / f"sonuc_{duzey}.json").write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    (sonuc_dir / f"konum_{duzey}.json").write_text(json.dumps(
        {"soru_id": [s["id"] for s in test], "konum": konumlar}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--duzey", choices=["paragraf", "cumle"], default="paragraf")
    ap.add_argument("--ince_ayar", default="model/e5_small_ince_ayar")
    ap.add_argument("--sonuc", default="sonuclar")
    a = ap.parse_args()
    ia = a.ince_ayar if a.ince_ayar and Path(a.ince_ayar).exists() else None
    calistir(a.duzey, ia, Path(a.sonuc))
