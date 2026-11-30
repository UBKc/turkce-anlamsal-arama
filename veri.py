import json
import random
import re
from pathlib import Path

VERI = Path(__file__).parent / "data" / "xquad.tr.json"


def kucuk(s):
    # python lower() I harfini i yapiyor, turkcede dogrusu noktasiz i
    return s.replace("I", "ı").replace("İ", "i").lower()


def kelimeler(s):
    return re.findall(r"\w+", kucuk(s))


def cumlelere_bol(metin):
    # her cumlenin metindeki baslangicini da tutuyorum, cevabin hangi parcada oldugunu bulmak icin
    parcalar = []
    bas = 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9\"“(])", metin):
        parcalar.append((bas, metin[bas:m.start()]))
        bas = m.end()
    parcalar.append((bas, metin[bas:]))
    return [(b, p.strip()) for b, p in parcalar if p.strip()]


def yukle(seed=0):
    makaleler = json.loads(VERI.read_text(encoding="utf-8"))["data"]
    # ayni makalenin sorulari ayni tarafta kalsin diye makaleye gore boluyorum
    sira = list(range(len(makaleler)))
    random.Random(seed).shuffle(sira)
    egitim_mak = set(sira[: len(sira) // 2])

    paragraflar, cumleler, sorular = [], [], []
    for mi, mak in enumerate(makaleler):
        taraf = "egitim" if mi in egitim_mak else "test"
        for p in mak["paragraphs"]:
            # bom karakteri uzunlugu bozmasin diye bosluga ceviriyorum
            metin = p["context"].replace("﻿", " ")
            pid = len(paragraflar)
            paragraflar.append({"id": pid, "makale": mak["title"], "taraf": taraf, "metin": metin.strip()})
            cumle_ids = []
            for b, c in cumlelere_bol(metin):
                cumle_ids.append((b, len(cumleler)))
                cumleler.append({"id": len(cumleler), "paragraf": pid, "taraf": taraf, "metin": c})
            for q in p["qas"]:
                bas = q["answers"][0]["answer_start"]
                cid = [i for b, i in cumle_ids if b <= bas][-1]
                sorular.append({
                    "id": q["id"], "soru": q["question"].strip(), "cevap": q["answers"][0]["text"],
                    "makale": mak["title"], "taraf": taraf, "paragraf": pid, "cumle": cid,
                })
    return paragraflar, cumleler, sorular


if __name__ == "__main__":
    p, c, s = yukle()
    for taraf in ["egitim", "test"]:
        print(taraf,
              len({x["makale"] for x in p if x["taraf"] == taraf}), "makale",
              sum(x["taraf"] == taraf for x in p), "paragraf",
              sum(x["taraf"] == taraf for x in c), "cumle",
              sum(x["taraf"] == taraf for x in s), "soru")
    print("toplam", len(p), len(c), len(s))
