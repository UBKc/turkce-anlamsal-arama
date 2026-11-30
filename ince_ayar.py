import argparse
import random
import time

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import get_linear_schedule_with_warmup

from veri import yukle


def gruplar(ciftler, boyut, rng):
    # ayni metin ayni grupta iki kez olursa yanlis negatif olur, o yuzden ayiriyorum
    kalan = ciftler[:]
    rng.shuffle(kalan)
    while kalan:
        grup, gorulen, bekleyen = [], set(), []
        for c in kalan:
            if len(grup) < boyut and c[1] not in gorulen:
                grup.append(c)
                gorulen.add(c[1])
            else:
                bekleyen.append(c)
        yield grup
        kalan = bekleyen


def kodla(model, metinler):
    girdi = model.preprocess(metinler)
    girdi = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in girdi.items()}
    return F.normalize(model(girdi)["sentence_embedding"], dim=-1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kayit", default="model/e5_small_ince_ayar")
    ap.add_argument("--epoch", type=int, default=3)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    paragraflar, cumleler, sorular = yukle()
    egitim = [s for s in sorular if s["taraf"] == "egitim"]
    # hem paragraf hem cumle duzeyinde arayacagim icin iki turlu cifti de kullaniyorum
    ciftler = [("query: " + s["soru"], "passage: " + paragraflar[s["paragraf"]]["metin"]) for s in egitim]
    ciftler += [("query: " + s["soru"], "passage: " + cumleler[s["cumle"]]["metin"]) for s in egitim]
    print(len(ciftler), "cift")

    model = SentenceTransformer("intfloat/multilingual-e5-small", device="cuda")
    model.max_seq_length = 256
    boyut = 16
    adim = sum(1 for _ in gruplar(ciftler, boyut, random.Random(0))) * a.epoch
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(opt, int(adim * 0.1), adim)
    olcek = torch.amp.GradScaler()

    t = time.time()
    model.train()
    for ep in range(a.epoch):
        toplam, n = 0.0, 0
        for grup in gruplar(ciftler, boyut, rng):
            with torch.autocast("cuda", dtype=torch.float16):
                q = kodla(model, [g[0] for g in grup])
                p = kodla(model, [g[1] for g in grup])
                # gruptaki diger metinler negatif, sicaklik 0.05 (olcek 20)
                kayip = F.cross_entropy(q @ p.T * 20, torch.arange(len(grup), device="cuda"))
            opt.zero_grad()
            olcek.scale(kayip).backward()
            olcek.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            olcek.step(opt)
            olcek.update()
            plan.step()
            toplam += kayip.item()
            n += 1
        print(f"epoch {ep + 1} kayip {toplam / n:.4f} adim {n} sure {time.time() - t:.0f} sn")
    model.eval()
    model.save(a.kayit)
    print("kaydedildi", a.kayit, f"{time.time() - t:.0f} sn")
