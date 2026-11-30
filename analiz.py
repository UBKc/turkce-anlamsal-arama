import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from veri import kelimeler, yukle

SONUC = Path("sonuclar")
GOSTER = ["BM25", "e5-small", "e5-small ince ayar", "e5-base", "Hibrit (BM25 + e5-base)",
          "e5-base + yeniden sıralama"]
ETIKET = ["BM25", "e5-small", "e5-small\nince ayar", "e5-base", "Hibrit\nBM25 + e5-base", "e5-base +\nyeniden sıralama"]


def soru_turu(soru):
    k = kelimeler(soru)
    for tur, ipuclari in [("kaç / ne kadar", ["kaç", "kadar"]), ("ne zaman / hangi yıl", ["zaman", "yıl", "yılında", "tarih"]),
                          ("kim", ["kim", "kimdi", "kimin", "kime", "kimler"]), ("nerede / nereye", ["nerede", "nereye", "nereden", "nere"]),
                          ("neden / nasıl", ["neden", "niçin", "niye", "nasıl"]), ("hangi", ["hangi"])]:
        if any(i in k or any(w.startswith(i) for w in k) for i in ipuclari):
            return tur
    return "ne / diğer"


def ortusme(soru, metin):
    # sorudaki kelimelerin yuzde kaci dogru cumlede birebir geciyor
    s = set(kelimeler(soru))
    return len(s & set(kelimeler(metin))) / max(len(s), 1)


if __name__ == "__main__":
    paragraflar, cumleler, sorular = yukle()
    sid = {s["id"]: s for s in sorular}
    k = json.loads((SONUC / "konum_cumle.json").read_text(encoding="utf-8"))
    test = [sid[i] for i in k["soru_id"]]
    konum = {ad: np.array(v) for ad, v in k["konum"].items()}
    rapor = {}

    # soru turune gore r@1
    turler = defaultdict(list)
    for i, s in enumerate(test):
        turler[soru_turu(s["soru"])].append(i)
    rapor["soru_turu"] = {t: {"n": len(ix), **{ad: float(np.mean(konum[ad][ix] <= 1)) for ad in GOSTER}}
                          for t, ix in sorted(turler.items(), key=lambda x: -len(x[1]))}

    # kelime ortusmesine gore r@1
    o = np.array([ortusme(s["soru"], cumleler[s["cumle"]]["metin"]) for s in test])
    dilim = {"%0-30": o < 0.3, "%30-50": (o >= 0.3) & (o < 0.5), "%50-70": (o >= 0.5) & (o < 0.7), "%70-100": o >= 0.7}
    rapor["ortusme"] = {d: {"n": int(m.sum()), **{ad: float(np.mean(konum[ad][m] <= 1)) for ad in GOSTER}}
                        for d, m in dilim.items()}

    # bm25 ile e5-base ayrismasi, ilk sirada
    b, e = konum["BM25"] <= 1, konum["e5-base"] <= 1
    rapor["ayrisma_r1"] = {"ikisi_dogru": int((b & e).sum()), "sadece_bm25": int((b & ~e).sum()),
                           "sadece_e5_base": int((~b & e).sum()), "ikisi_yanlis": int((~b & ~e).sum())}
    r = konum["e5-base + yeniden sıralama"] <= 1
    rapor["yeniden_siralama_r1"] = {"duzeltti": int((~e & r).sum()), "bozdu": int((e & ~r).sum())}
    (SONUC / "analiz.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rapor, indent=2, ensure_ascii=False))

    # ornekler
    satir = []
    for baslik, maske in [("sadece BM25 ilk sirada buldu", b & ~e), ("sadece e5-base ilk sirada buldu", ~b & e),
                          ("yeniden siralamadan sonra da ilk 10'da yok", konum["e5-base + yeniden sıralama"] > 10)]:
        satir.append(f"== {baslik} ({int(maske.sum())}) ==")
        for i in np.where(maske)[0][:8]:
            s = test[i]
            satir.append(f"soru: {s['soru']}\ncevap: {s['cevap']}\ndogru cumle: {cumleler[s['cumle']]['metin']}\n")
    (SONUC / "ornekler.txt").write_text("\n".join(satir), encoding="utf-8")

    # grafik: iki duzeyde r@1 ve r@10
    fig, eksen = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, duzey, baslik in zip(eksen, ["paragraf", "cumle"], ["Paragraf düzeyi (240 belge)", "Cümle düzeyi (1.218 belge)"]):
        m = json.loads((SONUC / f"sonuc_{duzey}.json").read_text(encoding="utf-8"))
        x = np.arange(len(GOSTER))
        ax.bar(x - 0.2, [m[a]["R@1"] for a in GOSTER], 0.4, label="Recall@1", color="#3b6ea8")
        ax.bar(x + 0.2, [m[a]["R@10"] for a in GOSTER], 0.4, label="Recall@10", color="#9fbfdf")
        for xi, a in zip(x, GOSTER):
            ax.text(xi - 0.2, m[a]["R@1"] + 0.01, f"{m[a]['R@1']:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(ETIKET, fontsize=8)
        ax.set_title(baslik)
        ax.set_ylim(0.5, 1.05)
        ax.grid(axis="y", alpha=0.3)
    eksen[0].set_ylabel("oran")
    fig.suptitle("XQuAD Türkçe, test yarısı (24 makale, 555 soru)")
    tut, ad = eksen[0].get_legend_handles_labels()
    fig.legend(tut, ad, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.92), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(SONUC / "karsilastirma.png", dpi=150)
