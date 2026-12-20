"""Write the Turkish benchmark report (results/benchmark_raporu.md) and its charts from the files in results/.

Every number in the tables comes from the result files, so run this again whenever they change:
    python scripts/benchmark_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIGURES = RESULTS / "figures"
AI = "safe:models/eight_car.pt"
DRIVERS = {
    AI: "Yapay zekâ + kurallar",
    "models/eight_car.pt": "Yapay zekâ, kuralsız",
    "light:40": "Trafik ışığı, 40 s",
    "light:60": "Trafik ışığı, 60 s",
    "split:80": "Trafik ışığı, 80 s, yönler sırayla",
}
LIGHTS = ("light:40", "light:60", "split:80")
BLUE, GRAY, INK, SOFT = "#2a78d6", "#a3a29c", "#1f1f1d", "#6b6a64"


def num(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def percent(share: float, digits: int = 1) -> str:
    return "%" + num(100.0 * share, digits)


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def bars(axis, title: str, values: dict[str, float], digits: int) -> None:
    names = list(values)[::-1]
    colors = [BLUE if name == AI else GRAY for name in names]
    axis.barh([DRIVERS[name] for name in names], [values[name] for name in names], color=colors, height=0.55)
    for row, name in enumerate(names):
        axis.annotate(
            num(values[name], digits), (values[name], row), (5, 0), textcoords="offset points", va="center", color=INK
        )
    axis.set_title(title, loc="left", fontsize=11, color=INK)
    axis.set_xlim(0, 1.18 * max(values.values()))
    axis.xaxis.set_visible(False)
    axis.tick_params(axis="y", length=0, colors=INK)
    axis.spines[["top", "right", "bottom"]].set_visible(False)
    axis.spines["left"].set_color(SOFT)


def draw_benchmark(results: dict) -> None:
    panels = [
        ("Araç başına bekleme (s)", "waiting_s_per_car", 1, 1.0),
        ("Araç başına batarya enerjisi (Wh)", "energy_wh_per_car", 1, 1.0),
        ("Benzinli araçta CO₂ (g), start-stop sistemiyle", "petrol_co2_stop_start_g_per_car", 1, 1.0),
        ("8 aracın geçiş süresi (s)", "time_until_all_crossed_s", 1, 1.0),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(11, 5.2), constrained_layout=True)
    for axis, (title, key, digits, scale) in zip(axes.flat, panels, strict=True):
        bars(axis, title, {name: scale * results[name][key] for name in (AI, *LIGHTS)}, digits)
    figure.savefig(FIGURES / "benchmark.png", dpi=160)
    plt.close(figure)


def draw_position_errors(faults: dict) -> None:
    sizes = [0.0, 0.5, 1.0, 2.0, 3.0]
    figure, axis = plt.subplots(figsize=(7.5, 3.6), constrained_layout=True)
    lines = (("without_answers", GRAY, "önlemsiz"), ("with_answers", BLUE, "LiDAR ve güvenlik payıyla"))
    for side, color, label in lines:
        shares = [100.0 * faults[side]["none" if s == 0.0 else f"gps={s:g}"]["collision_rate"] for s in sizes]
        axis.plot(sizes, shares, color=color, linewidth=2, marker="o", markersize=6)
        axis.annotate(f"{label}: %{num(shares[-1])}", (sizes[-1], shares[-1]), (8, 0), textcoords="offset points",
                      va="center", color=INK)  # fmt: skip
    axis.set_title("Konum hatasına göre kazalı bölümlerin oranı (%)", loc="left", fontsize=11, color=INK)
    axis.set_xlabel("Konum hatasının standart sapması (m)", color=SOFT)
    axis.set_xlim(-0.05, 4.7)
    axis.set_xticks(sizes, [num(s) for s in sizes])
    axis.grid(axis="y", color="#e4e3de", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=SOFT, length=0)
    axis.spines[["top", "right", "left"]].set_visible(False)
    figure.savefig(FIGURES / "position_errors.png", dpi=160)
    plt.close(figure)


def change(comparisons: list[dict], reference: str, key: str, source: str = AI) -> str:
    entry = next(c for c in comparisons if c["source"] == source and c["reference"] == reference)[key]
    low, high = sorted((-entry["low"], -entry["high"]))
    if round(1000 * low) == round(1000 * high):
        return percent(-entry["change"])
    return f"{percent(-entry['change'])} ({num(100 * low)}–{num(100 * high)})"


def fault_name(text: str) -> str:
    names = {
        "none": lambda _: "arıza yok",
        "loss": lambda v: f"mesaj kaybı {percent(v, 0)}",
        "delay": lambda v: f"mesajlar {num(v)} s gecikmeli",
        "outage": lambda v: f"{v:g} s boyunca hiç mesaj yok",
        "gps": lambda v: f"konum hatası {num(v)} m",
        "silent": lambda _: "bir aracın vericisi susuyor",
        "lidar": lambda _: "tüm LiDAR'lar arızalı",
        "brake": lambda v: "ani fren (6,5 m/s²)" if v > 6 else f"ani fren ({v:g} m/s²)",
    }
    parts = []
    for item in text.split(","):
        name, _, value = item.partition("=")
        parts.append(names[name](float(value or 0)))
    return " + ".join(parts)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    benchmark, faults, repeats = (load(f"eight_car_{n}.json") for n in ("benchmark", "faults", "repeats"))
    study = load("settings_study.json")
    results, comparisons = benchmark["results"], benchmark["comparisons"]
    draw_benchmark(results)
    draw_position_errors(faults)
    ai, episodes = results[AI], results[AI]["episodes"]

    driving = table(
        ["Sürücü", "Kazalı bölüm", "Tüm araçlar geçti", "Bekleme (s)", "Yolculuk (s)", "8 aracın geçişi (s)",
         "Araç/saat", "Ortalama sarsıntı (m/s³)"],
        [[label, percent(r["collision_rate"]), percent(r["all_cross_rate"]), num(r["waiting_s_per_car"]),
          num(r["travel_s_per_car"]), num(r["time_until_all_crossed_s"]), num(r["flow_cars_per_h"], 0),
          num(r["mean_abs_jerk_mps3"], 2)] for name, label in DRIVERS.items() for r in [results[name]]],
    )  # fmt: skip
    emissions = table(
        ["Sürücü", "Enerji (Wh)", "Elektrikli CO₂ (g)", "Benzinli CO₂ (g)", "Benzinli CO₂, start-stop (g)",
         "Yakıt (g)", "NOx (mg)", "PM (mg)"],
        [[label, num(r["energy_wh_per_car"]), num(r["co2_g_per_car"]), num(r["petrol_co2_g_per_car"]),
          num(r["petrol_co2_stop_start_g_per_car"]), num(r["petrol_fuel_g_per_car"]),
          num(1000 * r["petrol_nox_g_per_car"]), num(1000 * r["petrol_pm_g_per_car"], 2)]
         for name, label in DRIVERS.items() for r in [results[name]]],
    )  # fmt: skip
    measures = {
        "wait_s": "Bekleme süresi", "travel_s": "Yolculuk süresi", "energy_wh": "Batarya enerjisi",
        "petrol_co2_stop_start_g": "Benzinli CO₂, start-stop sistemiyle",
        "petrol_co2_g": "Benzinli CO₂, motor rölantide", "petrol_nox_g": "NOx, motor rölantide",
        "petrol_pm_g": "PM, motor rölantide",
    }  # fmt: skip
    savings = table(
        ["Azalma", *(DRIVERS[light] for light in LIGHTS)],
        [[label, *(change(comparisons, light, key) for light in LIGHTS)] for key, label in measures.items()],
    )
    runs = repeats["results"]
    trainings = [(n, runs[f"safe:{n}"], runs[n]) for n in ("original", "seed_43", "seed_44")]
    reference = runs["light:40"]["energy_wh_per_car"]
    saved = [1.0 - rules["energy_wh_per_car"] / reference for _, rules, _ in trainings]
    repeated = table(
        ["Eğitim", "Kazalı bölüm, kuralsız", "Kazalı bölüm, kurallarla", "Enerji tasarrufu (40 s ışığa göre)"],
        [[{"original": "Asıl model"}.get(n, f"Tekrar, tohum {n[-2:]}"), percent(alone["collision_rate"]),
          percent(rules["collision_rate"]), percent(s)]
         for (n, rules, alone), s in zip(trainings, saved, strict=True)],
    )  # fmt: skip
    failures = table(
        ["Arıza", "Kaza, önlemsiz", "Kaza, önlemlerle", "Tamamlanamayan, önlemsiz", "Tamamlanamayan, önlemlerle"],
        [[fault_name(text), *(percent(faults[side][text][key]) for key in ("collision_rate", "timeout_rate")
          for side in ("without_answers", "with_answers"))] for text in faults["with_answers"]],
    )  # fmt: skip

    physx = load("physx_check.json")
    engines = table(
        ["Fizik motoru", "Sürücü", "Kazalı bölüm", "Tüm araçlar geçti", "Bekleme (s)", "Enerji (Wh)",
         "Enerji tasarrufu (40 s ışığa göre)"],
        [[engine, DRIVERS[name], percent(r["collision_rate"]), percent(r["all_cross_rate"]),
          num(r["waiting_s_per_car"]), num(r["energy_wh_per_car"]),
          "–" if name == "light:40" else change(data["comparisons"], "light:40", "energy_wh", name)]
         for engine, data in (("Newton", benchmark), ("PhysX", physx))
         for name in (AI, "models/eight_car.pt", "light:40") for r in [data["results"][name]]],
    )  # fmt: skip
    variants = {
        "normal_seed_42": "Normal ayarlar, tohum 42",
        "normal_seed_43": "Normal ayarlar, tohum 43",
        "normal_seed_44": "Normal ayarlar, tohum 44",
        "smallnet": "Küçük ağ (256 yerine 128 nöronlu katmanlar)",
        "bigsteps": "Büyük öğrenme adımları (KL eşiği 0,01 yerine 0,02)",
        "envs128": "512 yerine 128 paralel ortam",
        "gamma99": "Kısa planlama ufku (indirim katsayısı 0,995 yerine 0,99)",
        "no_gap_reward": "Zaman aralığı ödülü yok",
    }
    settings = table(
        ["Eğitim", "Kazalı bölüm, kuralsız", "Tamamlanamayan, kuralsız", "Kazalı bölüm, kurallarla",
         "Enerji değişimi, kurallarla (40 s ışığa göre)"],
        [[label, percent(study["results"][name]["collision_rate"]), percent(study["results"][name]["timeout_rate"]),
          percent(study["results"][f"safe:{name}"]["collision_rate"]),
          next(percent(c["energy_wh"]["change"]).replace("%-", "−%") for c in study["comparisons"]
               if c["source"] == f"safe:{name}")] for name, label in variants.items()],
    )  # fmt: skip

    crashes = round(ai["collision_rate"] * episodes)
    alone = percent(results["models/eight_car.pt"]["collision_rate"])
    report = f"""# Karşılaştırmalı performans ve emisyon raporu

Trafik ışıksız kavşakta V2V ile haberleşen 8 otonom araç, sabit zamanlı trafik ışığıyla karşılaştırılmıştır. Bu dosya
`scripts/benchmark_report.py` ile sonuç dosyalarından üretilir; elle değiştirmeyin.

## Özet

| Hedef (tez önerisi) | Sonuç (yapay zekâ + güvenlik kuralları) | Durum |
|---|---|---|
| 8+ aracın geçişinde sıfır kaza | {episodes} bölümde {crashes} kaza | sağlandı, yalnızca güvenlik kurallarıyla |
| %95+ başarılı geçiş | {percent(ai["all_cross_rate"])} | sağlandı |
| Beklemede %40+ azalma | {change(comparisons, "light:40", "wait_s")} | sağlandı |
| Enerjide %20+ azalma | {change(comparisons, "light:40", "energy_wh")} | **sınırda** |

Sonuçlar 40 s çevrimli ışığa göredir; denenen ışıklar içinde en az bekleten ve en az enerji harcatan budur.
Parantez içindeki değerler %95 güven aralığıdır. Enerji tasarrufu için "yaklaşık %20" denmelidir,
"%20'nin üzerinde" değil.

![Karşılaştırma](figures/benchmark.png)

## Yöntem

- **Senaryo:** Dört yolun her birinde iki araç vardır. İlk araç dur çizgisinden 140–160 m önce, ikincisi onun 20–35 m
  arkasında, 40–50 km/sa hızla başlar. Araçların %60'ı düz gider, %20'si sağa, %20'si sola döner.
- **Eşit koşullar:** Bütün sürücüler aynı {episodes} bölümü sürer: aynı başlangıç konumları, hızlar ve yönler. Fizik,
  direksiyon ve viraj hızları da aynıdır.
- **Trafik ışığı:** Sürücüler IDM modelini, SUMO'nun varsayılan ivme ve fren değerleriyle (2,6 ve 4,5 m/s²) kullanır.
  Evreler arasında 3 s sarı ve 2 s herkese kırmızı vardır.
- **Bekleme:** 0,5 m/s'nin altında geçen süre.
- **Batarya enerjisi:** VT-CPEM modeli (Fiori vd., 2016). Frenlemede geri kazanılan enerji düşülür; varışta 50 km/sa
  hıza yeniden çıkma enerjisi eklenir.
- **Elektrikli araçta CO₂:** Türkiye dağıtım şebekesi, 0,474 kg/kWh (2022, ETKB-EVÇED-FRM-042).
- **Benzinli araç:** SUMO'nun HBEFA 3.1 verisine uydurduğu Euro 4 denklemleri (sınıf PC_G_EU4). Aynı sürüşün benzinli
  bir araçla yapıldığı varsayılır.

## Sürüş

{driving}

## Enerji ve emisyon (araç başına)

{emissions}

Benzinli araç denklemleri duran bir araç için saniyede yaklaşık 2,6 g CO₂ verir. Bu yüksek bir değerdir ve ışıkta
bekleyen araçları olduğundan kötü gösterebilir. Bu nedenle motorun dururken kapandığı start-stop durumu da verilmiştir;
temkinli sonuç odur. PM yalnızca egzozdan çıkan parçacıkları kapsar, fren ve lastik aşınmasını kapsamaz.

## Trafik ışığına göre azalma

{savings}

## Sonuçlar tekrarlanabiliyor mu?

Eğitim, yeni rastgele tohumlarla iki kez baştan yapılmıştır. Her eğitimin son modeli aynı bölümlerde denenmiştir.

{repeated}

Ortalama tasarruf: {percent(sum(saved) / 3)}. Tekrarlarda güvenlik kurallarının durma payı ikinci aşamada 0,5 m yerine
1,0 m idi.

## PhysX ile doğrulama

Model Newton fizik motorunda (MuJoCo Warp) eğitilmiştir. Aynı bölümler, model yeniden eğitilmeden, tez önerisinde adı
geçen PhysX motorunda da sürülmüştür.

{engines}

Sonuçlar neredeyse aynıdır; model tek bir fizik motoruna bağlı değildir. Yalnızca görüntüden oluşan yol çizimi PhysX
denemesinde kullanılmamıştır; araçlar ayrı bir zemin üzerinde gittiği için bu, sürüşü etkilemez. Eğitim, arıza testleri
ve ayar karşılaştırması yalnızca Newton ile yapılmıştır.

## Eğitim ayarlarının karşılaştırması

Her denemede tek bir ayar değiştirilip eğitimin birinci aşaması (600 güncelleme) baştan yapılmıştır. Her eğitimin son
modeli, yukarıdaki tekrarlarla aynı 1024 bölümde denenmiştir. Asıl model bundan sonra enerjiye ağırlık veren ikinci bir
aşamadan geçtiği için buradaki tasarruflar onunkinden düşüktür.

{settings}

- Denenen hiçbir ayar normal ayarlardan açıkça daha iyi değildir; bu nedenle normal ayarlar korunmuştur.
- Zaman aralığı ödülü gereklidir: onsuz kuralsız kazalar çok artar ve enerji tasarrufu kaybolur.
- 128 ortamlı eğitim üç normal eğitimin hepsinden kötüdür, ama deneyimin yalnızca dörtte birini görmüştür.
- Kısa planlama ufkunda enerji tasarrufu üç normal eğitimin hepsinden düşüktür; kaza oranı onların aralığındadır.
- Küçük ağ ve büyük adımların farkları rastgele tohumların yarattığı farktan ayırt edilemez.

Her değişiklik yalnızca bir kez (tohum 42) eğitilmiştir; bu, sınırlı bir karşılaştırmadır, tam bir hiperparametre
optimizasyonu değildir. Kısa ufuklu ilk eğitim, geçersiz sayı (NaN) üreten bir öğrenme adımıyla bozulmuş ve baştan
yapılmıştır. Nedeni bulunamamıştır. Eğitim programı artık böyle adımları atlar.

## Arıza testleri

Her satır 1024 bölümdür. Sürücü her satırda yapay zekâ + güvenlik kurallarıdır. "Önlemler" arızalara verilen
yanıtlardır: mesaj yaşının hesaba katılması, susan araçlar için anlaşılmış geçiş sırası, LiDAR ile mesafe ölçümü ve
konum doğruluğuna göre ek mesafe.

{failures}

![Konum hataları](figures/position_errors.png)

## Sınırlar

- {episodes} bölümde sıfır kaza, gerçek kaza oranının sıfır olduğunu kanıtlamaz: %95 güvenle yaklaşık %0,3'ün
  altındadır.
- Sıfır kaza için güvenlik kuralları gereklidir. Yapay zekâ tek başınayken kazalı bölüm oranı: {alone}.
- Yapay zekâ yalnızca hızı belirler; direksiyonu klasik bir denetleyici (Stanley) kullanır.
- Enerji tasarrufu başlangıç mesafesine bağlıdır. Plan hesaplarına göre 80–100 m'den başlayan araçlarda en fazla
  %15–16 mümkündür; 140–160 m bu nedenle seçilmiştir.
- Her bölümde tam 8 araç vardır. Sürekli trafik akışı denenmemiştir; "araç/saat" kavşağın kapasitesi değildir.
- Trafik ışığı sabit zamanlıdır. Trafiğe uyum sağlayan akıllı ışıklarla karşılaştırma yapılmamıştır.
- Yanlış bilgi gönderen araçlar, iki susan araç ve ıslak yol denenmemiştir.
- Arıza testleri yalnızca Newton fizik motorunda yapılmıştır, PhysX ile tekrarlanmamıştır.
"""
    (RESULTS / "benchmark_raporu.md").write_text(report)
    print(f"Wrote {RESULTS / 'benchmark_raporu.md'}")


if __name__ == "__main__":
    main()
