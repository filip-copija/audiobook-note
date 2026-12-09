# Format scenariusza audio (wersja 1)

Plik tekstowy UTF-8, rozszerzenie `.txt`. Czyta go aplikacja desktopowa (TTS) linia po linii.

## Nagłówek (pierwsze linie, każda zaczyna się od `#`)

```
# TYTUL: Kryptografia postkwantowa i lokalne LLM – 7–8 grudnia 2026
# TRYB: lektor             (lektor | podcast)
# GLOSY: L=zenski          (lektor: L=meski|zenski; podcast: A=..., B=...)
# WERSJA: 1
```

Głosy są opisane rolą (`meski`/`zenski`), nie nazwą silnika – konkretny głos dobiera aplikacja.

## Treść

| Linia | Znaczenie |
|---|---|
| `A: tekst` / `B: tekst` / `L: tekst` | wypowiedź mówcy; jedna linia = jedna wypowiedź (max ok. 400 znaków, dłuższe dziel) |
| `[ROZDZIAL: nazwa]` | początek rozdziału (znacznik rozdziału w MP3) |
| `[PAUZA: 1.5]` | cisza w sekundach |
| pusta linia | ignorowana |
| `//` na początku | komentarz, ignorowany |

## Zapis pod syntezę mowy

- Skróty pisz tak, jak mają zabrzmieć, gdy TTS mógłby je źle przeczytać: „em-el-kem” zamiast „ML-KEM”, „er-es-a” zamiast „RSA”, „ka-wu kesz” zamiast „KV cache”, „te-el-es” zamiast „TLS”. Przy pierwszym użyciu można dodać nazwę słownie („standard em-el-kem, dawniej Kyber”).
- Liczby: proste zapisz cyframi („24 gigabajty”), złożone słownie, gdy kolejność czytania jest niejednoznaczna („dwa do dziesiątej”).
- Bez symboli: `→ × ^ / % ~ ≈ ±`, nawiasów z wzorami, emoji, markdownu.
- Krótkie zdania (do ok. 25 słów), naturalna interpunkcja – przecinek i kropka sterują pauzami.
