---
name: audiobook-note
description: Use when the user types /audiobook-note (with optional parameters like period, focus topics, exclusions, tone, mode) or asks to turn their Claude conversations from a period into a learning note - PDF source, a verified audio script for a desktop TTS app, and a NotebookLM prompt.
---

# /audiobook-note – rozmowy z Claude → notatka do nauki + scenariusz audio

Wywołanie: `/audiobook-note <parametry>`. Wynik **zawsze** to trzy pliki:
1. **PDF** – notatka do czytania (źródło),
2. **scenariusz `.txt`** – zweryfikowany tekst do aplikacji TTS (format: `references/format_scenariusza.md`),
3. **`prompt_notebooklm.txt`** – alternatywa: prompt do NotebookLM.

Nie zadawaj pytań – parametry interpretuj sam, wątpliwości rozstrzygaj rozsądnie i odnotuj w jednym zdaniu odpowiedzi.

**Folder skilla** (`<folder-skilla>` niżej) to katalog z tym plikiem SKILL.md. Jeśli nie znasz ścieżki: `find / -name check_note.py -path "*audiobook-note*" 2>/dev/null | head -1` (folder nadrzędny `scripts/`).

## 0. Parametry

Parametry to cały tekst po `/audiobook-note` (swobodny język):

| Parametr | Przykłady | Domyślnie |
|---|---|---|
| **Okres** | „3 dni”, „tydzień”, „wczoraj”, „od 1 grudnia” | wczoraj + dziś |
| **Nacisk** | „z naciskiem na RSA”, „głównie o Qwen” | brak – tematy proporcjonalnie |
| **Wykluczenia** | „bez kwestii o diecie”, „pomiń GitHub” | brak |
| **Tryb** | „lektor” (jeden głos czyta notatkę), „podcast” (dialog – tylko na wyraźną prośbę) | lektor |
| **Długość** | „krótko” (~5 min), „długo” (~20 min) | ~12 min |
| **Ton** | „ton: stanowczy”, „luźno”, „dla laika” | z profilu tonu (krok 2) |
| **Język** | „po angielsku” | język, w którym użytkownik pisze |

Reguły:
- „N dni” = dziś i N−1 poprzednich dni (data lokalna). „Tydzień” = 7 dni.
- **Wykluczenie** usuwa temat ze wszystkich trzech plików. Nie wspominaj w nich o pominięciu.
- **Nacisk**: temat idzie pierwszy i zajmuje ok. połowę objętości.
- Brak pasujących rozmów → powiedz krótko, nie twórz plików.

## Cel i zakres: tylko wiedza, bez pracy i danych prywatnych

Notatka utrwala **wiedzę, której użytkownik nauczył się w danym okresie**. Nie jest raportem z pracy.

**Wykluczone zawsze**:
- **Praca użytkownika**: wszystko, co dotyczy jego pracodawcy – jednostki, projekty, zgłoszenia i ich numery, reguły biznesowe, nazwy pól i procedur, współpracownicy, spotkania, decyzje, zadania. Listę firmy, projektów i osób weź z `<folder-skilla>/references/praca.md` (prywatny plik użytkownika; jeśli go brak – rozpoznawaj pracę z kontekstu rozmów i z profilu użytkownika). Rozmowa w całości o pracy → pomiń całą.
- **Dane prywatne**: imiona i nazwiska, loginy, e-maile, telefony, adresy, nazwy kont, finanse, zdrowie, miejsce zamieszkania, sprzęt i nazwy urządzeń użytkownika.
- **Konfiguracja i sekrety**: pliki i fragmenty konfiguracji, komendy, ścieżki, nazwy plików, hosty, IP, porty, URL-e, klucze, tokeny, hasła, zmienne środowiskowe, „jak mam to u siebie ustawione”.

**Rozmowy mieszane**: zostaw tylko wiedzę ogólną. Przykład: pytanie o firmową maszynę z omówieniem modelu językowego → tylko model (architektura, wymagania w ogólności), bez maszyny, firmy i konfiguracji. Narzędzia opisuj pojęciowo, nigdy komendą czy konfiguracją. W razie wątpliwości: jeśli fragment ma sens tylko w kontekście firmy lub sprzętu użytkownika – pomiń.

## Zasady wierności (po teście NotebookLM)

Audycja ma utrwalać wiedzę, więc poprawność jest ważniejsza niż efekt:
- **Tylko to, co wynika z rozmów**, plus wyraźnie oznaczone uzupełnienia („pojęcia obok”, „wskazówki”) – i to wyłącznie pewne fakty.
- **Nie łącz tematów, których rozmowy nie łączyły** (np. modelu językowego z atakami, jeśli o tym nie było mowy).
- **Bez przesady**: żadnych „absolutnie”, „rewolucja”, „wstrząs”, „upadek”; skala zagrożeń dokładnie jak w źródle; bez futurologii na końcu.
- **Częste nieporozumienia**: dla każdego tematu 1–3 typowe błędne odczytania ze sprostowaniem (np. „rozłożenie RSA-896 to nie złamanie RSA-2048”, „forward secrecy nie chroni przed odszyfrowaniem nagranej sesji przez komputer kwantowy”, „sito ciała liczbowego to nie brute force”).
- Tematy drobne (pojedyncze pytanie) – akapit lub słowniczek, nie osobny rozdział.

## 1. Zbierz rozmowy

- `recent_chats` z `after` = początek okresu (zapas na strefę czasową), `n` = 20; przy 20 wynikach stronicuj przez `before` (max ok. 5 wywołań). Pomiń bieżącą rozmowę.
- **Klasyfikacja**: każdą rozmowę oznacz *wiedza* / *praca* / *mieszana*. Odrzuć *praca* oraz rozmowy w całości o tematach wykluczonych parametrem. Z *mieszanych* notuj tylko część ogólną. Zachowaj listę do odpowiedzi.
- Pozostałe czytaj `read_conversation` od początku i dalej po `next_page_token` do końca.
- Notuj osobno: **wiadomości użytkownika** (profil tonu), pytania, kluczowe odpowiedzi, liczby, nazwy.
- **Korekty**: gdy użytkownik poprawił Claude albo Claude sam się poprawił, bierz tylko wersję poprawioną.

## 2. Profil tonu

Z wiadomości użytkownika (i jego profilu, jeśli jest w kontekście) ustal:
- **Język** – domyślny język wszystkich plików.
- **Poziom** dla każdego tematu – ekspert / praktyk / początkujący (dziedzina zawodowa: ekspert; nowy temat, np. „czym jest kubit”: praktyk, wyjaśniaj od podstaw).
- **Styl** – *stanowczy* (prosi „krótko”, „wniosek?”) → wniosek najpierw, bez asekuracji; *wyjaśniający* (prosi o analogie, przykłady) → analogie i „dlaczego”.
- **Gęstość** – zwięźle vs rozbudowanie.

Parametr „ton:” nadpisuje profil. Zapisz go w jednej linii, np. „PL · ekspert AI / praktyk krypto · stanowczy z analogiami · zwięźle”.

## 3. Grupowanie

1. Wypisz wszystkie pojęcia i wątki, połącz duplikaty z różnych rozmów.
2. Hierarchia: **dziedzina** (`##`) → **temat** (`###`) → podtematy w akapitach. Zwykle 2–5 dziedzin.
3. Kolejność: temat z naciskiem → technika → wiedza ogólna; w dziedzinie od podstaw do szczegółów.

## 4. Notatka (Markdown → `zrodlo.md` → PDF)

```
# <Tematy> – notatki z <daty>
<akapit wstępny: jakie dziedziny, 2–3 zdania>

## <Dziedzina>
### <Temat>
**W skrócie.** 2–3 zdania: najważniejszy wniosek.
<Jak to działa – od podstaw do szczegółów>
**Stan na <data>.** liczby, daty, wersje (tylko tematy aktualne).
**Częste nieporozumienia.** 1–3 sprostowania.
**Pojęcia obok.** 3–5 pokrewnych terminów spoza rozmów, po jednym zdaniu.
**Praktyczne wskazówki.** 2–4 zdania.

## Słowniczek
- **Termin** – definicja w jednym zdaniu.

## Najważniejsze wnioski
- jedno zdanie na dziedzinę
```

Zasady: artykuł o tematach, nie streszczenie czatów – bez „pytałeś”, „rozmawialiśmy”, „rozdział pierwszy”, metakomentarzy. Pytania zamieniaj w treść. Ton wg profilu. Bez tabel, bloków kodu, komend, ścieżek, URL-i. Fakty zależne od czasu w „pojęciach obok” – sprawdź wyszukiwarką albo pomiń. Sprawdź literówki.

## 5. Scenariusz audio (`<Tytul>_scenariusz.txt`)

Format i zasady zapisu pod TTS: `<folder-skilla>/references/format_scenariusza.md` – przeczytaj go przed pisaniem.

**Domyślnie (tryb lektor) scenariusz to ta sama notatka, przygotowana do czytania na głos** – ten sam tekst, ta sama kolejność, żadnych nowych treści ani skrótów treści. Zmieniasz tylko formę:
- nagłówek `###` → `[ROZDZIAL: nazwa tematu]`, a pierwsze zdanie rozdziału może nazwać temat; `##` (dziedzina) → `[PAUZA: 1]` + jedno zdanie zapowiadające dziedzinę,
- etykiety sekcji czytaj naturalnie: „W skrócie.” → „W skrócie:”, „Częste nieporozumienia.” → „Częste nieporozumienia:” itd.,
- listy → pełne zdania; słowniczek → krótki rozdział „Słowniczek” (termin, potem definicja),
- skróty, liczby i symbole zapisz pod TTS (wg `format_scenariusza.md`),
- jedna linia `L:` = jeden akapit lub 1–3 zdania (do ok. 400 znaków).

Długość wynika z notatki (ok. 140 słów na minutę). Parametr „krótko”/„długo” zmienia długość **notatki**, a scenariusz zawsze jej odpowiada.

**Tryb podcast** (tylko gdy użytkownik o niego poprosi): dialog A (pyta jak słuchacz) i B (wyjaśnia), na podstawie notatki, bez nowych faktów i bez sztucznych zachwytów.

**Weryfikacja scenariusza** (obowiązkowa): porównaj z notatką akapit po akapicie – nic nie dodane, nic nie pominięte, liczby i nazwy identyczne, skróty zapisane pod TTS. Popraw przed zapisem.

## 6. Kontrola wycieków (obowiązkowa, przed PDF)

```bash
python3 <folder-skilla>/scripts/check_note.py zrodlo.md 
python3 <folder-skilla>/scripts/check_note.py <Tytul>_scenariusz.txt 
```

Skrypt sam wczytuje prywatne terminy z `references/prywatne_terminy.txt` i `~/.config/audiobook-note/prywatne_terminy.txt` (jeśli istnieją). Oba wyniki muszą brzmieć **„WYNIK: CZYSTO”**. Przy trafieniach przepisz fragment i uruchom ponownie. Fałszywe trafienie → przeformułuj zdanie, nie ignoruj. Skrypt to siatka bezpieczeństwa – sam też przeczytaj tekst.

## 7. PDF

```bash
python3 <folder-skilla>/scripts/md_to_pdf.py zrodlo.md "<Tytul>.pdf"
```

Obsługuje `#`, `##`, `###`, akapity, listy `-`, `**pogrubienie**`, `*kursywa*` i polskie znaki. Brak fontów → `fonts-dejavu` albo skill pdf.

## 8. Prompt do NotebookLM (`prompt_notebooklm.txt`)

```
USTAWIENIA (wybierz ręcznie): format Deep Dive, długość Domyślna, język <polski>

PROMPT (wklej):
Zrób audycję edukacyjną o tematach ze źródła dla słuchacza: <poziom per dziedzina>.
Omów kolejno tematy: <lista>. <Najwięcej czasu poświęć: <temat z naciskiem>.>
Ton: <z profilu, np. rzeczowy i stanowczy – najpierw wniosek, potem uzasadnienie>.
Wyjaśnienia: <z profilu>.
Opieraj się wyłącznie na źródle. Nie dodawaj informacji ani wniosków spoza niego i nie łącz tematów, których źródło nie łączy.
Nie wyolbrzymiaj zagrożeń ani osiągnięć; unikaj słów absolutnie, bezwzględnie, rewolucyjny. Zachowaj liczby, daty i nazwy ze źródła.
Omów sprostowania częstych nieporozumień i praktyczne wskazówki.
Nie komentuj dokumentu ani jego nagłówków i nie zaczynaj od opisu źródła. Zakończ podsumowaniem wniosków ze źródła, bez spekulacji o przyszłości.
```

Długość „Domyślna” celowo – w testach dłuższe audycje dopisywały treści spoza źródła.

## 9. Odpowiedź (zawsze ten sam, krótki układ)

1. Wyślij PDF, scenariusz i `prompt_notebooklm.txt` przez SendUserFile (nazwy: litery, cyfry, `_ - .`).
2. Jedna linia: okres · dziedziny (nacisk pogrubiony) · pominięte · tryb i szacowana długość · profil tonu · kontrola wycieków: CZYSTO.
3. Krótka lista klasyfikacji rozmów: tytuł → wiedza / praca (pominięta) / mieszana (co zostało).
4. Jedno zdanie: „Scenariusz wczytaj do aplikacji audiobook-note i kliknij Generuj; alternatywnie wgraj PDF do NotebookLM z promptem z pliku.”

Nic więcej – bez opisu kroków pracy i bez dodatkowych propozycji.
