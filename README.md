# Prognozy WIG20

Strona z prognozą zmienności i zwrotu na następną sesję dla każdej spółki z WIG20. Po sesji porównuje prognozę z wynikiem.

## Uruchomienie (ok. 10 minut)

1. Na github.com kliknij **New repository**, nazwij je np. `wig20-prognozy`, wybierz **Public** i kliknij **Create repository**. Na darmowym koncie GitHub Pages działa tylko w repozytorium publicznym.
2. Kliknij **uploading an existing file**. Przeciągnij całą zawartość rozpakowanego folderu (nie sam folder) i kliknij **Commit changes**.
3. Sprawdź, czy w repozytorium jest folder `.github`. Komputer często go ukrywa. Jeśli go brakuje, kliknij **Add file → Create new file**, wpisz nazwę `.github/workflows/prognozy.yml` i wklej treść pliku `prognozy.yml.txt` z paczki.
4. Wejdź w **Settings → Pages** i w polu **Source** wybierz **GitHub Actions**.
5. Wejdź w **Actions → Prognozy WIG20 → Run workflow**.
6. Gdy przy zadaniu pojawi się zielony znaczek, strona działa pod adresem `https://TWOJ-LOGIN.github.io/wig20-prognozy/`.

Potem wszystko dzieje się samo: prognozy liczą się w dni robocze po 22:37 (latem po 23:37). GitHub potrafi uruchomić zadanie z opóźnieniem. Druga próba jest rano, przed otwarciem GPW.

## Co oznaczają wyniki

- **Zmienność** to typowa skala ruchu kursu w ciągu jednej sesji, razem z luką na otwarciu.
- **Test** to prognoza odtworzona wstecz przy pierwszym uruchomieniu; model zna wtedy tylko wcześniejsze dane.
- **Na żywo** to prognoza zapisana przed otwarciem sesji. Skrypt nigdy jej nie zmienia, a historia commitów pokazuje, kiedy powstała.

## Modele

- Zmienność: HAR na zmienności spółki i rynku z 1, 5 i 21 sesji oraz VIX.
- Zwrot: Elastic Net na stopach zwrotu, momentum, wolumenie, becie i VIX.
- Oba uczą się codziennie od nowa na 10 latach danych wszystkich spółek.

## Utrzymanie

- **Zmiana składu WIG20:** popraw listę `SPOLKI` na początku `update.py`.
- **Czerwony krzyżyk w Actions:** zwykle chwilowy brak danych z Yahoo Finance. Kliknij **Re-run jobs**. Yahoo to źródło nieoficjalne i może się zmienić bez zapowiedzi.

To wynik modelu statystycznego, a nie porada inwestycyjna.
