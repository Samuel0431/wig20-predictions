"""Prognozy zmienności i zwrotu dla spółek WIG20 na następną sesję.

Uruchamiany codziennie po zamknięciu giełdy w USA (patrz .github/workflows).
1. pobiera notowania (Yahoo Finance) i VIX,
2. rozlicza wcześniejsze prognozy,
3. zapisuje nową prognozę; zapisanych prognoz nigdy nie zmienia,
4. tworzy pliki JSON, które czyta strona w folderze docs/.
"""
import argparse, io, json, sys, time, urllib.request
from datetime import date, datetime, time as clock, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, LinearRegression

ROOT = Path(__file__).resolve().parent
WAW, NY = ZoneInfo("Europe/Warsaw"), ZoneInfo("America/New_York")

# Skład WIG20 od 16.12.2026. Po zmianie w indeksie popraw tę listę.
# Drugi element: symbole w Yahoo Finance, sprawdzane po kolei.
SPOLKI = {
    "ALR": ("Alior Bank", ["ALR.WA"]),
    "ALE": ("Allegro", ["ALE.WA"]),
    "BFT": ("Benefit Systems", ["BFT.WA"]),
    "BDX": ("Budimex", ["BDX.WA"]),
    "CDR": ("CD Projekt", ["CDR.WA"]),
    "DNP": ("Dino Polska", ["DNP.WA"]),
    "EBP": ("Erste Bank Polska", ["EBP.WA", "SPL.WA"]),
    "KTY": ("Grupa Kęty", ["KTY.WA"]),
    "KGH": ("KGHM", ["KGH.WA"]),
    "KRU": ("Kruk", ["KRU.WA"]),
    "LPP": ("LPP", ["LPP.WA"]),
    "MBK": ("mBank", ["MBK.WA"]),
    "MDV": ("Modivo", ["MDV.WA", "CCC.WA"]),
    "PKN": ("Orlen", ["PKN.WA"]),
    "PEO": ("Pekao", ["PEO.WA"]),
    "PCO": ("Pepco", ["PCO.WA"]),
    "PGE": ("PGE", ["PGE.WA"]),
    "PKO": ("PKO BP", ["PKO.WA"]),
    "PZU": ("PZU", ["PZU.WA"]),
    "TPE": ("Tauron", ["TPE.WA"]),
}

HISTORIA = 250        # ile ostatnich sesji pokazuje strona
KROK = 21             # co ile sesji test wsteczny uczy model od nowa
MIN_SPOLEK = 15       # mniej pobranych spółek = błąd, nic nie zapisujemy
ALFA = 1e-4           # siła ściągania Elastic Net do zera, dobrana na danych uczących
HAR = ["lv1", "lv5", "lv21", "neg", "abs1", "mlv1", "mlv5", "mlv21"]
VIX = ["vix", "dvix", "dvix5"]
ZWROT = ["r1", "r5", "r21", "r63", "mom", "hi", "vol", "clv", "beta", "lv21",
         "mr1", "mr5", "mr21", "mlv21"]
KOL = ["ticker", "info_date", "target_date", "created_utc", "kind", "close",
       "ret", "vol", "vol_ewma", "k80", "actual_date", "actual_close",
       "actual_ret", "actual_vol"]


# ---------- kalendarz GPW ----------
def wielkanoc(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    n = h + l - 7 * m + 114
    return date(y, n // 31, n % 31 + 1)


def bez_sesji(d):
    w = wielkanoc(d.year)
    stale = {(1, 1), (1, 6), (5, 1), (5, 3), (8, 15), (11, 1), (11, 11),
             (12, 24), (12, 25), (12, 26), (12, 31)}
    ruchome = {w - timedelta(2), w + timedelta(1), w + timedelta(60)}
    return d.weekday() > 4 or (d.month, d.day) in stale or d in ruchome


def nastepna_sesja(d):
    d += timedelta(1)
    while bez_sesji(d):
        d += timedelta(1)
    return d


# ---------- dane ----------
def yahoo(symbol, okres="10y"):
    import yfinance as yf
    for proba in range(3):
        try:
            h = yf.Ticker(symbol).history(period=okres, auto_adjust=False, actions=False)
            if len(h):
                h.index = pd.DatetimeIndex([pd.Timestamp(x.date()) for x in h.index])
                return h[~h.index.duplicated(keep="last")]
        except Exception as e:
            print(f"  {symbol}: {e}", file=sys.stderr)
        time.sleep(3 * (proba + 1))
    return None


def pobierz_kursy(teraz):
    out = {}
    for t, (_, symbole) in SPOLKI.items():
        czesci = [h for h in (yahoo(s) for s in symbole) if h is not None]
        if not czesci:
            print(f"BRAK DANYCH: {t}", file=sys.stderr)
            continue
        h = czesci[0]
        for starszy in czesci[1:]:          # historia sprzed zmiany symbolu
            h = pd.concat([starszy[starszy.index < h.index[0]], h])
        f = h["Adj Close"] / h["Close"]     # korekta o dywidendy
        d = pd.DataFrame({"O": h.Open * f, "H": h.High * f, "L": h.Low * f,
                          "C": h["Adj Close"], "V": h.Volume, "kurs": h.Close})
        out[t] = czysc(d, teraz)
    return out


def czysc(d, teraz):
    d = d.sort_index().dropna(subset=["O", "H", "L", "C"])
    d = d[(d[["O", "H", "L", "C"]] > 0).all(axis=1)]
    pusty = (d.V.fillna(0) == 0) & (d.H == d.L)     # sztuczne wiersze ze świąt
    d = d[~pusty].copy()
    d["H"], d["L"] = d[["O", "H", "C"]].max(axis=1), d[["O", "L", "C"]].min(axis=1)
    lok = teraz.astimezone(WAW)                     # tylko zakończone sesje
    ost = lok.date() if lok.time() >= clock(17, 30) else lok.date() - timedelta(1)
    return d[d.index <= pd.Timestamp(ost)]


def pobierz_vix(teraz):
    h = yahoo("^VIX")
    s = h.Close.dropna() if h is not None else pd.Series(dtype=float)
    try:                                            # oficjalna historia z Cboe
        url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        c = pd.read_csv(io.BytesIO(urllib.request.urlopen(req, timeout=30).read()))
        c = pd.Series(c.CLOSE.values, index=pd.to_datetime(c.DATE, format="%m/%d/%Y"))
        s = c.combine_first(s)
    except Exception as e:
        print(f"  Cboe: {e}", file=sys.stderr)
    if s.empty:
        sys.exit("Nie udało się pobrać VIX.")
    lok = teraz.astimezone(NY)
    ost = lok.date() if lok.time() >= clock(16, 16) else lok.date() - timedelta(1)
    return s[s.index <= pd.Timestamp(ost)].sort_index()


# ---------- cechy ----------
def wariancja(g):
    """Dzienna wariancja: luka na otwarciu + estymator Garmana-Klassa."""
    o, hl, co = np.log(g.O / g.C.shift()), np.log(g.H / g.L), np.log(g.C / g.O)
    return (o**2 + 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2).where(o.notna()).clip(lower=1e-6)


def panel(kursy, vix):
    r = pd.DataFrame({t: np.log(g.C / g.C.shift()) for t, g in kursy.items()}).sort_index()
    q = pd.DataFrame({t: wariancja(g) for t, g in kursy.items()}).reindex(r.index)
    m = pd.DataFrame(index=r.index)
    mr, mq = r.mean(axis=1), q.mean(axis=1)
    m["mr1"], m["mr5"], m["mr21"] = mr, mr.rolling(5).sum(), mr.rolling(21).sum()
    for k in (1, 5, 21):
        m[f"mlv{k}"] = np.log(mq.rolling(k).mean())
    v = np.log(vix.reindex(vix.index.union(r.index)).ffill().reindex(r.index))
    m["vix"], m["dvix"], m["dvix5"] = v, v.diff(), v.diff(5)
    czesci = []
    for t, g in kursy.items():
        x, w = np.log(g.C / g.C.shift()), wariancja(g)
        f = pd.DataFrame({"t": t, "kurs": g.kurs}, index=g.index)
        for k in (1, 5, 21):
            f[f"lv{k}"] = np.log(w.rolling(k).mean())
        s = np.sqrt(w.rolling(21).mean())
        f["neg"], f["abs1"] = np.minimum(x, 0) / s, x.abs() / s
        f["r1"] = x
        for k in (5, 21, 63):
            f[f"r{k}"] = x.rolling(k).sum()
        f["mom"] = x.rolling(252).sum() - f.r21
        f["hi"] = np.log(g.C / g.C.rolling(252).max())
        f["vol"] = np.log(g.V.where(g.V > 0) / g.V.rolling(21).mean()).fillna(0)
        f["clv"] = ((g.C - g.L) / (g.H - g.L)).replace([np.inf, -np.inf], np.nan).fillna(0.5)
        b = mr.reindex(g.index)
        f["beta"] = x.rolling(252).cov(b) / b.rolling(252).var()
        f["ewma"] = (x**2).ewm(alpha=0.06).mean()
        f["ty"], f["tq"] = x.shift(-1), w.shift(-1)
        f["nast"] = pd.Series(g.index, g.index).shift(-1)
        czesci.append(f.join(m))
    p = pd.concat(czesci).rename_axis("d").reset_index()
    return p.dropna(subset=sorted(set(HAR + VIX + ZWROT))).reset_index(drop=True)


# ---------- modele ----------
class Modele:
    """HAR (zmienność) i Elastic Net (zwrot), uczone na wszystkich spółkach razem."""

    def __init__(self, u):
        ch, cz = HAR + VIX, ZWROT + VIX
        self.har = LinearRegression().fit(u[ch], np.log(u.tq))
        self.skala = (u.tq / np.exp(self.har.predict(u[ch]))).mean()
        self.sr, self.od = u[cz].mean(), u[cz].std()
        self.en = ElasticNet(alpha=ALFA, l1_ratio=0.5).fit(self._z(u), u.ty.clip(-0.1, 0.1))
        self.se = u.tq.mean() / u.ewma.mean()
        z = (u.ty - self.en.predict(self._z(u))).abs() / self._vol(u)
        self.k80 = float(z.quantile(0.8))

    def _z(self, x):
        return ((x[ZWROT + VIX] - self.sr) / self.od).clip(-5, 5)

    def _vol(self, x):
        return np.sqrt(np.exp(self.har.predict(x[HAR + VIX])) * self.skala)

    def licz(self, x):
        return pd.DataFrame({"ret": self.en.predict(self._z(x)), "vol": self._vol(x),
                             "vol_ewma": np.sqrt(x.ewma * self.se), "k80": self.k80}, index=x.index)


def znane(p, d):
    """Obserwacje, których wynik był już znany na koniec dnia d."""
    return p[p.ty.notna() & (p.nast <= d)]


# ---------- dziennik prognoz ----------
def wczytaj(sciezka):
    if not sciezka.exists():
        return pd.DataFrame(columns=KOL)
    return pd.read_csv(sciezka, dtype={"ticker": str, "kind": str, "info_date": str,
                                       "target_date": str, "created_utc": str, "actual_date": str})


def rozlicz(dz, kursy):
    dz = dz.astype({"actual_date": object, "actual_close": float,
                    "actual_ret": float, "actual_vol": float})
    for i in dz.index[dz.actual_ret.isna()]:
        g = kursy.get(dz.at[i, "ticker"])
        if g is None:
            continue
        d0 = pd.Timestamp(dz.at[i, "info_date"])
        po = g.index[g.index > d0]
        if d0 not in g.index or not len(po):
            continue
        d1 = po[0]
        dz.at[i, "actual_date"] = str(d1.date())
        dz.at[i, "actual_close"] = float(g.kurs[d1])
        dz.at[i, "actual_ret"] = float(np.log(g.C[d1] / g.C[d0]))
        dz.at[i, "actual_vol"] = float(np.sqrt(wariancja(g)[d1]))
    return dz


def nowe_prognozy(dz, p, teraz, vix, ostateczny):
    dni = np.sort(p.d.unique())
    ostatni = pd.Timestamp(dni[-1])
    cel = nastepna_sesja(ostatni.date())
    otwarcie = datetime.combine(cel, clock(9, 0), WAW)
    przed = teraz < otwarcie
    jest_vix = vix.index[-1] >= ostatni
    okno = dni[-HISTORIA:]
    if przed and not jest_vix and not ostateczny:
        print("Brak jeszcze VIX z tego wieczoru - prognozę zapisze następne uruchomienie.")
        okno = okno[:-1]
    mam = set(zip(dz.ticker, dz.info_date))
    wiersze, model = [], None
    for n, d in enumerate(okno):
        d = pd.Timestamp(d)
        x = p[p.d == d]
        x = x[[(t, str(d.date())) not in mam for t in x.t]]
        if x.empty:
            continue
        na_zywo = d == ostatni and przed
        if model is None or na_zywo or d == ostatni or n - ucz_n >= KROK:
            model, ucz_n = Modele(znane(p, d)), n
        w = model.licz(x)
        w["ticker"], w["close"] = x.t, x.kurs
        w["info_date"] = str(d.date())
        w["target_date"] = str(cel if d == ostatni else
                               pd.Timestamp(dni[np.searchsorted(dni, d.to_datetime64()) + 1]).date())
        w["created_utc"] = teraz.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
        w["kind"] = "live" if na_zywo else "test"
        wiersze.append(w)
    if wiersze:
        nowe = pd.concat(wiersze).reindex(columns=KOL)
        dz = nowe if dz.empty else pd.concat([dz, nowe], ignore_index=True)
    return dz.sort_values(["ticker", "info_date"]).reset_index(drop=True)


# ---------- pliki strony ----------
def zapisz_strone(dz, kursy, teraz, katalog, demo=False):
    katalog.mkdir(parents=True, exist_ok=True)
    lista = []
    for t, (nazwa, _) in SPOLKI.items():
        w = dz[dz.ticker == t].tail(HISTORIA)
        if w.empty:
            continue
        lista.append({"t": t, "n": nazwa})
        f = lambda v, k=5: None if pd.isna(v) else round(float(v), k)
        rek = [{"i": r.info_date, "d": r.actual_date if isinstance(r.actual_date, str) else r.target_date,
                "l": int(r.kind == "live"), "c": f(r.close, 4), "r": f(r.ret), "v": f(r.vol),
                "e": f(r.vol_ewma), "k": f(r.k80, 3), "ac": f(r.actual_close, 4),
                "ar": f(r.actual_ret), "av": f(r.actual_vol)} for r in w.itertuples()]
        (katalog / f"{t}.json").write_text(
            "[\n" + ",\n".join(json.dumps(x, separators=(",", ":")) for x in rek) + "\n]")
    meta = {"updated": teraz.astimezone(WAW).strftime("%Y-%m-%d %H:%M"), "demo": demo, "companies": lista}
    (katalog / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def utnij_niepelny_dzien(kursy):
    """Pomija ostatni dzień, jeśli ma go dopiero mniejszość spółek."""
    ost = max(g.index[-1] for g in kursy.values())
    if sum(g.index[-1] == ost for g in kursy.values()) < 0.6 * len(kursy):
        print(f"Niepełne dane z {ost.date()} - pomijam ten dzień.")
        return {t: g[g.index < ost] for t, g in kursy.items()}
    return kursy


def uruchom(kursy, vix, teraz, dziennik, katalog, ostateczny=False, demo=False):
    kursy = utnij_niepelny_dzien(kursy)
    p = panel(kursy, vix)
    dz = rozlicz(wczytaj(dziennik), kursy)
    dz = rozlicz(nowe_prognozy(dz, p, teraz, vix, ostateczny), kursy)
    dziennik.parent.mkdir(parents=True, exist_ok=True)
    dz.to_csv(dziennik, index=False, float_format="%.6g")
    zapisz_strone(dz, kursy, teraz, katalog, demo)
    print(f"Sesja: {p.d.max().date()}, VIX: {vix.index[-1].date()}, "
          f"prognoz: {len(dz)}, na żywo: {(dz.kind == 'live').sum()}")
    return dz


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--ostateczny", action="store_true",
                   help="zapisz prognozę nawet bez najnowszego VIX (poranne uruchomienie)")
    a = a.parse_args()
    teraz = datetime.now(tz=WAW)
    kursy = pobierz_kursy(teraz)
    if len(kursy) < MIN_SPOLEK:
        sys.exit(f"Pobrano tylko {len(kursy)} spółek - przerywam, nic nie zapisano.")
    uruchom(kursy, pobierz_vix(teraz), teraz, ROOT / "data" / "ledger.csv",
            ROOT / "docs" / "data", a.ostateczny)
