# Metastabilna stanja Markovljevih lanaca

Interaktivna aplikacija za pronalaženje metastabilnih skupova stanja Markovljevog lanca. Aplikacija učita matricu prijelaza, predloži podjelu stanja na blokove koje lanac rijetko napušta i omogući da se ta podjela pregleda i ručno doradi.

<p align="center"><img src="data/processed/gui_matrica.png" width="780"></p>

## Što aplikacija radi

- **Učitavanje matrice**: podržava `.mat`, `.csv` i `.npy` datoteke, primjere Ph300 i Ph500 te generator sintetičkih matrica. Aplikacija može i CSV podatke (listu bridova, niz stanja, vremenske nizove ili tablicu značajki) sama pretvoriti u matricu prijelaza.
- **Automatski prijedlog blokova**: koristi spektralno klasteriranje ili SVD bisekciju. Broj blokova bira se iz najvećeg razmaka u spektru.
- **Mjere kvalitete**: na vrhu stranice uvijek su prikazani broj blokova, najmanja vjerojatnost ostanka u bloku, zbroj ostajanja $\operatorname{tr}\hat P$ te podatak je li lanac gotovo raspregnut.
- **Matrica**: prikazuje izvornu matricu i matricu preslaganu po blokovima, jednu uz drugu.
- **Ručno uređivanje**: blokovi se mogu premještati, spajati i dijeliti, a pojedina stanja premještati iz bloka u blok. Prije svake izmjene prikazuje se pregled njezina učinka, a svaka se izmjena može poništiti.
- **Spektar**: svojstvene vrijednosti matrice prijelaza.
- **Agregirani lanac**: matrica prijelaza između blokova i njezin prikaz kao graf.
- **Vjerojatnosti**: gdje se lanac nalazi nakon $t$ koraka, očekivano vrijeme boravka u bloku, očekivano vrijeme do dolaska u blok i vjerojatnost da lanac prvo dođe u jedan blok, a ne u drugi.
- **Stanje**: analiza pojedinog stanja, uz popis rubnih stanja koja su kandidati za premještanje.
- **Izvoz i sesija**: preuzimanje oznaka, agregirane matrice, preslagane matrice i slika (PNG/PDF), te spremanje sesije za kasniji nastavak.

## Pokretanje

```bash
pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Za primjere Ph300 i Ph500 stavi `Ph300.mat` i `Ph500.mat` u mapu `data/raw/`. Na Windowsima, ako `python` nije u PATH-u, umjesto njega koristi `py -m`.
