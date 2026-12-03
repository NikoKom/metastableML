# Metastabilna stanja Markovljevih lanaca

Pronalaženje skrivenih "gotovo zatvorenih" skupina stanja Markovljevog lanca: usporedba **SVD bisekcije** (Fritzsche i sur., 2008) i **spektralnog klasteriranja preko normaliziranog reza**, s primjenom na molekularnu dinamiku molekule **n-pentana** pri 300 K i 500 K.

---

## Rezultati

| Test | SVD bisekcija | Spektralno klasteriranje |
|------|---------------|--------------------------|
| Sintetički lanci, šum 0.05 (prosječni ARI, 20 matrica) | 0.25 | **1.00** |
| Sintetički lanci, šum 0.20 (prosječni ARI, 20 matrica) | 0.10 | **0.99** |
| n-pentan 300 K: pronađeno metastabilnih skupova | 7 (reproducira rad) | **7** |
| n-pentan 500 K: pronađeno metastabilnih skupova | 5 (stane prerano) | **7** |

> Glavni nalaz: za reverzibilne lance spektralna metoda nije heuristika nego egzaktna relaksacija problema normaliziranog reza i bila je bolja od SVD bisekcije na svakom testu. Agregacija lanca pentana s 255 stanja na njegovih 7 metastabilnih skupova daje čitljiv model (jedna središnja konformacija, četiri međustanja, dva rijetka stanja), a porast temperature s 300 K na 500 K skraćuje vrijeme boravka u središnjem stanju otprilike **7 puta** i utrostručuje naseljenost rijetkih konformacija.

<p align="center"><img src="data/processed/slika5_agregirani_lanci.png" width="780"></p>

---

## Struktura projekta

```
metastable-markov-chains/
│
├── data/
│   ├── raw/                  # Ph300.mat, Ph500.mat (podaci s kolegija, ne stavljaju se na GitHub)
│   └── processed/            # slike i agregirane matrice 7x7 koje stvara notebook
│
├── notebooks/
│   └── metastabilna_stanja.ipynb   # Rad: teorija, eksperimenti, rezultati (ČITATI PRVO)
│
├── src/
│   ├── svd_bisection.py      # Algoritam 1 iz rada Fritzschea i sur. + matrica sprezanja
│   ├── spectral.py           # spektralno klasteriranje normaliziranim rezom (k-sredine / QR / ALS)
│   ├── lumping.py            # agregirani lanac, vremena boravka, implicirane vremenske skale
│   ├── editing.py            # ručno uređivanje particije (pomak, spajanje, dijeljenje blokova)
│   ├── generators.py         # sintetički gotovo raspregnuti lanci
│   ├── data_io.py            # učitavanje .mat matrica
│   └── transform.py          # pretvorba CSV podataka (bridovi, nizovi, cijene, značajke) u matricu prijelaza
│
├── app/
│   └── streamlit_app.py      # GUI: pronalaženje i ručno uređivanje blokova
│
└── requirements.txt
```

---

## GUI

Interaktivna aplikacija (Streamlit) za znanstvenike koji žele primijeniti metodu na svoju matricu prijelaza:

- **učitavanje** `.mat`, `.csv` ili `.npy` matrice, primjeri Ph300/Ph500 ili generator sintetike
- **CSV podaci (pretvorba)**: aplikacija sama prepozna oblik CSV-a i pretvori ga u matricu prijelaza $P=D^{-1}W$: kvadratna matrica, lista bridova, niz stanja u vremenu, vremenski nizovi (npr. cijene dionica → korelacije prinosa) ili tablica značajki; uz neobaveznu tablicu pravih oznaka (npr. dionica → sektor) prikazuje ARI i sastav blokova.
- **automatski prijedlog** blokova (spektralna metoda ili SVD bisekcija), $k$ iz razmaka u spektru
- **ručno uređivanje**: pomicanje blokova gore/dolje, spajanje, dijeljenje (korak SVD bisekcije), premještanje pojedinog stanja, poništavanje; $W_{II}$ se osvježava uživo
- **pregled uživo** prije svake izmjene: kako bi se promijenile vjerojatnosti ostanka u blokovima i koji je blok najbolji za odabrano stanje
- **spektar** i implicirane vremenske skale, **agregirani lanac** $\hat P$ s grafom, **analiza stanja** s popisom najrubnijih stanja
- **vjerojatnosti**: gdje je lanac nakon $t$ koraka, očekivano vrijeme do dolaska u blok i vjerojatnost da prvo dođe u jedan blok, a ne u drugi (committor)
- **izvoz** oznaka, $\hat P$, preslagane matrice i slike (PNG/PDF) te spremanje i nastavak sesije

<p align="center"><img src="data/processed/gui_matrica.png" width="780"></p>

---

## Metodologija

### Podaci
- **Sintetički**: blok dijagonalne stohastičke matrice (blokovi 20, 10, 20, 10, 11, 30) s uniformnim šumom, normiranim retcima i nasumično permutiranim stanjima.
- **n-pentan** (`Ph300`, `Ph500`): matrice prijelaza između diskretiziranih kutija torzijskih kutova n-pentana iz molekularne dinamike pri 300 K (255 stanja) i 500 K (307 stanja), testne matrice iz rada Fritzschea i sur. Obje su reverzibilne do na strojnu preciznost.

### Metode

| Metoda | Ideja |
|---|---|
| SVD bisekcija | Podjela stanja po predznaku 2. lijevog singularnog vektora, rekurzija dok obje polovice imaju prosječnu sumu retka > 1/2 |
| Spektralno klasteriranje | Graf tokova W = ΠP, k vodećih svojstvenih vektora od D^(-1/2) W D^(-1/2), normiranje redaka, zatim k-sredine, QR s pivotiranjem ili ALS |
| Izbor k | Najveći razmak među vodećim svojstvenim vrijednostima (Perronov klaster) |
| Agregirani lanac | π-težinska matrica prijelaza 7x7 između metastabilnih skupova → vremena boravka, implicirane vremenske skale |

### Evaluacija
- **Sintetika**: prilagođeni Randov indeks (ARI) u odnosu na pravu particiju, 20 matrica po razini šuma.
- **n-pentan**: dijagonala matrice sprezanja (1-norma i π-norma), broj skupova, slaganje s radom, Tifenbachovi uvjeti na svakom bloku.

## Pokretanje

```bash
# 1. Instaliraj pakete
pip install -r requirements.txt

# 2. Stavi Ph300.mat i Ph500.mat u data/raw/

# 3. Pokreni rad
jupyter notebook notebooks/metastabilna_stanja.ipynb

# 4. Pokreni GUI
python -m streamlit run app/streamlit_app.py
```

Na Windowsima koristi `py -m pip ...`, i `py -m jupyter ...` ako `python` nije u PATH-u.

---

## Izazovi i odluke

- **Koji graf rezati**: matrica prijelaza nije simetrična, pa spektralna teorija grafova ne vrijedi izravno. Matrica tokova vjerojatnosti ΠP je simetrična, a njena slučajna šetnja je upravo izvorni lanac kad je lanac reverzibilan.
- **Automatski izbor k**: razmak nakon λ₁ = 1 je uvijek najveći, pa traženje razmaka mora početi od λ₂.
- **Prvo reproducirati rad**: SVD bisekcija je provjerena tako da daje točno veličine blokova iz rada za Ph300 (47, 46, 42, 40, 36, 24, 20), prije bilo kakve usporedbe.
- **Zašto bisekcija ne uspijeva pri 500 K**: praćenje rekurzije pokazalo je jednu diobu koja promaši prag 1/2 za 0.01 i drugu u kojoj predznak od u₂ više ne prati blokove; pohlepni binarni test s fiksnim pragom je krhak čim sprezanje poraste.
- **Interpretacija skupova**: matrice ne sadrže torzijske kutove, pa je čitanje sedam skupova kao trans/gauche konformacija izvedeno iz njihovih veličina i povezanosti i navedeno je kao interpretacija.

---

## Što sam naučio

- Pronalaženje metastabilnih stanja je problem klasteriranja grafa: skupovi koje lanac rijetko napušta su klasteri s najmanjim normaliziranim rezom.
- Čista izvedba (normalizirani rez → Ky Fan → svojstveni vektori) vrijedi više od pametne heuristike: metoda s boljom teorijom pobijedila je u svakom eksperimentu.
- Particija je samo pola odgovora; tek agregacija lanca na nju čini rezultat razumljivim.
- Težine po stacionarnoj distribuciji (π-norma) su bitne: jednaka 1-norma je pod utjecajem rijetko posjećenih rubnih stanja.

---

## Moguća poboljšanja

- PCCA+ za neizrazitu pripadnost stanja na granici dvaju skupova
- Algoritam 2 iz rada Fritzschea i sur. za ciklične (periodične) lance
- Rijetki Krylovljevi rješavači (Lanczos) za lance s 10⁵+ stanja
- Procjena matrice prijelaza iz sirove trajektorije (npr. alanin dipeptid) umjesto zadane matrice
- Provjera interpretacije konformacija na podacima o torzijskim kutovima

---

## Literatura

Fritzsche, Mehrmann, Szyld, Virnik, *An SVD approach to identifying metastable states of Markov chains*, ETNA 29 (2008) · Tifenbach, *On an SVD-based algorithm for identifying meta-stable states of Markov chains*, ETNA 38 (2011) · Deuflhard, Huisinga, Fischer, Schütte, LAA 315 (2000) · Shi i Malik, *Normalized cuts and image segmentation* (2000) · Z. Drmač, *Matrične i tenzorske metode u analizi podataka*, predavanja, Sveučilište u Zagrebu (2026). Potpun popis je u notebooku.

---

## Autori

Niko Komljenović — [LinkedIn](https://www.linkedin.com/in/niko-komljenovi%C4%87-b5bbba2a9/) · [GitHub](https://github.com/nOObY098)
[koautor]

Projekt iz kolegija *Matrične i tenzorske metode u analizi podataka*, Matematički odsjek, PMF, Sveučilište u Zagrebu, 2026.
