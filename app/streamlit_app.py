"""GUI za pronalaženje i ručno uređivanje metastabilnih stanja Markovljevog lanca.

Pokretanje (iz korijena repozitorija):
    python -m streamlit run app/streamlit_app.py
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_io import load_mat_matrix
from editing import (blocks_from_labels, labels_from_blocks, merge_blocks, move_block, move_state,
                     permutation, sort_blocks, split_block)
from generators import nearly_uncoupled
from lumping import (evolve_blocks, hitting_probabilities, lumped_matrix, mean_hitting_times,
                     residence_times)
from spectral import spectral_clustering, stationary_distribution
from svd_bisection import coupling_matrix, svd_bisection
import transform as tr

st.set_page_config(page_title="Metastabilna stanja", page_icon="🧩", layout="wide")
RAW = ROOT / "data" / "raw"


# ---------------------------------------------------------------- podaci i izračuni
@st.cache_data(show_spinner=False)
def load_file(name, data):
    """Učitaj .mat, .csv ili .npy iz bajtova i normiraj retke."""
    suffix = Path(name).suffix.lower()
    if suffix == ".mat":
        tmp = io.BytesIO(data)
        import scipy.io as sio
        import scipy.sparse as sp
        d = sio.loadmat(tmp)
        A = d[next(k for k in d if not k.startswith("__"))]
        A = A.toarray() if sp.issparse(A) else np.asarray(A, dtype=float)
    elif suffix == ".npy":
        A = np.load(io.BytesIO(data))
    else:
        A = np.loadtxt(io.StringIO(data.decode()), delimiter="," if b"," in data[:2000] else None)
    return np.asarray(A, dtype=float)


@st.cache_data(show_spinner=False)
def read_csv(file_id, _data):
    """CSV -> DataFrame; kešira se po identitetu učitane datoteke (velike datoteke se ne hashiraju)."""
    return tr.read_table(_data)


@st.cache_data(show_spinner="Pretvaram podatke u matricu prijelaza...")
def convert(file_id, _df, kind, params):
    """Tablica -> (P, nazivi stanja, info). `params` je tuple parova (ključ, vrijednost)."""
    o = dict(params)
    if kind == "matrica":
        W, names = tr.from_matrix(_df)
    elif kind == "bridovi":
        W, names = tr.from_edges(_df, o["src"], o["dst"], o["weight"], o["undirected"])
    elif kind == "niz":
        W, names = tr.from_sequence(_df[o["col"]], o["lag"])
    elif kind == "znacajke":
        W, names = tr.from_features(_df, o["name_col"], o["knn"])
    else:
        wide = tr.pivot_long(_df, o["time"], o["key"], o["value"]) if kind == "dugi" else \
            (_df.set_index(o["time"]) if o["time"] else _df)
        W, names = tr.from_series(wide, o["change"], o["coverage"], o["common"], o["similarity"], o["knn"])
    return tr.to_transition(W, names, o["loops"])


def csv_source():
    """Bočna traka za CSV: učitavanje, izbor oblika i postavke pretvorbe. Vraća (P, ime, nazivi, oznake)."""
    sb = st.sidebar
    up = sb.file_uploader("CSV datoteka", type=["csv", "txt", "tsv"], key="csv_up")
    if up is None:
        sb.caption("Podržano: matrica, lista bridova, niz stanja, vremenski nizovi (npr. cijene dionica) "
                   "i tablica značajki.")
        return None, None, None, None
    df = read_csv(up.file_id, up.getvalue())
    cols, num = list(df.columns), tr.numeric_columns(df)
    other = [c for c in cols if c not in num]
    kinds = list(tr.KINDS)
    kind = sb.selectbox("Oblik podataka", kinds, index=kinds.index(tr.guess_kind(df)), format_func=tr.KINDS.get,
                        help="Oblik je pogođen iz datoteke; promijeni ga ako nije točan.")
    o = {}
    with sb.expander("Postavke pretvorbe", expanded=True):
        st.caption(f"{len(df):,} redaka × {len(cols)} stupaca".replace(",", " "))
        if kind == "bridovi":
            o["src"] = st.selectbox("Izvor", cols, 0)
            o["dst"] = st.selectbox("Cilj", cols, min(1, len(cols) - 1))
            w = st.selectbox("Težina", ["(svaki brid = 1)"] + [c for c in num if c not in (o["src"], o["dst"])])
            o["weight"] = None if w.startswith("(") else w
            o["undirected"] = st.checkbox("Neusmjeren graf (dodaj i obrnuti brid)", True)
        elif kind == "niz":
            o["col"] = st.selectbox("Stupac sa stanjima", cols, len(cols) - 1)
            o["lag"] = int(st.number_input("Pomak (broj koraka između i → j)", 1, 1000, 1))
        elif kind == "znacajke":
            nc = st.selectbox("Stupac s nazivima objekata", ["(nema)"] + other)
            o["name_col"] = None if nc.startswith("(") else nc
            o["knn"] = st.slider("Broj najbližih susjeda", 3, 50, 10)
        elif kind in ("dugi", "siroki"):
            if kind == "dugi":
                o["time"] = st.selectbox("Vrijeme", cols, 0)
                o["key"] = st.selectbox("Objekt (npr. oznaka dionice)", cols,
                                        cols.index(other[1]) if len(other) > 1 else min(1, len(cols) - 1))
                pref = [c for c in ["Adj Close", "Close", "close", "adj_close"] if c in num] + num
                o["value"] = st.selectbox("Vrijednost", num, num.index(pref[0]) if pref else 0)
            else:
                t = st.selectbox("Stupac s vremenom", ["(nema, retci su već poredani)"] + other,
                                 1 if other else 0)
                o["time"] = None if t.startswith("(") else t
            ch = st.selectbox("Što se uspoređuje", ["log-prinosi (cijene)", "razlike", "same vrijednosti"])
            o["change"] = {"log-prinosi (cijene)": "log", "razlike": "razlika", "same vrijednosti": "nista"}[ch]
            o["coverage"] = st.slider("Najmanja pokrivenost podacima", 0.5, 1.0, 0.95, 0.01,
                                      help="Objekti s više praznih vrijednosti se izbacuju.")
            o["common"] = st.checkbox("Ukloni zajednički faktor", True,
                                      help="Oduzima prosjek svih objekata u svakom trenutku. Kod dionica je to "
                                           "tržište; bez toga su sve korelacije slične i klasteri se ne vide.")
            sm = st.selectbox("Težina veze", ["pozitivna korelacija", "apsolutna korelacija"])
            o["similarity"] = sm.split()[0]
            o["knn"] = st.slider("Zadrži k najjačih veza po objektu (0 = sve)", 0, 50, 10)
        o["loops"] = st.slider("Vjerojatnost ostanka na mjestu (lijeni lanac)", 0.0, 0.9, 0.0, 0.05,
                               help="P' = (1−a)P + aI. Ne mijenja klastere, samo usporava lanac.")
    try:
        P, names, info = convert(up.file_id, df, kind, tuple(sorted(o.items(), key=lambda kv: kv[0])))
    except Exception as e:  # poruka korisniku umjesto ispisa greške
        sb.error(f"Pretvorba nije uspjela: {e}")
        return None, None, None, None
    msg = f"Dobiveno {info['zadrzano']} stanja"
    if info["izbaceno"]:
        msg += f" ({info['izbaceno']} izvan najveće povezane komponente je izbačeno)"
    sb.caption(msg + (". Graf je simetričan, pa je lanac reverzibilan." if info["simetricna"] else "."))

    labels = None
    lab_up = sb.file_uploader("Prave oznake (neobavezno)", type=["csv", "txt", "tsv"], key="csv_lab",
                              help="Tablica koja stanjima pridružuje poznatu grupu, npr. dionica → sektor. "
                                   "Služi samo za usporedbu (ARI), ne utječe na klasteriranje.")
    if lab_up is not None:
        lt = read_csv(lab_up.file_id, lab_up.getvalue())
        lc = list(lt.columns)
        hits = [lt[c].astype(str).isin(names).mean() for c in lc]
        kcol = sb.selectbox("Stupac s nazivom stanja", lc, int(np.argmax(hits)))
        cand = [c for c in lc if c != kcol]
        guess = next((c for c in cand if c.lower() in ("sector", "sektor", "label", "oznaka", "grupa", "klasa")),
                     cand[0] if cand else kcol)
        vcol = sb.selectbox("Stupac s oznakom", cand or lc, (cand or lc).index(guess))
        labels = tr.match_labels(names, lt, kcol, vcol)
        found = sum(x is not None for x in labels)
        sb.caption(f"Oznaka pronađena za {found} od {len(names)} stanja.")
        if not found:
            labels = None
    return P, Path(up.name).stem, names, labels


@st.cache_data(show_spinner=False)
def analyse(A):
    pi = stationary_distribution(A)
    W = pi[:, None] * A
    W = (W + W.T) / 2
    s = 1 / np.sqrt(W.sum(1))
    lam = np.linalg.eigvalsh(s[:, None] * W * s[None, :])[::-1]
    return pi, lam


def check_matrix(A):
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        return "Matrica mora biti kvadratna."
    if (A < 0).any():
        return "Matrica ima negativne elemente."
    return None


def find_blocks(A, method, k, delta, seed):
    if method == "SVD bisekcija":
        return [list(map(int, b)) for b in svd_bisection(A, delta=delta)]
    m = {"spektralna + k-sredine": "kmeans", "spektralna + QR": "qr", "spektralna + ALS": "als"}[method]
    lab = spectral_clustering(A, k=k, method=m, seed=seed)
    return blocks_from_labels(lab)


def summary(A, blocks, pi):
    """Dijagonala P̂ (π-norma) i tr P̂ za danu particiju."""
    Ph, _ = lumped_matrix(A, [np.asarray(b) for b in blocks], pi)
    return np.diag(Ph), np.trace(Ph)


def preview(A, old, new, pi, label):
    """Prikaži kako bi se promijenile vjerojatnosti ostanka da se izmjena primijeni."""
    d0, t0 = summary(A, old, pi)
    d1, t1 = summary(A, new, pi)
    if len(new) != len(old):
        # broj blokova se mijenja, pa tr P̂ nije usporediv; gledamo najslabiji blok
        delta = d1.min() - d0.min()
        icon = "🟢" if delta > 1e-4 else ("🔴" if delta < -1e-4 else "⚪")
        st.caption(f"{icon} {label}: min P̂_II {d0.min():.3f} → **{d1.min():.3f}**, "
                   f"blokova {len(old)} → {len(new)}")
        return
    delta = t1 - t0
    icon = "🟢" if delta > 1e-4 else ("🔴" if delta < -1e-4 else "⚪")
    st.caption(f"{icon} {label}: tr P̂ {t0:.3f} → **{t1:.3f}** ({delta:+.3f}), "
               f"min P̂_II {d0.min():.3f} → **{d1.min():.3f}**")


def set_blocks(new, note):
    st.session_state.history.append(st.session_state.blocks)
    st.session_state.blocks = new
    st.session_state.note = note
    st.session_state.version = st.session_state.get("version", 0) + 1


# ---------------------------------------------------------------- bočna traka: ulaz
st.sidebar.title("🧩 Metastabilna stanja")
st.sidebar.caption("Pronađi i uredi blokove gotovo raspregnutog Markovljevog lanca.")

source = st.sidebar.radio("Izvor matrice", ["Primjer (Ph300 / Ph500)", "Učitaj datoteku",
                                             "CSV podaci (pretvorba)", "Sintetička"])
A, name, state_names, truth = None, None, None, None
if source == "Primjer (Ph300 / Ph500)":
    files = sorted(RAW.glob("*.mat"))
    if files:
        f = st.sidebar.selectbox("Datoteka", files, format_func=lambda p: p.stem)
        A, name = load_file(f.name, f.read_bytes()), f.stem
    else:
        st.sidebar.warning("U `data/raw/` nema .mat datoteka. Učitaj datoteku ili koristi sintetiku.")
elif source == "Učitaj datoteku":
    up = st.sidebar.file_uploader("Matrica prijelaza (.mat, .csv, .npy)", type=["mat", "csv", "npy", "txt"])
    if up is not None:
        A, name = load_file(up.name, up.getvalue()), Path(up.name).stem
elif source == "CSV podaci (pretvorba)":
    A, name, state_names, truth = csv_source()
else:
    sizes = st.sidebar.text_input("Veličine blokova", "20, 10, 20, 10, 11, 30")
    noise = st.sidebar.slider("Šum ε", 0.0, 0.3, 0.05, 0.01)
    seed_syn = st.sidebar.number_input("Sjeme (seed)", 0, 10_000, 0)
    try:
        bs = [int(x) for x in sizes.replace(";", ",").split(",") if x.strip()]
        A, truth = nearly_uncoupled(bs, noise=noise, rng=int(seed_syn))
        name = f"sintetika_{len(bs)}blok_eps{noise:g}"
    except ValueError:
        st.sidebar.error("Veličine upiši kao brojeve odvojene zarezom.")

if A is None:
    st.info("Odaberi ili učitaj matricu prijelaza u bočnoj traci.")
    st.stop()
err = check_matrix(A)
if err:
    st.error(err)
    st.stop()
if not np.allclose(A.sum(1), 1):
    A = A / A.sum(1, keepdims=True)
    st.sidebar.caption("Retci su normirani na sumu 1.")

n = A.shape[0]
pi, lam = analyse(A)
if state_names is None:
    state_names = [str(i) for i in range(n)]
named = source == "CSV podaci (pretvorba)"

# nova matrica (ili nove postavke pretvorbe) -> resetiraj stanje
sig = (name, n, hashlib.md5(np.ascontiguousarray(A).tobytes()).hexdigest())
if st.session_state.get("sig") != sig:
    st.session_state.update(sig=sig, name=name, n=n, blocks=[list(range(n))], history=[],
                            note="Još nema blokova.", version=st.session_state.get("version", 0) + 1)

st.sidebar.divider()
st.sidebar.subheader("Automatski prijedlog")
method = st.sidebar.selectbox("Metoda", ["spektralna + k-sredine", "spektralna + QR", "spektralna + ALS",
                                         "SVD bisekcija"])
gaps = lam[1:min(20, n - 1)] - lam[2:min(21, n)]
k_auto = int(np.argmax(gaps)) + 2 if len(gaps) else 2
k, delta = None, 0.5
if method == "SVD bisekcija":
    delta = st.sidebar.slider("Prag δ (blok se prihvaća ako W_II > 1 − δ)", 0.05, 0.95, 0.5, 0.05)
else:
    auto = st.sidebar.checkbox(f"k iz razmaka u spektru (k = {k_auto})", True)
    k = None if auto else st.sidebar.number_input("k", 2, min(50, n), k_auto)
if st.sidebar.button("Pronađi blokove", type="primary", width="stretch"):
    with st.spinner("Računam..."):
        found = sort_blocks(find_blocks(A, method, k, delta, 0), pi)
    set_blocks(found, f"{method}: {len(found)} blokova.")

blocks = st.session_state.blocks
K = len(blocks)
order = permutation(blocks)
lab = labels_from_blocks(blocks, n)
W1 = coupling_matrix(A, [np.asarray(b) for b in blocks])
Ph, pih = lumped_matrix(A, [np.asarray(b) for b in blocks], pi)

# ---------------------------------------------------------------- zaglavlje i metrike
st.title(f"{name}  ·  {n} stanja")
st.caption(st.session_state.note)
c = st.columns(5)
c[0].metric("Blokova", K)
c[1].metric("min W_II (1-norma)", f"{np.diag(W1).min():.3f}")
c[2].metric("min W_II (π-norma)", f"{np.diag(Ph).min():.3f}")
c[3].metric("tr P̂ (zbroj ostajanja)", f"{np.trace(Ph):.3f}")
c[4].metric("Gotovo raspregnuto (W_II > 0.5)", "da" if np.diag(W1).min() > 0.5 else "ne")
if truth is not None:
    from sklearn.metrics import adjusted_rand_score
    known = [i for i in range(n) if truth[i] is not None]
    st.caption(f"ARI u odnosu na pravu particiju: **{adjusted_rand_score([truth[i] for i in known], lab[known]):.3f}**"
               + (f" (na {len(known)} stanja s poznatom oznakom)" if len(known) < n else ""))


def heatmap(M, bounds=None, title="", log=True, height=520):
    Z = np.log10(M + 1e-6) if log else M
    fig = go.Figure(go.Heatmap(z=Z, colorscale="Blues", showscale=False,
                               hovertemplate="iz %{y} u %{x}<br>vrijednost %{customdata:.4f}<extra></extra>",
                               customdata=M))
    for e in bounds or []:
        fig.add_shape(type="line", x0=e, x1=e, y0=-0.5, y1=len(M) - 0.5, line=dict(color="crimson", width=1))
        fig.add_shape(type="line", y0=e, y1=e, x0=-0.5, x1=len(M) - 0.5, line=dict(color="crimson", width=1))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", showticklabels=False)
    fig.update_xaxes(showticklabels=False)
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10))
    return fig


tab_m, tab_e, tab_s, tab_l, tab_p, tab_st, tab_x = st.tabs(
    ["Matrica", "Ručno uređivanje", "Spektar", "Agregirani lanac", "Vjerojatnosti", "Stanje", "Izvoz i sesija"])

# ---------------------------------------------------------------- 1. matrica
with tab_m:
    log = st.toggle("Logaritamska skala boja", True)
    bounds = list(np.cumsum([len(b) for b in blocks])[:-1] - 0.5)
    l, r = st.columns(2)
    l.plotly_chart(heatmap(A, title="Izvorni poredak", log=log), width="stretch")
    r.plotly_chart(heatmap(A[np.ix_(order, order)], bounds, title="Preslagano po blokovima", log=log),
                   width="stretch")

# ---------------------------------------------------------------- 2. ručno uređivanje
with tab_e:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Blokovi")
        df = pd.DataFrame({"blok": [f"B{i+1}" for i in range(K)], "veličina": [len(b) for b in blocks],
                           "π masa": pih, "W_II (1-norma)": np.diag(W1), "W_II (π-norma)": np.diag(Ph)})
        st.dataframe(df.style.format({"π masa": "{:.3f}", "W_II (1-norma)": "{:.3f}", "W_II (π-norma)": "{:.3f}"})
                     .background_gradient(cmap="RdYlGn", subset=["W_II (1-norma)"], vmin=0.3, vmax=1),
                     hide_index=True, width="stretch")
        st.caption("Zeleno = blok koji lanac rijetko napušta. Crveno = blok koji vjerojatno treba spojiti ili podijeliti.")
        if named or truth is not None:
            with st.expander("Sastav blokova", expanded=named):
                comp = pd.DataFrame({"blok": [f"B{i+1}" for i in range(K)],
                                     "članovi": [", ".join(state_names[s] for s in b[:40])
                                                 + (f" … (+{len(b) - 40})" if len(b) > 40 else "") for b in blocks]})
                if truth is not None:
                    tl = pd.Series([t if t is not None else "(nepoznato)" for t in truth])
                    top = [tl.iloc[b].value_counts() for b in blocks]
                    comp.insert(1, "najčešća oznaka", [t.index[0] for t in top])
                    comp.insert(2, "udio", [t.iloc[0] / t.sum() for t in top])
                    st.dataframe(comp.style.format({"udio": "{:.0%}"}), hide_index=True, width="stretch")
                    ct = pd.crosstab(tl, pd.Series([f"B{x+1}" for x in lab], name="blok"))
                    ct = ct[[f"B{i+1}" for i in range(K)]]
                    st.caption("Prave oznake (retci) po blokovima (stupci):")
                    st.dataframe(ct.style.background_gradient(cmap="Blues", axis=1), width="stretch")
                else:
                    st.dataframe(comp, hide_index=True, width="stretch")
    with right:
        st.subheader("Operacije")
        names = [f"B{i+1} ({len(b)})" for i, b in enumerate(blocks)]
        i = st.selectbox("Blok", range(K), format_func=lambda x: names[x], key=f"sel_block_{st.session_state.get('version', 0)}")
        b1, b2, b3 = st.columns(3)
        if b1.button("↑ gore", width="stretch", disabled=i == 0):
            set_blocks(move_block(blocks, i, -1), f"B{i+1} pomaknut gore."); st.rerun()
        if b2.button("↓ dolje", width="stretch", disabled=i == K - 1):
            set_blocks(move_block(blocks, i, +1), f"B{i+1} pomaknut dolje."); st.rerun()
        if b3.button("✂ podijeli", width="stretch", disabled=len(blocks[i]) < 2,
                     help="Jedan korak SVD bisekcije na ovom bloku (predznak od u₂)."):
            set_blocks(split_block(A, blocks, i), f"B{i+1} podijeljen po predznaku u₂."); st.rerun()

        j = st.selectbox("Spoji s blokom", [x for x in range(K) if x != i], format_func=lambda x: names[x],
                         disabled=K < 2, key=f"sel_merge_{st.session_state.get('version', 0)}")
        if K >= 2:
            preview(A, blocks, merge_blocks(blocks, i, j), pi, "Pregled spajanja")
        if st.button("⧉ spoji", disabled=K < 2):
            set_blocks(merge_blocks(blocks, i, j), f"B{i+1} i B{j+1} spojeni."); st.rerun()

        st.divider()
        s = st.number_input("Stanje (indeks u izvornoj matrici)", 0, n - 1, 0)
        t = st.selectbox("Premjesti u blok", range(K), format_func=lambda x: names[x], key=f"sel_target_{st.session_state.get('version', 0)}")
        into = np.array([A[s, b].sum() for b in blocks])
        st.caption(f"Stanje {s}{' (' + state_names[s] + ')' if named else ''} je sada u bloku B{lab[s]+1}. Iz njega u jednom koraku prelazi u: "
                   + ", ".join(f"B{x+1} {into[x]:.2f}" for x in np.argsort(-into)[:3] if into[x] > 0.005))
        if t != lab[s]:
            preview(A, blocks, move_state(blocks, int(s), t), pi, f"Pregled premještanja u B{t+1}")
        best = max(range(K), key=lambda x: summary(A, move_state(blocks, int(s), x), pi)[1] if x != lab[s]
                   else summary(A, blocks, pi)[1])
        if best != lab[s]:
            st.caption(f"💡 Za tr P̂ bi za ovo stanje najbolji bio blok **B{best+1}**.")
        if st.button("➜ premjesti stanje"):
            set_blocks(move_state(blocks, int(s), t), f"Stanje {s} premješteno u B{t+1}."); st.rerun()

        st.divider()
        u1, u2 = st.columns(2)
        if u1.button("↶ poništi", disabled=not st.session_state.history, width="stretch"):
            st.session_state.blocks = st.session_state.history.pop()
            st.session_state.version = st.session_state.get("version", 0) + 1
            st.session_state.note = "Zadnja izmjena poništena."; st.rerun()
        if u2.button("Poredaj po π", width="stretch"):
            set_blocks(sort_blocks(blocks, pi), "Blokovi poredani po stacionarnoj masi."); st.rerun()
    st.plotly_chart(heatmap(A[np.ix_(order, order)], list(np.cumsum([len(b) for b in blocks])[:-1] - 0.5),
                            title="Trenutna particija", height=600), width="stretch")

# ---------------------------------------------------------------- 3. spektar
with tab_s:
    m = min(25, n)
    fig = go.Figure(go.Scatter(x=list(range(1, m + 1)), y=lam[:m], mode="lines+markers"))
    fig.add_vline(x=k_auto + 0.5, line_dash="dot", annotation_text=f"najveći razmak: k = {k_auto}")
    fig.update_layout(xaxis_title="indeks i", yaxis_title="λᵢ(H)", height=420, margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    st.caption("Svojstvene vrijednosti od H = D^(-1/2) W D^(-1/2), jednake onima od P za reverzibilan lanac. "
               "Broj vrijednosti blizu 1 prije velikog razmaka je broj metastabilnih stanja (Perronov klaster).")
    ts = -1 / np.log(np.clip(np.abs(lam[1:m]), 1e-12, 1 - 1e-12))
    st.dataframe(pd.DataFrame({"i": range(2, m + 1), "λᵢ": lam[1:m], "implicirana skala tᵢ [koraka]": ts})
                 .style.format({"λᵢ": "{:.4f}", "implicirana skala tᵢ [koraka]": "{:.1f}"}),
                 hide_index=True, height=300)

# ---------------------------------------------------------------- 4. agregirani lanac
with tab_l:
    idx = [f"B{i+1}" for i in range(K)]
    l, r = st.columns([3, 2])
    with l:
        st.subheader("P̂ između blokova")
        tab = pd.DataFrame(Ph, index=idx, columns=idx)
        tab["π̂"] = pih
        tab["boravak [koraka]"] = residence_times(Ph)
        st.dataframe(tab.style.format("{:.3f}").format("{:.1f}", subset=["boravak [koraka]"])
                     .background_gradient(cmap="Blues", subset=idx, vmin=0, vmax=0.1), width="stretch")
        st.caption("P̂_IJ = vjerojatnost da lanac, krenuvši iz bloka I u ravnoteži, za jedan korak bude u J. "
                   "Boravak = 1 / (1 − P̂_II).")
    with r:
        st.subheader("Graf lanca")
        thr = st.slider("Prikaži prijelaze veće od", 0.0, 0.05, 0.002, 0.001, format="%.3f")
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(range(K))
        for a in range(K):
            for b in range(a + 1, K):
                f = pih[a] * Ph[a, b] + pih[b] * Ph[b, a]
                if max(Ph[a, b], Ph[b, a]) > thr:
                    G.add_edge(a, b, weight=f)
        wmax = max([d["weight"] for *_, d in G.edges(data=True)] or [1])
        for *_, d in G.edges(data=True):
            d["weight"] /= wmax
        # blok s najvećom masom u sredini, ostali se rasporede po jačini veza
        ang = np.linspace(0, 2 * np.pi, max(K - 1, 1), endpoint=False)
        init = {i: ((0, 0) if i == 0 else (np.cos(ang[i - 1]), np.sin(ang[i - 1]))) for i in range(K)}
        lay = nx.spring_layout(G, pos=init, fixed=[0] if K > 1 else None, weight="weight", seed=1, k=1.2)
        pos = np.array([lay[i] for i in range(K)])
        fig = go.Figure()
        flux = pih[:, None] * Ph
        fmax = max(flux[~np.eye(K, dtype=bool)].max() if K > 1 else 1, 1e-12)
        for a in range(K):
            for b in range(K):
                if a < b and max(Ph[a, b], Ph[b, a]) > thr:
                    fig.add_trace(go.Scatter(x=pos[[a, b], 0], y=pos[[a, b], 1], mode="lines", hoverinfo="text",
                                             text=f"B{a+1}→B{b+1}: {Ph[a,b]:.3f}<br>B{b+1}→B{a+1}: {Ph[b,a]:.3f}",
                                             line=dict(width=1 + 8 * (flux[a, b] + flux[b, a]) / (2 * fmax),
                                                       color="rgba(90,90,90,0.5)")))
        fig.add_trace(go.Scatter(x=pos[:, 0], y=pos[:, 1], mode="markers+text", text=idx,
                                 textfont=dict(color="white"), hovertext=[f"π̂ = {p:.3f}" for p in pih],
                                 marker=dict(size=18 + 80 * np.sqrt(pih), color="#1f77b4")))
        fig.update_layout(showlegend=False, height=440, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Veličina čvora ~ π̂, debljina brida ~ tok vjerojatnosti. Najveći blok je u sredini.")

# ---------------------------------------------------------------- 5. vjerojatnosti
with tab_p:
    st.caption("Sve se računa na punom lancu P za trenutnu particiju; promijeni blokove u kartici "
               "„Ručno uređivanje” i vjerojatnosti se odmah preračunaju. Start iz bloka znači: lanac je "
               "u ravnoteži unutar tog bloka (težine π).")
    idx = [f"B{i+1}" for i in range(K)]
    l, r = st.columns([1, 2])
    with l:
        start = st.selectbox("Početni blok", range(K), format_func=lambda x: idx[x],
                             key=f"p_start_{st.session_state.get('version', 0)}")
        steps = st.slider("Broj koraka t", 1, 2000, 200, 1)
        logx = st.toggle("Logaritamska os vremena", True)
    ev = evolve_blocks(A, blocks, pi, start, steps)
    with r:
        fig = go.Figure()
        tt = np.arange(steps + 1)
        for k_ in range(K):
            fig.add_trace(go.Scatter(x=tt[1:] if logx else tt, y=ev[1:, k_] if logx else ev[:, k_],
                                     mode="lines", name=idx[k_]))
        for k_ in range(K):
            fig.add_trace(go.Scatter(x=[tt[-1]], y=[pih[k_]], mode="markers", marker_symbol="line-ew-open",
                                     marker=dict(size=18), showlegend=False, hoverinfo="skip"))
        fig.update_layout(height=380, margin=dict(t=30), xaxis_title="korak t",
                          yaxis_title=f"P(lanac je u bloku | start {idx[start]})",
                          xaxis_type="log" if logx else "linear")
        st.plotly_chart(fig, width="stretch")
        st.caption("Kratke crtice desno su stacionarne mase π̂: krivulje im teže kako t raste. Što dulje "
                   "krivulja početnog bloka ostaje visoko, to je blok metastabilniji.")
    half = np.argmax(ev[:, start] < (1 + pih[start]) / 2) if (ev[:, start] < (1 + pih[start]) / 2).any() else None
    c = st.columns(3)
    c[0].metric(f"P(u {idx[start]} nakon {steps} koraka)", f"{ev[-1, start]:.3f}")
    c[1].metric("Pola puta do ravnoteže", f"{half} koraka" if half else f"> {steps} koraka")
    c[2].metric("Očekivani boravak (1/(1−P̂_II))", f"{residence_times(Ph)[start]:.1f} koraka")

    st.divider()
    st.subheader("Vrijeme do dolaska i vjerojatnost dolaska")
    l, r = st.columns(2)
    with l:
        target = st.selectbox("Ciljni blok", range(K), format_func=lambda x: idx[x],
                              key=f"p_target_{st.session_state.get('version', 0)}")
        h = mean_hitting_times(A, blocks, pi, target)
        st.dataframe(pd.DataFrame({"iz bloka": idx, f"očekivano koraka do {idx[target]}": h})
                     .style.format({f"očekivano koraka do {idx[target]}": "{:.1f}"}), hide_index=True,
                     width="stretch")
    with r:
        if K >= 3:
            avoid = st.selectbox("…prije nego što uđe u blok", [x for x in range(K) if x != target],
                                 format_func=lambda x: idx[x],
                                 key=f"p_avoid_{st.session_state.get('version', 0)}")
            u = hitting_probabilities(A, blocks, pi, target, avoid)
            st.dataframe(pd.DataFrame({"iz bloka": idx, f"P(prvo {idx[target]}, a ne {idx[avoid]})": u})
                         .style.format({f"P(prvo {idx[target]}, a ne {idx[avoid]})": "{:.3f}"})
                         .background_gradient(cmap="Blues", vmin=0, vmax=1,
                                              subset=[f"P(prvo {idx[target]}, a ne {idx[avoid]})"]),
                         hide_index=True, width="stretch")
        else:
            st.info("Za usporedbu dva cilja trebaju barem 3 bloka.")
    st.caption("Primjer čitanja: ako iz rijetkog stanja B6 lanac s vjerojatnošću 0.5 prvo dođe u B2, a s 0.5 "
               "u B3, onda je B6 'most' između B2 i B3. Ovo su tzv. committor vjerojatnosti iz teorije "
               "prijelaznih putova.")

# ---------------------------------------------------------------- 6. stanje
with tab_st:
    if named:
        s = st.selectbox("Stanje", range(n), format_func=lambda x: f"{x}: {state_names[x]}",
                         key=f"state_info_named_{st.session_state.get('version', 0)}")
    else:
        s = st.number_input("Stanje", 0, n - 1, 0, key="state_info")
    row = A[s]
    top = [t for t in np.argsort(-row)[:10] if row[t] > 0]
    c = st.columns(3)
    c[0].metric("Blok", f"B{lab[s]+1}")
    c[1].metric("π stanja", f"{pi[s]:.4f}")
    c[2].metric("Vjerojatnost ostanka u svom bloku", f"{row[blocks[lab[s]]].sum():.3f}")
    st.dataframe(pd.DataFrame({"prelazi u stanje": [state_names[t] for t in top] if named else top,
                               "blok": [f"B{lab[t]+1}" for t in top],
                               "vjerojatnost": row[top]}).style.format({"vjerojatnost": "{:.4f}"}),
                 hide_index=True)
    out = pd.Series(row).groupby(lab).sum()
    out.index = [f"B{i+1}" for i in out.index]
    st.bar_chart(out, horizontal=True, height=250)
    st.caption("Stanje koje velik dio vjerojatnosti šalje u drugi blok je rubno; kandidat za premještanje.")
    leak = np.array([1 - A[i, blocks[lab[i]]].sum() for i in range(n)])
    worst = np.argsort(-leak)[:10]
    st.markdown("**Najrubnija stanja** (najviše vjerojatnosti izlazi iz vlastitog bloka):")
    st.dataframe(pd.DataFrame({"stanje": [state_names[w] for w in worst] if named else worst,
                               "blok": [f"B{lab[w]+1}" for w in worst],
                               "izlaz iz bloka": leak[worst]}).style.format({"izlaz iz bloka": "{:.3f}"}),
                 hide_index=True)

# ---------------------------------------------------------------- 7. izvoz i sesija
with tab_x:
    c = st.columns(3)
    out_lab = pd.DataFrame({"stanje": range(n), "blok": lab + 1})
    if named:
        out_lab.insert(1, "naziv", state_names)
    if truth is not None:
        out_lab["prava oznaka"] = truth
    c[0].download_button("Oznake blokova (CSV)", out_lab.to_csv(index=False), f"{name}_blokovi.csv", "text/csv")
    c[1].download_button("Agregirani lanac P̂ (CSV)", pd.DataFrame(Ph, index=idx, columns=idx).to_csv(),
                         f"{name}_agregirani.csv", "text/csv")
    buf = io.StringIO()
    np.savetxt(buf, A[np.ix_(order, order)], delimiter=",", fmt="%.8g")
    c[2].download_button("Preslagana matrica (CSV)", buf.getvalue(), f"{name}_preslagano.csv", "text/csv")

    st.divider()
    st.subheader("Sesija")
    st.download_button("Spremi sesiju (JSON)", json.dumps({"matrica": name, "n": n, "blokovi": blocks}),
                       f"{name}_sesija.json", "application/json")
    sess = st.file_uploader("Nastavi spremljenu sesiju", type="json")
    if sess is not None and st.button("Učitaj sesiju"):
        d = json.loads(sess.getvalue())
        if d.get("n") != n:
            st.error(f"Sesija je za matricu s {d.get('n')} stanja, a učitana ima {n}.")
        else:
            set_blocks([list(map(int, b)) for b in d["blokovi"]], "Sesija učitana."); st.rerun()

    st.divider()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.spy(A[np.ix_(order, order)], markersize=0.6)
    for e in np.cumsum([len(b) for b in blocks])[:-1] - 0.5:
        ax.axhline(e, color="crimson", lw=0.6); ax.axvline(e, color="crimson", lw=0.6)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{name}: {K} blokova")
    for fmt in ["png", "pdf"]:
        b = io.BytesIO(); fig.savefig(b, format=fmt, dpi=200, bbox_inches="tight")
        st.download_button(f"Slika preslagane matrice ({fmt.upper()})", b.getvalue(), f"{name}_preslagano.{fmt}")
    plt.close(fig)
