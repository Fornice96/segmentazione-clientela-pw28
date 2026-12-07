"""Dashboard interattiva (Streamlit) per la segmentazione della clientela.

Progetto PW 28. La logica di calcolo sta in clustering.py e genera_dati.py: qui
ci sono solo l'interfaccia e i grafici.

Avvio:
    streamlit run app.py
Si apre da sola nel browser (di solito su http://localhost:8501).

Streamlit riesegue questo file dall'alto a ogni interazione dell'utente; per
questo i calcoli pesanti sono messi in funzioni con @st.cache_data.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from clustering import (
    K_ATTESO,
    K_MAX,
    K_MIN,
    N_PROVE_STABILITA,
    PESO_CATEGORIA_PREDEFINITO,
    VARIABILE_CATEGORICA,
    VARIABILI_NUMERICHE,
    analisi_robustezza,
    associazione_segmenti,
    assegna_nuovi_clienti,
    azione_marketing,
    confronta_con_profili_nascosti,
    confronto_preprocessing,
    k_migliore,
    prepara_variabili,
    profili_segmenti,
    pulisci_dati,
    segmenta,
    valuta_k_stabilita,
)
from genera_dati import N_CLIENTI_PREDEFINITO, SEED_PREDEFINITO, genera_clienti

# La traccia chiede da 3 a 5 segmenti: la scelta manuale resta in questo
# intervallo; il confronto metodologico (scheda "Scelta di K") prova K da 2 a 8.
K_TRACCIA_MIN, K_TRACCIA_MAX = 3, 5

st.set_page_config(page_title="Segmentazione clientela", page_icon="📊",
                   layout="wide")

ETICHETTE = {
    "frequenza": "Frequenza (richieste in 6 mesi)",
    "spesa_media": "Spesa media (€)",
    "giorni_ultima": "Giorni dall'ultima richiesta",
    "categoria_preferita": "Categoria preferita",
    "segmento": "Segmento",
    "zona": "Zona",
    "data_iscrizione": "Data di iscrizione",
}

# Nomi dei campi opzionali del CSV caricato, usati solo per i filtri
CAMPI_FILTRO = ("zona", "data_iscrizione")

COLORE_EVIDENZA = "#1565C0"   # K scelto nel grafico del silhouette
COLORE_SPENTO = "#90A4AE"     # gli altri K
COLORE_STABILITA = "#2E7D32"

COLORI = {
    "Fedeli alto valore": "#2E7D32",
    "Regolari": "#1565C0",
    "Nuovi clienti": "#00897B",
    "A rischio di abbandono": "#C62828",
    "Occasionali basso valore": "#F9A825",
}
PALETTE_EXTRA = px.colors.qualitative.Set2


def colore(segmento: str, i: int) -> str:
    """Colore di un segmento; per i nomi non previsti usa una palette di riserva."""
    return COLORI.get(segmento.split(" (")[0], PALETTE_EXTRA[i % len(PALETTE_EXTRA)])


@st.cache_data
def carica_dati_sintetici(n: int, seed: int) -> pd.DataFrame:
    """Genera i dati sintetici (in cache: si rigenerano solo se cambiano n o seed)."""
    return genera_clienti(n, seed)


@st.cache_data
def esegui_segmentazione(df: pd.DataFrame, k, peso: float, usa_log: bool,
                         criterio: str = "silhouette"):
    """Esegue la segmentazione completa (in cache)."""
    return segmenta(df, k, peso, usa_log=usa_log, criterio=criterio)


@st.cache_data(show_spinner="Calcolo della stabilità in corso...")
def esegui_stabilita(df: pd.DataFrame, peso: float, usa_log: bool):
    """Calcola la stabilità per ogni K (lento, quindi in cache)."""
    X, _ = prepara_variabili(df, peso, usa_log)
    return valuta_k_stabilita(X)


@st.cache_data
def esegui_confronto(df: pd.DataFrame, nascosti, peso: float):
    """Confronto con e senza logaritmo (in cache)."""
    return confronto_preprocessing(df, nascosti, peso)


@st.cache_data(show_spinner="Test di robustezza in corso...")
def esegui_robustezza(con_stabilita: bool = False):
    """Test di robustezza su dati sempre meno netti (in cache)."""
    return analisi_robustezza(con_stabilita=con_stabilita)


# ---------------------------------------------------------------------------
# Barra laterale: impostazioni
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Impostazioni")

st.sidebar.subheader("Dati")
origine = st.sidebar.radio("Origine dei dati",
                           ["Dati sintetici", "Carica un CSV"],
                           help="I dati sintetici sono inventati e non contengono "
                                "informazioni personali.")

profili_nascosti = None
if origine == "Dati sintetici":
    n_clienti = st.sidebar.slider("Numero di clienti", 100, 2000,
                                  N_CLIENTI_PREDEFINITO, step=100)
    seed = st.sidebar.number_input("Seed (riproducibilità)", 0, 99999,
                                   SEED_PREDEFINITO)
    completi = carica_dati_sintetici(n_clienti, int(seed))
    dati = completi.drop(columns="profilo_nascosto")
    profili_nascosti = completi[["id_cliente", "profilo_nascosto"]]
else:
    file = st.sidebar.file_uploader("CSV con le colonne della traccia", type="csv")
    richieste = ["id_cliente", *VARIABILI_NUMERICHE, VARIABILE_CATEGORICA]
    st.sidebar.caption("Colonne richieste: " + ", ".join(richieste)
                       + ". Facoltative (per i filtri): zona, data_iscrizione.")
    if file is None:
        st.info("Carica un file CSV dalla barra laterale per iniziare.")
        st.stop()
    dati = pd.read_csv(file)
    mancanti = [c for c in richieste if c not in dati.columns]
    if mancanti:
        st.error("Nel file mancano le colonne: " + ", ".join(mancanti))
        st.stop()
    opzionali = [c for c in CAMPI_FILTRO if c in dati.columns]
    righe_prima = len(dati)
    dati = pulisci_dati(dati[richieste + opzionali])
    if len(dati) != righe_prima:
        st.sidebar.info(f"Pulizia dei dati: {righe_prima - len(dati)} righe "
                        "rimosse (duplicati o senza codice cliente). I valori "
                        "mancanti sono stati sostituiti con mediana o categoria "
                        "più frequente.")

st.sidebar.subheader("Modello")
scelta_k = st.sidebar.radio(
    "Numero di segmenti (K)",
    ["Automatico (silhouette)", "Automatico (stabilità)", "Manuale"],
    help="Il silhouette misura quanto i gruppi sono separati; la stabilità "
         "misura se gli stessi gruppi ricompaiono analizzando metà clienti "
         "diversi.")
k = None
criterio = "stabilita" if "stabilità" in scelta_k else "silhouette"
if scelta_k == "Manuale":
    k = st.sidebar.slider("K", K_TRACCIA_MIN, K_TRACCIA_MAX, K_ATTESO)
peso = st.sidebar.slider("Peso della categoria preferita", 0.0, 1.0,
                         PESO_CATEGORIA_PREDEFINITO, step=0.1,
                         help="0 = la categoria non influisce sui gruppi; "
                              "1 = pesa quanto le variabili numeriche.")

usa_log = st.sidebar.checkbox(
    "Trasformazione logaritmica", value=True,
    help="Riduce l'asimmetria delle variabili numeriche prima del "
         "clustering. Disattivala per vedere come cambiano i gruppi.")

ris = esegui_segmentazione(dati, k, peso, usa_log, criterio)
clienti, profili = ris["clienti"], ris["profili"]
ordine = list(profili["segmento"])
mappa_colori = {s: colore(s, i) for i, s in enumerate(ordine)}

# ---------------------------------------------------------------------------
# Filtri interattivi: zona, periodo (data di iscrizione), categoria.
# La segmentazione resta quella calcolata su tutti i clienti: i filtri cambiano
# solo quali clienti vengono mostrati e riassunti.
# ---------------------------------------------------------------------------
st.sidebar.subheader("Filtri")
maschera = pd.Series(True, index=clienti.index)
if "zona" in clienti.columns:
    zone = sorted(clienti["zona"].unique())
    zone_sel = st.sidebar.multiselect("Zona", zone, default=zone)
    maschera &= clienti["zona"].isin(zone_sel)
if "data_iscrizione" in clienti.columns:
    clienti["data_iscrizione"] = pd.to_datetime(clienti["data_iscrizione"])
    d_min = clienti["data_iscrizione"].min().date()
    d_max = clienti["data_iscrizione"].max().date()
    periodo = st.sidebar.date_input("Periodo di iscrizione", (d_min, d_max),
                                    min_value=d_min, max_value=d_max)
    if len(periodo) == 2:
        maschera &= clienti["data_iscrizione"].between(
            pd.Timestamp(periodo[0]), pd.Timestamp(periodo[1]))
categorie = sorted(clienti[VARIABILE_CATEGORICA].unique())
cat_filtro = st.sidebar.multiselect("Categoria di servizio preferita", categorie,
                                    default=categorie)
maschera &= clienti[VARIABILE_CATEGORICA].isin(cat_filtro)
vista = clienti[maschera]
if vista.empty:
    st.warning("Nessun cliente corrisponde ai filtri scelti. Allarga la selezione "
               "nella barra laterale.")
    st.stop()

# Profili ricalcolati sui soli clienti filtrati (stessi nomi di segmento)
nome_di_cluster = clienti.groupby("cluster")["segmento"].first()
profili_vista = profili_segmenti(vista, vista["cluster"].to_numpy())
profili_vista.insert(0, "segmento", profili_vista.index.map(nome_di_cluster))
profili_vista["azione_marketing"] = profili_vista["segmento"].map(azione_marketing)
profili_vista = profili_vista.sort_values("valore_6_mesi", ascending=False)

# ---------------------------------------------------------------------------
# Intestazione
# ---------------------------------------------------------------------------
st.title("📊 Segmentazione automatica della clientela")
st.caption("Prototipo di clustering non supervisionato (K-means) per "
           "un'azienda digitale di servizi on-demand · PW 28")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clienti mostrati", f"{len(vista):,}".replace(",", "."),
          delta=None if len(vista) == len(clienti)
          else f"su {len(clienti)} totali", delta_color="off")
c2.metric("Segmenti trovati (K)", ris["k"])
c3.metric("Silhouette score", f"{ris['silhouette']:.3f}",
          help="Da -1 a 1: più è alto, più i gruppi sono compatti e separati.")
c4.metric("Spesa media", f"€ {vista['spesa_media'].mean():.2f}")

tab_seg, tab_prof, tab_k, tab_esplora, tab_nuovo, tab_dati, tab_rob = st.tabs(
    ["🗺️ Segmenti", "👥 Profili e azioni", "📈 Scelta di K",
     "🔎 Esplora clienti", "➕ Nuovo cliente", "🧾 Dati e validazione",
     "🧪 Analisi critica"])

# ---------------------------------------------------------------------------
# Scheda 1: mappa dei segmenti
# ---------------------------------------------------------------------------
with tab_seg:
    sx, dx = st.columns([3, 2])
    with sx:
        var = ris["varianza_pca"]
        fig = px.scatter(
            vista, x="pca_1", y="pca_2", color="segmento",
            category_orders={"segmento": ordine},
            color_discrete_map=mappa_colori,
            hover_data={"id_cliente": True, "frequenza": True,
                        "spesa_media": ":.2f", "giorni_ultima": True,
                        "categoria_preferita": True,
                        "pca_1": False, "pca_2": False},
            labels={**ETICHETTE,
                    "pca_1": f"Componente 1 ({var[0]:.0%} varianza)",
                    "pca_2": f"Componente 2 ({var[1]:.0%} varianza)"},
            title="Mappa dei clienti (PCA a 2 dimensioni)")
        fig.update_traces(marker=dict(size=7, opacity=0.75))
        fig.update_layout(legend_title_text="", height=480)
        st.plotly_chart(fig, width="stretch")
        st.caption("Ogni punto è un cliente. La PCA comprime le variabili in "
                    "due assi solo per poterle disegnare: clienti vicini hanno "
                    "comportamenti simili.")
    with dx:
        fig = px.bar(profili_vista, x="clienti", y="segmento", orientation="h",
                     color="segmento", color_discrete_map=mappa_colori,
                     text=profili_vista["quota_%"].map(lambda q: f"{q:.0f}%"),
                     labels={"clienti": "Clienti", "segmento": ""},
                     title="Dimensione dei segmenti")
        fig.update_layout(showlegend=False, height=480,
                          yaxis={"categoryorder": "array",
                                 "categoryarray": ordine[::-1]})
        st.plotly_chart(fig, width="stretch")

    st.subheader("Scatter su due caratteristiche")
    a, b = st.columns(2)
    x_var = a.selectbox("Asse X", VARIABILI_NUMERICHE, index=0,
                        format_func=ETICHETTE.get)
    y_var = b.selectbox("Asse Y", VARIABILI_NUMERICHE, index=2,
                        format_func=ETICHETTE.get)
    fig = px.scatter(vista, x=x_var, y=y_var, color="segmento",
                     category_orders={"segmento": ordine},
                     color_discrete_map=mappa_colori, labels=ETICHETTE,
                     hover_data=["id_cliente", VARIABILE_CATEGORICA])
    fig.update_traces(marker=dict(size=7, opacity=0.75))
    fig.update_layout(legend_title_text="", height=420)
    st.plotly_chart(fig, width="stretch")
    st.caption("Ogni punto è un cliente, sulle due caratteristiche scelte. "
               "Di default: frequenza e giorni dall'ultima richiesta.")

    st.subheader("Segmenti per zona e per anzianità")
    letture = {"zona": "Zona", "anzianita": "Anzianità (da data di iscrizione)"}
    if "zona" not in vista.columns:
        letture.pop("zona")
    if "data_iscrizione" not in vista.columns:
        letture.pop("anzianita")
    if letture:
        lettura = st.radio("Leggi i segmenti per", list(letture),
                           format_func=letture.get, horizontal=True)
        ass = associazione_segmenti(vista, lettura)
        if ass is None:
            st.info("Con i filtri scelti i clienti sono troppo pochi per il "
                    "confronto.")
        else:
            tabella_ass, chi2, p_value, gdl, _ = ass
            lungo = tabella_ass.reset_index().melt(
                id_vars="segmento", var_name="gruppo", value_name="clienti")
            fig = px.bar(lungo, x="segmento", y="clienti", color="gruppo",
                         category_orders={"segmento": ordine},
                         labels={"segmento": "", "gruppo": letture[lettura],
                                 "clienti": "Clienti"})
            fig.update_layout(height=380)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Test chi-quadro di indipendenza: χ² = {chi2:.1f}, "
                       f"{gdl} gradi di libertà, p = {p_value:.3g}. Un p basso "
                       "indica che i segmenti si distribuiscono in modo diverso "
                       "tra i gruppi; con dati sintetici dipende da come sono "
                       "stati generati, non da un fenomeno reale.")

    st.subheader("Confronto tra segmenti")
    var_sel = st.selectbox("Variabile", VARIABILI_NUMERICHE,
                           format_func=ETICHETTE.get)
    fig = px.box(vista, x="segmento", y=var_sel, color="segmento",
                 category_orders={"segmento": ordine},
                 color_discrete_map=mappa_colori, labels=ETICHETTE, points=False)
    fig.update_layout(showlegend=False, height=380, xaxis_title="")
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Scheda 2: profili e azioni di marketing
# ---------------------------------------------------------------------------
with tab_prof:
    st.subheader("Profilo medio di ogni segmento")
    tabella = profili_vista[["segmento", "clienti", "quota_%", "frequenza",
                             "spesa_media", "giorni_ultima", "valore_6_mesi",
                             "categoria_principale"]]
    st.dataframe(
        tabella, hide_index=True, width="stretch",
        column_config={
            "segmento": "Segmento", "clienti": "Clienti",
            "quota_%": st.column_config.NumberColumn("Quota", format="%.1f %%"),
            "frequenza": st.column_config.NumberColumn(
                "Frequenza media", format="%.1f"),
            "spesa_media": st.column_config.NumberColumn(
                "Spesa media", format="€ %.2f"),
            "giorni_ultima": st.column_config.NumberColumn(
                "Giorni dall'ultima", format="%.0f"),
            "valore_6_mesi": st.column_config.NumberColumn(
                "Valore 6 mesi", format="€ %.0f", help="Frequenza × spesa media"),
            "categoria_principale": "Categoria principale",
        })

    st.subheader("Categorie preferite per segmento")
    quota_cat = (vista.groupby("segmento")[VARIABILE_CATEGORICA]
                 .value_counts(normalize=True).mul(100).rename("quota")
                 .reset_index())
    fig = px.bar(quota_cat, x="segmento", y="quota", color=VARIABILE_CATEGORICA,
                 category_orders={"segmento": ordine},
                 color_discrete_sequence=px.colors.qualitative.Safe,
                 labels={**ETICHETTE, "quota": "% clienti del segmento"})
    fig.update_layout(height=380, xaxis_title="", legend_title_text="")
    st.plotly_chart(fig, width="stretch")

    st.subheader("🎯 Azioni di marketing consigliate")
    for _, riga in profili_vista.iterrows():
        with st.container(border=True):
            st.markdown(f"**{riga['segmento']}** · {int(riga['clienti'])} clienti "
                        f"({riga['quota_%']:.0f}%) · categoria principale: "
                        f"{riga['categoria_principale']}")
            st.write(riga["azione_marketing"] or
                     "Segmento da interpretare manualmente.")

# ---------------------------------------------------------------------------
# Scheda 3: scelta di K
# ---------------------------------------------------------------------------
with tab_k:
    st.markdown("Per scegliere quanti gruppi creare si prova K-means con "
                f"K da {K_MIN} a {K_MAX} e si confrontano due indicatori.")
    val = ris["valutazione_k"]
    sx, dx = st.columns(2)
    with sx:
        fig = go.Figure(go.Scatter(x=val["k"], y=val["inerzia"],
                                   mode="lines+markers"))
        fig.add_vline(x=ris["k"], line_dash="dash", line_color="grey")
        fig.update_layout(title="Metodo del gomito (inerzia)", height=380,
                          xaxis_title="K", yaxis_title="Inerzia")
        st.plotly_chart(fig, width="stretch")
        st.caption("L'inerzia scende sempre all'aumentare di K: il K giusto "
                   "è nel \"gomito\", dove smette di scendere velocemente.")
    with dx:
        fig = go.Figure(go.Bar(x=val["k"], y=val["silhouette"],
                               marker_color=[COLORE_EVIDENZA if kk == ris["k"]
                                             else COLORE_SPENTO for kk in val["k"]]))
        fig.update_layout(title="Silhouette score", height=380,
                          xaxis_title="K", yaxis_title="Silhouette")
        st.plotly_chart(fig, width="stretch")
        st.caption("Il silhouette misura quanto ogni cliente è vicino al "
                   "proprio gruppo e lontano dagli altri: più alto è, meglio è.")
    st.subheader("Un terzo criterio: la stabilità")
    st.markdown(
        "I due indicatori qui sopra guardano la **forma** dei gruppi. Un terzo "
        "modo di scegliere K è chiedersi se quei gruppi **ricompaiono** "
        "analizzando clienti diversi: i clienti vengono divisi a caso in due "
        "metà, K-means viene addestrato separatamente su ciascuna e si misura "
        "quanto le due analisi concordano (Adjusted Rand Index, media su "
        f"{N_PROVE_STABILITA} divisioni). Un valore vicino a 1 indica che "
        "quei gruppi sono una caratteristica dei dati e non del campione.")
    stab = esegui_stabilita(dati, peso, usa_log)
    k_stab = k_migliore(stab, "stabilita")
    fig = go.Figure(go.Scatter(x=stab["k"], y=stab["stabilita"],
                               mode="lines+markers", line=dict(color=COLORE_STABILITA)))
    fig.add_vline(x=k_stab, line_dash="dash", line_color="grey")
    fig.update_layout(title="Stabilità della soluzione al variare di K",
                      height=380, xaxis_title="K", yaxis_title="Stabilità",
                      yaxis_range=[0, 1])
    st.plotly_chart(fig, width="stretch")
    sx, dx = st.columns(2)
    sx.metric("K scelto dal silhouette", k_migliore(val, "silhouette"))
    dx.metric("K scelto dalla stabilità", k_stab)
    st.dataframe(val.merge(stab, on="k").round(3), hide_index=True,
                 width="stretch")

# ---------------------------------------------------------------------------
# Scheda 4: esplora i clienti
# ---------------------------------------------------------------------------
with tab_esplora:
    seg_sel = st.multiselect("Segmenti", ordine, default=ordine)
    filtrati = vista[vista["segmento"].isin(seg_sel)]
    extra = [c for c in CAMPI_FILTRO if c in filtrati.columns]
    colonne = ["id_cliente", "segmento", *extra, *VARIABILI_NUMERICHE,
               VARIABILE_CATEGORICA]
    st.write(f"{len(filtrati)} clienti selezionati (filtri di zona, periodo e "
             "categoria nella barra laterale)")
    st.dataframe(filtrati[colonne], hide_index=True, width="stretch",
                 column_config=ETICHETTE)
    st.download_button("⬇️ Scarica la selezione (CSV)",
                       filtrati[colonne].to_csv(index=False).encode("utf-8"),
                       "clienti_segmentati.csv", "text/csv")

# ---------------------------------------------------------------------------
# Scheda 5: nuovo cliente
# ---------------------------------------------------------------------------
with tab_nuovo:
    st.markdown("Inserisci i dati di un nuovo cliente per sapere a quale segmento "
                "appartiene. Il modello non viene riaddestrato: il cliente viene "
                "assegnato al segmento con il centro più vicino.")
    categorie_tutte = sorted(clienti[VARIABILE_CATEGORICA].unique())
    with st.form("nuovo_cliente"):
        a, b = st.columns(2)
        freq_n = a.number_input("Richieste negli ultimi 6 mesi", 0, 100, 8)
        spesa_n = b.number_input("Spesa media per richiesta (€)", 1.0, 1000.0, 45.0)
        a, b = st.columns(2)
        giorni_n = a.number_input("Giorni dall'ultima richiesta", 0, 730, 20)
        cat_n = b.selectbox("Categoria preferita", categorie_tutte)
        invia = st.form_submit_button("Trova il segmento")
    if invia:
        nuovo = pd.DataFrame([{"frequenza": freq_n, "spesa_media": spesa_n,
                               "giorni_ultima": giorni_n,
                               VARIABILE_CATEGORICA: cat_n}])
        esito = assegna_nuovi_clienti(dati, ris, nuovo, peso, usa_log)
        st.success(f"Segmento assegnato: **{esito.loc[0, 'segmento']}**")
        st.write(esito.loc[0, "azione_marketing"])
        st.caption("Per confronto, il profilo medio di quel segmento:")
        st.dataframe(profili[profili["segmento"] == esito.loc[0, "segmento"]]
                     [["segmento", "clienti", "frequenza", "spesa_media",
                       "giorni_ultima", "categoria_principale"]],
                     hide_index=True, width="stretch")

    st.subheader("Più clienti da file")
    file_n = st.file_uploader("CSV con le colonne frequenza, spesa_media, "
                              "giorni_ultima, categoria_preferita", type="csv",
                              key="csv_nuovi")
    if file_n is not None:
        nuovi = pd.read_csv(file_n)
        richieste_n = [*VARIABILI_NUMERICHE, VARIABILE_CATEGORICA]
        mancanti_n = [c for c in richieste_n if c not in nuovi.columns]
        sconosciute = (set(nuovi[VARIABILE_CATEGORICA].dropna())
                       - set(categorie_tutte)) if not mancanti_n else set()
        if mancanti_n:
            st.error("Nel file mancano le colonne: " + ", ".join(mancanti_n))
        elif sconosciute:
            st.error("Categorie non presenti nei dati: "
                     + ", ".join(sorted(sconosciute)))
        else:
            nuovi = nuovi.dropna(subset=richieste_n)
            esiti = assegna_nuovi_clienti(dati, ris, nuovi, peso, usa_log)
            st.dataframe(esiti.drop(columns="azione_marketing"),
                         hide_index=True, width="stretch")
            st.download_button("⬇️ Scarica i risultati (CSV)",
                               esiti.drop(columns="azione_marketing")
                               .to_csv(index=False).encode("utf-8"),
                               "nuovi_clienti_segmentati.csv", "text/csv")

# ---------------------------------------------------------------------------
# Scheda 6: dati e validazione
# ---------------------------------------------------------------------------
with tab_dati:
    st.subheader("Statistiche descrittive dei dati")
    st.dataframe(dati[VARIABILI_NUMERICHE].describe().round(2)
                 .rename(columns=ETICHETTE)
                 .rename(index={"count": "N. clienti", "mean": "Media",
                                "std": "Deviazione std", "min": "Minimo",
                                "25%": "1° quartile", "50%": "Mediana",
                                "75%": "3° quartile", "max": "Massimo"}),
                 width="stretch")
    var_hist = st.selectbox("Distribuzione di", VARIABILI_NUMERICHE,
                            format_func=ETICHETTE.get, key="hist")
    fig = px.histogram(dati, x=var_hist, nbins=30, labels=ETICHETTE)
    fig.update_layout(height=320)
    st.plotly_chart(fig, width="stretch")

    if profili_nascosti is not None:
        st.subheader("Validazione sui profili nascosti")
        ari, incrocio = confronta_con_profili_nascosti(clienti, profili_nascosti)
        st.metric("Adjusted Rand Index", f"{ari:.3f}",
                  help="1 = segmenti identici ai profili usati per generare i "
                       "dati; 0 = come un raggruppamento casuale.")
        st.caption("I dati sintetici sono stati generati a partire da profili "
                   "noti che l'algoritmo NON ha visto. La tabella mostra come "
                   "i clienti di ogni profilo sono finiti nei segmenti trovati.")
        st.dataframe(incrocio, width="stretch")

# ---------------------------------------------------------------------------
# Scheda 7: analisi critica del metodo
# ---------------------------------------------------------------------------
with tab_rob:
    st.subheader("1. Effetto della trasformazione logaritmica")
    st.markdown("La stessa segmentazione eseguita sui dati correnti con e "
                "senza trasformazione logaritmica delle variabili numeriche.")
    conf = esegui_confronto(dati, profili_nascosti, peso)
    st.dataframe(
        conf, hide_index=True, width="stretch",
        column_config={
            "preprocessing": "Preparazione dei dati",
            "k_scelto": "K scelto",
            "silhouette": st.column_config.NumberColumn("Silhouette", format="%.3f"),
            "ari": st.column_config.NumberColumn("Adjusted Rand Index", format="%.3f"),
        })
    st.caption("Senza logaritmo il silhouette può risultare più alto pur "
               "scegliendo meno gruppi: un silhouette elevato non garantisce "
               "da solo una segmentazione utile.")

    st.subheader("2. Test di robustezza: gruppi sempre meno netti")
    st.markdown(
        "I dati predefiniti nascono da profili ben distinti, quindi ritrovarli "
        "è relativamente facile. Qui la variabilità interna di ogni profilo "
        "viene aumentata passo dopo passo (1,0 = dati predefiniti; 2,0 = "
        "variabilità doppia) per vedere quando il metodo smette di "
        "funzionare. Ogni valore è la media su 5 dataset generati con seed "
        "diversi.")
    if profili_nascosti is None:
        st.info("Il test usa i dati sintetici: è indipendente dal file caricato.")
    con_stab = st.checkbox(
        "Confronta anche il criterio della stabilità (più lento, alcuni minuti)",
        value=False)
    if st.button("▶️ Esegui il test di robustezza"):
        st.session_state["robustezza"] = True
        st.session_state["rob_stab"] = con_stab
    if st.session_state.get("robustezza"):
        rob = esegui_robustezza(st.session_state.get("rob_stab", False))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rob["sovrapposizione"], y=rob["ari_k_atteso"],
                                 mode="lines+markers",
                                 name=f"ARI con K = {K_ATTESO} fissato"))
        fig.add_trace(go.Scatter(x=rob["sovrapposizione"], y=rob["ari_k_auto"],
                                 mode="lines+markers", name="ARI con K automatico"))
        if "ari_k_stabilita" in rob.columns:
            fig.add_trace(go.Scatter(x=rob["sovrapposizione"],
                                     y=rob["ari_k_stabilita"],
                                     mode="lines+markers",
                                     name="ARI con K scelto dalla stabilità"))
        fig.add_trace(go.Scatter(x=rob["sovrapposizione"], y=rob["silhouette"],
                                 mode="lines+markers", name="Silhouette",
                                 line=dict(dash="dot")))
        fig.update_layout(height=420, yaxis_range=[0, 1],
                          xaxis_title="Livello di sovrapposizione dei profili",
                          yaxis_title="Valore dell'indice", legend_title_text="")
        st.plotly_chart(fig, width="stretch")
        colonna = st.column_config.NumberColumn
        st.dataframe(
            rob, hide_index=True, width="stretch",
            column_config={
                "sovrapposizione": colonna("Sovrapposizione", format="%.2f"),
                "k_corretto_%": colonna(f"K = {K_ATTESO} scelto", format="%.0f %%"),
                "k_scelti": "K scelti (5 seed)",
                "silhouette": colonna("Silhouette", format="%.3f"),
                "ari_k_auto": colonna("ARI, K automatico", format="%.3f"),
                "ari_k_atteso": colonna(f"ARI, K = {K_ATTESO}", format="%.3f"),
                "k_corretto_stab_%": colonna(f"K = {K_ATTESO} scelto (stabilità)",
                                             format="%.0f %%"),
                "k_scelti_stab": "K scelti dalla stabilità",
                "ari_k_stabilita": colonna("ARI, K da stabilità", format="%.3f"),
            })
        st.caption("Lettura: quando i profili si sovrappongono, il silhouette "
                   "tende a scegliere meno gruppi di quelli reali e l'accordo "
                   "con i profili nascosti cala rapidamente. Su dati reali, "
                   "dove i gruppi non sono mai così netti, i segmenti vanno "
                   "quindi interpretati e validati con chi conosce il business.")
