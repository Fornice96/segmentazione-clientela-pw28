"""Segmentazione automatica dei clienti con K-means.

K-means è un algoritmo di apprendimento non supervisionato: riceve solo le
variabili dei clienti, senza etichette, e li raggruppa in base alla somiglianza.

Passi della pipeline (funzione `segmenta`):
    0. pulizia di base dei dati
    1. preparazione delle variabili (logaritmo, standardizzazione, one-hot)
    2. scelta del numero di gruppi K (gomito, silhouette, stabilità)
    3. addestramento di K-means con il K scelto
    4. descrizione dei segmenti (profilo medio, nome, azione di marketing)
    5. proiezione PCA a 2 dimensioni, solo per il grafico
    6. validazione sui profili nascosti usati per generare i dati

Uso da terminale (dopo aver eseguito genera_dati.py):
    python clustering.py                  # sceglie K in automatico
    python clustering.py --k 4            # forza K = 4
    python clustering.py --robustezza     # analisi critica del metodo
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from genera_dati import genera_clienti

SEED = 42
VARIABILI_NUMERICHE = ["frequenza", "spesa_media", "giorni_ultima"]
VARIABILE_CATEGORICA = "categoria_preferita"

# Intervallo di K provati. K_ATTESO è il numero di profili usati per generare
# i dati sintetici: serve solo al test di robustezza.
K_MIN, K_MAX = 2, 8
K_ATTESO = 5

# Ripetizioni di K-means per ogni K: tengono la soluzione migliore (inerzia
# minima), perché K-means dipende dai centri iniziali casuali.
N_INIZIALIZZAZIONI = 10
# Divisioni a metà dei clienti usate per misurare la stabilità.
N_PROVE_STABILITA = 20

# Peso delle colonne della categoria rispetto alle variabili numeriche.
# Con 1.0 la categoria (4 colonne one-hot) tende a dominare la distanza e i
# gruppi si formano "per categoria" invece che "per comportamento"; con un
# peso ridotto la categoria contribuisce senza prevalere.
PESO_CATEGORIA_PREDEFINITO = 0.5

# Un'azione di marketing concreta per ciascun tipo di segmento
AZIONI_MARKETING = {
    "Fedeli alto valore": (
        "Programma fedeltà premium: accesso prioritario, servizi in anteprima "
        "e un omaggio ogni 10 richieste. Obiettivo: trattenerli e farne "
        "promotori (codice invito per amici)."
    ),
    "Regolari": (
        "Pacchetti in abbonamento mensile con piccolo sconto e proposte di "
        "servizi complementari (cross-selling). Obiettivo: aumentare "
        "frequenza e valore medio."
    ),
    "Nuovi clienti": (
        "Percorso di benvenuto: sconto sulla seconda richiesta e guida ai "
        "servizi disponibili. Obiettivo: trasformare la prova in abitudine."
    ),
    "A rischio di abbandono": (
        "Campagna di riattivazione: messaggio personalizzato \"ci manchi\" "
        "con buono a scadenza breve e breve sondaggio sul motivo "
        "dell'inattività."
    ),
    "Occasionali basso valore": (
        "Comunicazioni a basso costo (notifiche, newsletter) con offerte "
        "sulla categoria preferita e bundle a prezzo contenuto. Obiettivo: "
        "alzare lo scontrino medio senza investire troppo."
    ),
}


# ---------------------------------------------------------------------------
# 0. Pulizia di base dei dati
# ---------------------------------------------------------------------------
def pulisci_dati(df: pd.DataFrame) -> pd.DataFrame:
    """Pulizia di base dei dati prima del clustering.

    - elimina i clienti duplicati (stesso id_cliente) o senza codice;
    - converte le variabili numeriche in numeri (testo non valido diventa
      mancante);
    - considera mancanti i valori impossibili (negativi);
    - sostituisce i numeri mancanti con la mediana della colonna e la
      categoria mancante con la categoria più frequente.

    Su dati già puliti (come quelli del generatore) restituisce gli stessi dati.

    Parametri:
        df: clienti, con almeno id_cliente, variabili numeriche e categoria.

    Restituisce:
        Una copia pulita di df, con indice ripartito da 0.
    """
    df = df.dropna(subset=["id_cliente"]).drop_duplicates(subset="id_cliente")
    df = df.copy()
    for col in VARIABILI_NUMERICHE:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        negativi = df[col] < 0
        if negativi.any():  # assegnare NaN trasformerebbe in decimali anche gli interi
            df.loc[negativi, col] = np.nan
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    if df[VARIABILE_CATEGORICA].isna().any():
        piu_frequente = df[VARIABILE_CATEGORICA].mode().iloc[0]
        df[VARIABILE_CATEGORICA] = df[VARIABILE_CATEGORICA].fillna(piu_frequente)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 1. Preparazione delle variabili
# ---------------------------------------------------------------------------
def _numeriche_trasformate(valori: pd.DataFrame, usa_log: bool):
    """Applica (se richiesto) il logaritmo log(1 + x) alle variabili numeriche."""
    return np.log1p(valori) if usa_log else valori


def prepara_variabili(df: pd.DataFrame,
                      peso_categoria: float = PESO_CATEGORIA_PREDEFINITO,
                      usa_log: bool = True):
    """Trasforma i dati grezzi nella matrice numerica usata da K-means.

    - Variabili numeriche: (se usa_log) trasformate con log(1 + x), perché sono
      asimmetriche (pochi clienti con valori molto alti) e la differenza tra
      1 e 5 richieste conta più di quella tra 16 e 20; poi standardizzate
      (media 0, deviazione standard 1), così euro, giorni e numero di
      richieste pesano allo stesso modo.
    - Categoria: codifica one-hot (una colonna 0/1 per categoria),
      moltiplicata per peso_categoria (0 = categoria esclusa).

    Parametri:
        df: clienti già puliti.
        peso_categoria: peso delle colonne one-hot (0 le esclude).
        usa_log: se applicare la trasformazione logaritmica.

    Restituisce:
        (matrice X, nomi delle colonne di X).
    """
    scaler = StandardScaler()
    numeriche = scaler.fit_transform(
        _numeriche_trasformate(df[VARIABILI_NUMERICHE], usa_log))
    nomi = list(VARIABILI_NUMERICHE)

    if peso_categoria > 0:
        one_hot = pd.get_dummies(df[VARIABILE_CATEGORICA], prefix="cat",
                                 dtype=float)
        X = np.hstack([numeriche, one_hot.to_numpy() * peso_categoria])
        nomi += list(one_hot.columns)
    else:
        X = numeriche

    return X, nomi


# ---------------------------------------------------------------------------
# 2. Scelta del numero di gruppi K
# ---------------------------------------------------------------------------
def valuta_k(X: np.ndarray, k_min: int = K_MIN, k_max: int = K_MAX,
             seed: int = SEED) -> pd.DataFrame:
    """Prova K-means per ogni K da k_min a k_max.

    Parametri:
        X: matrice delle variabili preparate.
        k_min, k_max: intervallo di K da provare (estremi inclusi).
        seed: seme per i centri iniziali di K-means.

    Restituisce:
        DataFrame con una riga per K e le colonne:
        - k
        - inerzia: somma delle distanze al quadrato dai centroidi
          (metodo del gomito);
        - silhouette: quanto i gruppi sono compatti e separati (-1 .. 1).
    """
    risultati = []
    for k in range(k_min, k_max + 1):
        modello = KMeans(n_clusters=k, n_init=N_INIZIALIZZAZIONI,
                         random_state=seed).fit(X)
        risultati.append({
            "k": k,
            "inerzia": modello.inertia_,
            "silhouette": silhouette_score(X, modello.labels_),
        })
    return pd.DataFrame(risultati)


def stabilita_k(X: np.ndarray, k: int, n_prove: int = N_PROVE_STABILITA,
                seed: int = SEED) -> float:
    """Misura quanto è STABILE una soluzione con k gruppi.

    Idea: se i k gruppi esistono davvero nei dati, due analisi condotte su due
    metà diverse degli stessi clienti devono portare alle stesse conclusioni.

    Procedimento (ripetuto n_prove volte):
        1. i clienti vengono divisi a caso in due metà, A e B;
        2. K-means viene addestrato separatamente su A e su B;
        3. entrambi i modelli assegnano un gruppo a TUTTI i clienti;
        4. le due assegnazioni vengono confrontate con l'Adjusted Rand Index.

    Parametri:
        X: matrice delle variabili preparate.
        k: numero di gruppi da valutare.
        n_prove: quante divisioni a metà ripetere.
        seed: seme della scelta casuale delle metà.

    Restituisce:
        La media degli indici: 1 = le due metà danno sempre la stessa
        suddivisione, valori bassi = la suddivisione dipende dal campione.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    punteggi = []
    for i in range(n_prove):
        indici = rng.permutation(n)
        meta_a, meta_b = indici[:n // 2], indici[n // 2:]
        modello_a = KMeans(k, n_init=N_INIZIALIZZAZIONI,
                           random_state=i).fit(X[meta_a])
        modello_b = KMeans(k, n_init=N_INIZIALIZZAZIONI,
                           random_state=i).fit(X[meta_b])
        punteggi.append(adjusted_rand_score(modello_a.predict(X),
                                            modello_b.predict(X)))
    return float(np.mean(punteggi))


def valuta_k_stabilita(X: np.ndarray, k_min: int = K_MIN, k_max: int = K_MAX,
                       n_prove: int = N_PROVE_STABILITA,
                       seed: int = SEED) -> pd.DataFrame:
    """Calcola la stabilità (vedi `stabilita_k`) per ogni K da k_min a k_max.

    Restituisce:
        DataFrame con le colonne k e stabilita.
    """
    return pd.DataFrame([{"k": k, "stabilita": stabilita_k(X, k, n_prove, seed)}
                         for k in range(k_min, k_max + 1)])


def k_migliore(valutazione: pd.DataFrame, criterio: str = "silhouette") -> int:
    """Restituisce il K con il punteggio più alto secondo il criterio.

    Parametri:
        valutazione: tabella con le colonne k e silhouette (e stabilita se
            il criterio è "stabilita").
        criterio: "silhouette" oppure "stabilita".
    """
    colonna = "stabilita" if criterio == "stabilita" else "silhouette"
    return int(valutazione.loc[valutazione[colonna].idxmax(), "k"])


# ---------------------------------------------------------------------------
# 3. Addestramento di K-means
# ---------------------------------------------------------------------------
def esegui_kmeans(X: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    """Addestra K-means con k gruppi.

    Restituisce:
        Array con il numero del gruppo (0 .. k-1) assegnato a ogni cliente.
    """
    modello = KMeans(n_clusters=k, n_init=N_INIZIALIZZAZIONI, random_state=seed)
    return modello.fit_predict(X)


# ---------------------------------------------------------------------------
# 4. Descrizione dei segmenti
# ---------------------------------------------------------------------------
def profili_segmenti(df: pd.DataFrame, etichette: np.ndarray) -> pd.DataFrame:
    """Calcola il profilo medio di ogni gruppo.

    Parametri:
        df: clienti puliti.
        etichette: gruppo di ogni cliente (stessa lunghezza di df).

    Restituisce:
        DataFrame con una riga per gruppo: numero di clienti, medie delle
        variabili, categoria più frequente, quota sul totale (%) e valore
        stimato a 6 mesi.
    """
    dati = df.assign(cluster=etichette)
    profili = dati.groupby("cluster").agg(
        clienti=("id_cliente", "count"),
        frequenza=("frequenza", "mean"),
        spesa_media=("spesa_media", "mean"),
        giorni_ultima=("giorni_ultima", "mean"),
        categoria_principale=(VARIABILE_CATEGORICA,
                              lambda s: s.value_counts().index[0]),
    )
    profili["quota_%"] = 100 * profili["clienti"] / profili["clienti"].sum()
    # Valore stimato di un cliente nei 6 mesi = richieste x spesa media
    profili["valore_6_mesi"] = profili["frequenza"] * profili["spesa_media"]
    return profili.round(1)


def nomina_segmento(z: pd.Series) -> str:
    """Dà un nome leggibile a un gruppo guardando i suoi valori medi.

    Le soglie sono scelte a mano sui profili dei dati sintetici: su dati reali
    andrebbero riviste.

    Parametri:
        z: medie del gruppo espresse in punti z (quante deviazioni standard
            sopra o sotto la media di tutti i clienti), con indici
            frequenza, spesa_media e giorni_ultima.
    """
    if z["giorni_ultima"] > 0.8:
        return "A rischio di abbandono"
    if z["frequenza"] > 0.8 and z["spesa_media"] > 0.5:
        return "Fedeli alto valore"
    if z["frequenza"] < -0.5 and z["spesa_media"] < -0.5:
        return "Occasionali basso valore"
    if z["frequenza"] < -0.5 and z["giorni_ultima"] < -0.3:
        return "Nuovi clienti"
    return "Regolari"


def assegna_nomi(df: pd.DataFrame, profili: pd.DataFrame) -> dict:
    """Assegna un nome a ogni gruppo.

    Se due gruppi ricevono lo stesso nome, il secondo viene numerato
    (es. "Regolari (2)").

    Parametri:
        df: clienti puliti (servono media e deviazione standard globali).
        profili: risultato di `profili_segmenti`.

    Restituisce:
        Dizionario {numero del gruppo: nome del segmento}.
    """
    medie = df[VARIABILI_NUMERICHE].mean()
    dev = df[VARIABILI_NUMERICHE].std()

    nomi, contatore = {}, {}
    # Ordine stabile: dal gruppo di valore più alto al più basso
    for cluster in profili.sort_values("valore_6_mesi", ascending=False).index:
        z = (profili.loc[cluster, VARIABILI_NUMERICHE] - medie) / dev
        nome = nomina_segmento(z)
        contatore[nome] = contatore.get(nome, 0) + 1
        if contatore[nome] > 1:
            nome = f"{nome} ({contatore[nome]})"
        nomi[cluster] = nome
    return nomi


def azione_marketing(nome_segmento: str) -> str:
    """Restituisce l'azione di marketing del segmento ("" se non prevista).

    Il numero tra parentesi dei segmenti doppi, es. "Regolari (2)", si ignora.
    """
    nome_base = nome_segmento.split(" (")[0]
    return AZIONI_MARKETING.get(nome_base, "")


# ---------------------------------------------------------------------------
# 5. Proiezione PCA per il grafico
# ---------------------------------------------------------------------------
def proiezione_pca(X: np.ndarray, seed: int = SEED):
    """Riduce i dati a 2 dimensioni (solo per disegnarli).

    Restituisce:
        (coordinate, varianza spiegata da ciascun asse).
    """
    pca = PCA(n_components=2, random_state=seed)
    coordinate = pca.fit_transform(X)
    return coordinate, pca.explained_variance_ratio_


# ---------------------------------------------------------------------------
# Pipeline completa
# ---------------------------------------------------------------------------
def segmenta(df: pd.DataFrame, k: int | None = None,
             peso_categoria: float = PESO_CATEGORIA_PREDEFINITO,
             seed: int = SEED, usa_log: bool = True,
             criterio: str = "silhouette") -> dict:
    """Esegue tutti i passi della segmentazione.

    Parametri:
        df: clienti (anche non puliti: la pulizia è il primo passo).
        k: numero di segmenti; se None viene scelto in automatico.
        peso_categoria: peso della categoria preferita (vedi `prepara_variabili`).
        seed: seme per tutti i passaggi casuali.
        usa_log: se applicare la trasformazione logaritmica.
        criterio: come scegliere K quando k non è indicato, "silhouette"
            (predefinito) oppure "stabilita".

    Restituisce:
        Dizionario con le chiavi:
        - clienti: i dati puliti con cluster, segmento e coordinate PCA;
        - profili: profilo medio di ogni segmento, ordinato per valore;
        - valutazione_k: inerzia, silhouette (e stabilità) per ogni K;
        - k: il K usato;
        - silhouette: silhouette score della soluzione finale;
        - varianza_pca: varianza spiegata dai due assi del grafico;
        - colonne: nomi delle colonne della matrice X.
    """
    df = pulisci_dati(df)
    X, nomi_colonne = prepara_variabili(df, peso_categoria, usa_log)
    valutazione = valuta_k(X, seed=seed)
    if criterio == "stabilita":
        valutazione = valutazione.merge(valuta_k_stabilita(X, seed=seed), on="k")
    k_scelto = k if k else k_migliore(valutazione, criterio)

    etichette = esegui_kmeans(X, k_scelto, seed)
    profili = profili_segmenti(df, etichette)
    nomi = assegna_nomi(df, profili)
    profili.insert(0, "segmento", profili.index.map(nomi))
    profili["azione_marketing"] = profili["segmento"].map(azione_marketing)

    coordinate, varianza = proiezione_pca(X, seed)
    clienti = df.copy()
    clienti["cluster"] = etichette
    clienti["segmento"] = clienti["cluster"].map(nomi)
    clienti["pca_1"], clienti["pca_2"] = coordinate[:, 0], coordinate[:, 1]

    return {
        "clienti": clienti,
        "profili": profili.sort_values("valore_6_mesi", ascending=False),
        "valutazione_k": valutazione,
        "k": k_scelto,
        "silhouette": silhouette_score(X, etichette),
        "varianza_pca": varianza,
        "colonne": nomi_colonne,
    }


# ---------------------------------------------------------------------------
# Letture aggiuntive dei segmenti: zona, anzianità, scenari di riattivazione
# ---------------------------------------------------------------------------
FASCE_ANZIANITA = [-1, 90, 180, 365, float("inf")]
NOMI_FASCE = ["0-90 giorni", "91-180 giorni", "181-365 giorni", "oltre 365 giorni"]
TASSI_RIATTIVAZIONE = (0.05, 0.10, 0.15, 0.20)
SEGMENTO_A_RISCHIO = "A rischio di abbandono"


def fascia_anzianita(df: pd.DataFrame) -> pd.Series:
    """Divide i clienti in fasce di anzianità (giorni dall'iscrizione).

    L'anzianità è misurata rispetto alla data di iscrizione più recente
    presente nei dati. Le fasce sono 0-90, 91-180, 181-365 e oltre 365 giorni.
    """
    iscrizione = pd.to_datetime(df["data_iscrizione"])
    giorni = (iscrizione.max() - iscrizione).dt.days
    return pd.cut(giorni, FASCE_ANZIANITA, labels=NOMI_FASCE)


def associazione_segmenti(df: pd.DataFrame, colonna: str):
    """Tabella di contingenza segmento x colonna e test chi-quadro.

    Parametri:
        df: clienti con la colonna 'segmento'.
        colonna: una colonna di df, oppure 'anzianita' (fasce di iscrizione).

    Restituisce:
        (tabella, chi2, p_value, gradi_di_liberta, frequenza_attesa_minima);
        None se la tabella è troppo piccola per il test.
    """
    valori = fascia_anzianita(df) if colonna == "anzianita" else df[colonna]
    tabella = pd.crosstab(df["segmento"], valori)
    if tabella.shape[0] < 2 or tabella.shape[1] < 2:
        return None
    chi2, p, gdl, attese = chi2_contingency(tabella)
    return tabella, chi2, p, gdl, attese.min()


def scenari_riattivazione(clienti: pd.DataFrame,
                          tassi=TASSI_RIATTIVAZIONE) -> pd.DataFrame:
    """Valore recuperabile se una quota dei clienti a rischio torna attiva.

    I tassi sono ipotesi, non misure. I clienti recuperati sono il numero
    intero per difetto di (clienti a rischio x tasso); il valore è il loro
    numero per l'importo totale medio dei clienti a rischio.
    """
    a_rischio = clienti[clienti["segmento"] == SEGMENTO_A_RISCHIO]
    n, importo = len(a_rischio), a_rischio["importo_totale"].mean()
    righe = [{"tasso_%": round(100 * t), "clienti_recuperati": int(n * t),
              "valore_recuperato": int(n * t) * importo} for t in tassi]
    return pd.DataFrame(righe)


# ---------------------------------------------------------------------------
# Assegnazione di nuovi clienti a un segmento
# ---------------------------------------------------------------------------
def assegna_nuovi_clienti(df: pd.DataFrame, ris: dict, nuovi: pd.DataFrame,
                          peso_categoria: float = PESO_CATEGORIA_PREDEFINITO,
                          usa_log: bool = True, seed: int = SEED) -> pd.DataFrame:
    """Assegna a un segmento i nuovi clienti, senza rifare la segmentazione.

    Il modello viene ricostruito con gli stessi parametri usati da `segmenta`
    sui clienti esistenti (K = ris["k"]); ai nuovi clienti si applicano le
    stesse trasformazioni (logaritmo, standardizzazione con media e deviazione
    standard dei clienti esistenti, one-hot) e poi si cerca il centro più
    vicino.

    Parametri:
        df: clienti esistenti, gli stessi passati a `segmenta`.
        ris: risultato di `segmenta` su df.
        nuovi: nuovi clienti, con le variabili numeriche e la categoria.
        peso_categoria, usa_log, seed: gli stessi usati in `segmenta`.

    Restituisce:
        Una copia di `nuovi` con le colonne segmento e azione_marketing.
    """
    df = pulisci_dati(df)  # gli stessi clienti su cui lavora segmenta()
    valori = df[VARIABILI_NUMERICHE]
    scaler = StandardScaler().fit(_numeriche_trasformate(valori, usa_log))
    nuovi_num = nuovi[VARIABILI_NUMERICHE]
    parti_nuovi = [scaler.transform(_numeriche_trasformate(nuovi_num, usa_log))]
    parti_esistenti = [scaler.transform(_numeriche_trasformate(valori, usa_log))]
    if peso_categoria > 0:
        categorie = sorted(df[VARIABILE_CATEGORICA].unique())
        for dati, parti in ((nuovi, parti_nuovi), (df, parti_esistenti)):
            one_hot = np.array([[float(c == cat) for cat in categorie]
                                for c in dati[VARIABILE_CATEGORICA]])
            parti.append(one_hot * peso_categoria)
    X_nuovi, X_esistenti = np.hstack(parti_nuovi), np.hstack(parti_esistenti)

    modello = KMeans(n_clusters=ris["k"], n_init=N_INIZIALIZZAZIONI,
                     random_state=seed)
    etichette = modello.fit_predict(X_esistenti)
    nomi = (ris["clienti"].assign(_c=etichette).groupby("_c")["segmento"]
            .first())
    assegnati = modello.predict(X_nuovi)

    risultato = nuovi.copy()
    risultato["segmento"] = [nomi[c] for c in assegnati]
    risultato["azione_marketing"] = risultato["segmento"].map(azione_marketing)
    return risultato


# ---------------------------------------------------------------------------
# 6. Validazione sui profili nascosti
# ---------------------------------------------------------------------------
def confronta_con_profili_nascosti(clienti: pd.DataFrame,
                                   profili_nascosti: pd.DataFrame):
    """Confronta i segmenti trovati con i profili usati per generare i dati.

    Parametri:
        clienti: risultato di `segmenta` (chiave "clienti").
        profili_nascosti: tabella con id_cliente e profilo_nascosto.

    Restituisce:
        (Adjusted Rand Index, tabella incrociata segmento x profilo).
        ARI = 1 coincidenza perfetta, 0 = come un raggruppamento casuale.
    """
    unione = clienti.merge(profili_nascosti, on="id_cliente")
    ari = adjusted_rand_score(unione["profilo_nascosto"], unione["cluster"])
    tabella = pd.crosstab(unione["segmento"], unione["profilo_nascosto"])
    return ari, tabella


# ---------------------------------------------------------------------------
# Analisi critica del metodo
# ---------------------------------------------------------------------------
def confronto_preprocessing(df: pd.DataFrame,
                            profili_nascosti: pd.DataFrame | None = None,
                            peso_categoria: float = PESO_CATEGORIA_PREDEFINITO
                            ) -> pd.DataFrame:
    """Confronta la segmentazione con e senza trasformazione logaritmica.

    Parametri:
        df: clienti.
        profili_nascosti: se indicati, aggiunge la colonna ari.
        peso_categoria: peso della categoria preferita.

    Restituisce:
        DataFrame con una riga per variante: K scelto in automatico,
        silhouette ed eventualmente Adjusted Rand Index.
    """
    righe = []
    for etichetta, usa_log in [("Solo standardizzazione", False),
                               ("Logaritmo + standardizzazione", True)]:
        ris = segmenta(df, None, peso_categoria, usa_log=usa_log)
        riga = {"preprocessing": etichetta, "k_scelto": ris["k"],
                "silhouette": ris["silhouette"]}
        if profili_nascosti is not None:
            riga["ari"], _ = confronta_con_profili_nascosti(
                ris["clienti"], profili_nascosti)
        righe.append(riga)
    return pd.DataFrame(righe)


def analisi_robustezza(livelli=(1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0),
                       n_clienti: int = 500, semi=(42, 1, 7, 2026, 99),
                       k_atteso: int = K_ATTESO,
                       con_stabilita: bool = False) -> pd.DataFrame:
    """Misura fino a che punto il metodo regge quando i gruppi sono meno netti.

    Per ogni livello di sovrapposizione genera più dataset (uno per seed) e
    ne riporta le medie.

    Parametri:
        livelli: livelli di sovrapposizione dei profili (1.0 = predefinito).
        n_clienti: clienti per dataset.
        semi: un seed per dataset.
        k_atteso: numero di gruppi realmente presenti nei dati.
        con_stabilita: se True confronta anche il criterio della stabilità
            (molto più lento).

    Restituisce:
        DataFrame con una riga per livello e le colonne:
        - k_corretto_%: quante volte il silhouette sceglie il K atteso;
        - silhouette: qualità dei gruppi con il K scelto in automatico;
        - ari_k_auto: accordo con i profili nascosti, K automatico;
        - ari_k_atteso: accordo con i profili nascosti, K fissato a k_atteso;
        - (con la stabilità) le colonne equivalenti per quel criterio.
    """
    righe = []
    for livello in livelli:
        parziali = []
        for seed in semi:
            completi = genera_clienti(n_clienti, seed, sovrapposizione=livello)
            df = completi.drop(columns="profilo_nascosto")
            nascosti = completi[["id_cliente", "profilo_nascosto"]]

            auto = segmenta(df)
            fisso = segmenta(df, k_atteso)
            riga = {
                "k_scelto": auto["k"],
                "silhouette": auto["silhouette"],
                "ari_k_auto": confronta_con_profili_nascosti(
                    auto["clienti"], nascosti)[0],
                "ari_k_atteso": confronta_con_profili_nascosti(
                    fisso["clienti"], nascosti)[0],
            }
            if con_stabilita:
                stab = segmenta(df, None, criterio="stabilita")
                riga["k_stabilita"] = stab["k"]
                riga["ari_k_stabilita"] = confronta_con_profili_nascosti(
                    stab["clienti"], nascosti)[0]
            parziali.append(riga)
        p = pd.DataFrame(parziali)
        riga = {
            "sovrapposizione": livello,
            "k_corretto_%": 100 * (p["k_scelto"] == k_atteso).mean(),
            "k_scelti": ", ".join(str(v) for v in p["k_scelto"]),
            "silhouette": p["silhouette"].mean(),
            "ari_k_auto": p["ari_k_auto"].mean(),
            "ari_k_atteso": p["ari_k_atteso"].mean(),
        }
        if con_stabilita:
            riga["k_corretto_stab_%"] = 100 * (p["k_stabilita"] == k_atteso).mean()
            riga["k_scelti_stab"] = ", ".join(str(v) for v in p["k_stabilita"])
            riga["ari_k_stabilita"] = p["ari_k_stabilita"].mean()
        righe.append(riga)
    return pd.DataFrame(righe)


def main() -> None:
    """Interfaccia da terminale: segmenta dati_clienti.csv e salva i risultati."""
    parser = argparse.ArgumentParser(description="Segmentazione K-means.")
    parser.add_argument("--k", type=int, default=None,
                        help="numero di segmenti (default: scelto col silhouette)")
    parser.add_argument("--peso-categoria", type=float,
                        default=PESO_CATEGORIA_PREDEFINITO)
    parser.add_argument("--robustezza", action="store_true",
                        help="esegue l'analisi critica (confronto del "
                             "preprocessing e test di robustezza) ed esce")
    args = parser.parse_args()

    pd.set_option("display.width", 140)
    df = pd.read_csv("dati_clienti.csv")

    if args.robustezza:
        nascosti = pd.read_csv("dati_clienti_profili_nascosti.csv")
        print("Confronto del preprocessing:")
        print(confronto_preprocessing(df, nascosti).round(3).to_string(index=False))
        print("\nTest di robustezza (media su 5 seed):")
        print(analisi_robustezza(con_stabilita=True).round(3).to_string(index=False))
        return

    ris = segmenta(df, args.k, args.peso_categoria)

    print("Valutazione dei valori di K:")
    print(ris["valutazione_k"].round(3).to_string(index=False))
    print(f"\nK scelto: {ris['k']}  |  silhouette: {ris['silhouette']:.3f}")
    print("\nProfili dei segmenti:")
    print(ris["profili"].drop(columns="azione_marketing").to_string())

    for colonna in ("zona", "anzianita"):
        ass = associazione_segmenti(ris["clienti"], colonna)
        if ass is not None:
            print(f"\nSegmento x {colonna}:")
            print(ass[0].to_string())
            print(f"chi2 = {ass[1]:.2f}, gdl = {ass[3]}, p = {ass[2]:.3g}, "
                  f"frequenza attesa minima = {ass[4]:.2f}")
    print("\nScenari di riattivazione dei clienti a rischio (ipotesi):")
    print(scenari_riattivazione(ris["clienti"]).round(0).to_string(index=False))

    try:
        nascosti = pd.read_csv("dati_clienti_profili_nascosti.csv")
    except FileNotFoundError:
        nascosti = None  # senza i profili nascosti si salta solo la validazione
    if nascosti is not None:
        ari, tabella = confronta_con_profili_nascosti(ris["clienti"], nascosti)
        print(f"\nValidazione - Adjusted Rand Index: {ari:.3f}")
        print(tabella.to_string())

    ris["clienti"].drop(columns=["pca_1", "pca_2"]).to_csv(
        "risultati_segmentazione.csv", index=False)
    print("\nSalvato: risultati_segmentazione.csv")


if __name__ == "__main__":
    main()
