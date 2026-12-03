# Segmentazione automatica della clientela

Prototipo di **clustering non supervisionato (K-means)** che individua in automatico
gruppi di clienti con comportamenti simili in un'azienda digitale di servizi on-demand,
e ne presenta i risultati in una **dashboard interattiva**.

Project work PW 28 – Laurea Triennale in Informatica per le aziende digitali (L-31),
Università Telematica Pegaso, A.A. 2026/2027.

## Cosa fa

1. **Genera dati sintetici** di 500 clienti (nessun dato personale) con le variabili
   della traccia: zona, data di iscrizione, frequenza delle richieste, spesa media,
   importo totale, giorni dall'ultima richiesta e categoria di servizio preferita.
2. **Prepara le variabili**: trasformazione logaritmica e standardizzazione delle
   variabili numeriche, codifica one-hot della categoria.
3. **Sceglie il numero di gruppi K** confrontando tre criteri: metodo del gomito, silhouette score
   e stabilità della soluzione per ricampionamento.
4. **Segmenta i clienti con K-means**, dà a ogni gruppo un nome leggibile e propone
   un'azione di marketing.
5. **Mostra i risultati** in una dashboard Streamlit con filtri per zona, periodo di
   iscrizione e categoria, con uno scatter su due caratteristiche a scelta e con una scheda per assegnare un nuovo cliente (da modulo o
   da file CSV) a un segmento; un grafico a barre impilate legge i segmenti per zona
   e per anzianità, con test chi-quadro. Verifica la qualità della
   segmentazione sui profili usati per generare i dati (Adjusted Rand Index).
6. **Mette alla prova il metodo**: confronto con e senza trasformazione logaritmica,
   test di robustezza su dati con gruppi sempre meno netti e confronto fra i due
   criteri automatici di scelta di K.

## Avvio rapido (circa 5 minuti)

Dashboard online: <https://segmentazione-clientela-pw28.streamlit.app/>

Per eseguirla sul proprio computer serve Python 3.10 o successivo. Da terminale,
nella cartella del progetto:

```bash
python3 -m venv .venv            # ambiente isolato (una volta sola)
source .venv/bin/activate        # su Windows: .venv\Scripts\activate
pip install -r requirements.txt  # librerie (una volta sola)

streamlit run app.py             # apre la dashboard nel browser
```

Per le volte successive bastano `source .venv/bin/activate` e `streamlit run app.py`.

## Rigenerare dati e risultati

Senza dashboard, dalla stessa cartella e con l'ambiente attivo:

```bash
python3 genera_dati.py               # crea dati_clienti.csv e dati_clienti_profili_nascosti.csv
python3 clustering.py                # stampa i risultati e crea risultati_segmentazione.csv
python3 clustering.py --k 4          # come sopra, con K fissato a 4
python3 clustering.py --robustezza   # analisi critica (circa 40 secondi)
```

Con le impostazioni predefinite (500 clienti, seed 42) i tre file CSV risultano
identici a quelli presenti nella repository. Dalla dashboard lo stesso test con il
criterio della stabilità richiede qualche minuto.

## File del progetto

| File | Contenuto |
|---|---|
| `genera_dati.py` | Generatore di dati sintetici riproducibili (seed 42) |
| `clustering.py` | Pipeline di segmentazione: pulizia, preparazione, scelta di K, K-means, profili, nuovi clienti, validazione, lettura dei segmenti per zona e anzianità (chi-quadro), scenari di riattivazione |
| `app.py` | Dashboard interattiva Streamlit (sette schede) |
| `dati_clienti.csv` | Dataset generato (500 clienti) |
| `dati_clienti_profili_nascosti.csv` | Profili usati nella generazione, solo per la validazione |
| `risultati_segmentazione.csv` | Segmento assegnato a ogni cliente |
| `requirements.txt` | Librerie Python necessarie (pandas, NumPy, scikit-learn, SciPy, Streamlit, Plotly) |

## Riproducibilità

Tutti i passaggi casuali usano un seed fisso (42): eseguendo di nuovo il codice si
ottengono gli stessi dati e gli stessi segmenti. Nella dashboard si possono cambiare
seed e numero di clienti per verificare la stabilità dei risultati.

## Risultati con le impostazioni predefinite

- K scelto: **5**, indicato in modo concorde dai tre criteri (gomito, silhouette 0,421,
  stabilità 0,994)
- Segmenti: Fedeli alto valore, Regolari, A rischio di abbandono, Nuovi clienti,
  Occasionali basso valore
- Adjusted Rand Index rispetto ai profili nascosti: **0,93**

## Limiti noti

I dati sono sintetici e nascono da profili ben distinti: il risultato qui sopra
rappresenta quindi un caso favorevole. Il test di robustezza (media su 5 seed) mostra
quanto rapidamente la qualità cala quando i profili si sovrappongono:

| Sovrapposizione | K = 5 trovato (silhouette) | K = 5 trovato (stabilità) | ARI (silhouette) | ARI (stabilità) | ARI (K = 5 fissato) |
|---|---|---|---|---|---|
| 1,00 (predefinito) | 100 % | 100 % | 0,95 | 0,95 | 0,95 |
| 1,25 | 20 % | 80 % | 0,58 | 0,81 | 0,82 |
| 1,50 | 0 % | 80 % | 0,47 | 0,64 | 0,68 |
| 1,75 | 0 % | 0 % | 0,37 | 0,43 | 0,53 |
| 2,00 | 0 % | 0 % | 0,23 | 0,35 | 0,38 |
| 3,00 | 0 % | 0 % | 0,14 | 0,13 | 0,19 |

Il criterio della stabilità regge circa il doppio: individua i cinque gruppi reali fino a
una variabilità aumentata del 50 %, dove il silhouette ha già smesso di funzionare. Oltre
quella soglia nessun criterio recupera i profili originari, ma fino a una variabilità
doppia la stabilità continua a dare risposte in gran parte concordi tra loro (quasi sempre
quattro gruppi), mentre il silhouette ne dà di erratiche (due, quattro o sei gruppi sugli
stessi dati). Con variabilità 2,5 e 3 anche la stabilità diventa erratica.

Senza trasformazione logaritmica, sui dati predefiniti il silhouette sceglie K = 2
(ARI 0,23) pur avendo un valore più alto (0,44): un silhouette elevato non garantisce
da solo una segmentazione utile.

## Strumenti e uso dell'intelligenza artificiale

Python, pandas, NumPy, SciPy, scikit-learn, Streamlit, Plotly.

Il progetto è stato sviluppato con il supporto di un assistente di intelligenza
artificiale (Claude, Anthropic), che ha contribuito alla scrittura e alla revisione del
codice. Impostazione, scelte metodologiche e interpretazione dei risultati sono
descritte e motivate nell'elaborato, come dichiarato nella dichiarazione di autenticità.
