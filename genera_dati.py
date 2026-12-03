"""Generatore di dati sintetici per il project work PW 28.

Genera un dataset SINTETICO e RIPRODUCIBILE di clienti di un'azienda digitale
di servizi on-demand (segmentazione automatica della clientela).

Nessun dato personale: ogni cliente ha solo un codice anonimo (es. C0001).

Le variabili richieste dalla traccia:
    - zona                 zona di residenza (area geografica, non un indirizzo)
    - data_iscrizione      data di iscrizione al servizio
    - frequenza            numero di richieste negli ultimi 6 mesi
    - spesa_media          importo medio speso per richiesta (euro)
    - importo_totale       importo totale speso nel periodo (frequenza x spesa media)
    - giorni_ultima        giorni trascorsi dall'ultima richiesta (recency)
    - categoria_preferita  categoria di servizio usata più spesso

Il clustering usa solo frequenza, spesa media, giorni dall'ultima richiesta e
categoria. Zona e data di iscrizione servono ai filtri della dashboard.

Per rendere i dati realistici, ogni cliente viene generato a partire da un
"profilo nascosto" (es. cliente fedele, cliente a rischio...). Il profilo NON
viene usato dal clustering: serve solo, alla fine, per verificare se
l'algoritmo ha ritrovato gruppi sensati (vedi clustering.py).

Uso da terminale:
    python genera_dati.py                 # 500 clienti, seed 42
    python genera_dati.py --n 1000 --seed 7
"""

import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd

# Con lo stesso seed si ottengono sempre gli stessi dati
SEED_PREDEFINITO = 42
N_CLIENTI_PREDEFINITO = 500

# "Oggi" fissato a mano: così le date di iscrizione non dipendono dal giorno in
# cui si esegue il programma (stesso seed = stesse date).
DATA_RIFERIMENTO = date(2026, 6, 30)

ZONE = ["Nord-Ovest", "Nord-Est", "Centro", "Sud", "Isole"]
QUOTE_ZONE = [0.28, 0.20, 0.24, 0.20, 0.08]

CATEGORIE = [
    "Pulizie domestiche",
    "Consegne a domicilio",
    "Assistenza tecnica",
    "Benessere e cura persona",
]

# Profili nascosti: quota sul totale e parametri delle distribuzioni.
#   freq      = (media, deviazione standard)  richieste in 6 mesi
#   spesa     = (media, deviazione standard)  euro per richiesta
#   giorni    = (minimo, massimo)             giorni dall'ultima richiesta
#   categorie = probabilità di ciascuna categoria (stesso ordine di CATEGORIE)
PROFILI = {
    "Fedeli alto valore": {
        "quota": 0.18,
        "freq": (16, 3),
        "spesa": (85, 15),
        "giorni": (1, 15),
        "categorie": [0.40, 0.15, 0.15, 0.30],
    },
    "Regolari": {
        "quota": 0.30,
        "freq": (8, 2),
        "spesa": (42, 8),
        "giorni": (5, 35),
        "categorie": [0.25, 0.35, 0.20, 0.20],
    },
    "Nuovi clienti": {
        "quota": 0.15,
        "freq": (2, 1),
        "spesa": (45, 12),
        "giorni": (1, 20),
        "categorie": [0.25, 0.30, 0.25, 0.20],
    },
    "A rischio di abbandono": {
        "quota": 0.20,
        "freq": (7, 2),
        "spesa": (50, 12),
        "giorni": (70, 170),
        "categorie": [0.20, 0.25, 0.35, 0.20],
    },
    "Occasionali basso valore": {
        "quota": 0.17,
        "freq": (2, 1),
        "spesa": (18, 5),
        "giorni": (35, 130),
        "categorie": [0.10, 0.60, 0.20, 0.10],
    },
}


def genera_clienti(n_clienti: int = N_CLIENTI_PREDEFINITO,
                   seed: int = SEED_PREDEFINITO,
                   sovrapposizione: float = 1.0) -> pd.DataFrame:
    """Genera clienti sintetici a partire dai profili nascosti.

    Parametri:
        n_clienti: numero di clienti da generare.
        seed: seme del generatore casuale (stesso seed = stessi dati).
        sovrapposizione: moltiplica la variabilità interna di ogni profilo.
            1.0 = dati predefiniti; valori più alti rendono i profili sempre
            più mescolati tra loro (usato nel test di robustezza).

    Restituisce:
        DataFrame con una riga per cliente. La colonna 'profilo_nascosto' serve
        solo alla validazione finale: il clustering non la usa.
    """
    rng = np.random.default_rng(seed)

    nomi_profili = list(PROFILI.keys())
    quote = np.array([PROFILI[p]["quota"] for p in nomi_profili])
    quote = quote / quote.sum()

    # Ogni cliente riceve un profilo estratto secondo le quote
    profili = rng.choice(nomi_profili, size=n_clienti, p=quote)

    # Zona e data di iscrizione usano un generatore separato: così le variabili
    # usate dal clustering non cambiano se si modificano questi due campi.
    rng_extra = np.random.default_rng(seed + 1000)

    righe = []
    for i, profilo in enumerate(profili, start=1):
        par = PROFILI[profilo]

        media_f, dev_f = par["freq"]
        frequenza = int(round(rng.normal(media_f, dev_f * sovrapposizione)))
        frequenza = max(1, min(frequenza, 30))  # almeno 1 richiesta, al massimo 30

        media_s, dev_s = par["spesa"]
        spesa_media = rng.normal(media_s, dev_s * sovrapposizione)
        spesa_media = round(float(np.clip(spesa_media, 8, 200)), 2)

        # L'intervallo dei giorni si allarga attorno al proprio centro
        g_min, g_max = par["giorni"]
        centro, semi = (g_min + g_max) / 2, (g_max - g_min) / 2
        g_min = max(1, int(round(centro - semi * sovrapposizione)))
        g_max = min(180, int(round(centro + semi * sovrapposizione)))
        giorni_ultima = int(rng.integers(g_min, g_max + 1))

        categoria = rng.choice(CATEGORIE, p=par["categorie"])

        # Un cliente non può aver fatto l'ultima richiesta prima di iscriversi:
        # l'iscrizione è almeno giorni_ultima giorni fa. I clienti nuovi si sono
        # iscritti da poco, gli altri anche un anno e mezzo prima.
        if profilo == "Nuovi clienti":
            anzianita = giorni_ultima + int(rng_extra.integers(0, 61))
        else:
            anzianita = giorni_ultima + int(rng_extra.integers(30, 541))
        data_iscrizione = DATA_RIFERIMENTO - timedelta(days=anzianita)
        zona = str(rng_extra.choice(ZONE, p=QUOTE_ZONE))

        righe.append({
            "id_cliente": f"C{i:04d}",
            "zona": zona,
            "data_iscrizione": data_iscrizione.isoformat(),
            "frequenza": frequenza,
            "spesa_media": spesa_media,
            "importo_totale": round(frequenza * spesa_media, 2),
            "giorni_ultima": giorni_ultima,
            "categoria_preferita": categoria,
            "profilo_nascosto": profilo,
        })

    return pd.DataFrame(righe)


def main() -> None:
    """Interfaccia da terminale: genera i dati e scrive i due file CSV."""
    parser = argparse.ArgumentParser(description="Genera clienti sintetici.")
    parser.add_argument("--n", type=int, default=N_CLIENTI_PREDEFINITO,
                        help="numero di clienti (default 500)")
    parser.add_argument("--seed", type=int, default=SEED_PREDEFINITO,
                        help="seed per la riproducibilità (default 42)")
    args = parser.parse_args()

    df = genera_clienti(args.n, args.seed)

    # File principale: le variabili della traccia (+ codice anonimo)
    df.drop(columns="profilo_nascosto").to_csv("dati_clienti.csv", index=False)
    # File separato con i profili nascosti, usato solo per la validazione
    df[["id_cliente", "profilo_nascosto"]].to_csv(
        "dati_clienti_profili_nascosti.csv", index=False)

    print(f"Generati {len(df)} clienti (seed {args.seed}).")
    print("Salvati: dati_clienti.csv, dati_clienti_profili_nascosti.csv")
    print()
    colonne = ["frequenza", "spesa_media", "importo_totale", "giorni_ultima"]
    print(df[colonne].describe().round(1))


if __name__ == "__main__":
    main()
