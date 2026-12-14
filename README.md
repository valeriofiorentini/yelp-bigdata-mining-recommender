# Yelp AI Suite & Recommender System 🍕📊

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Polars](https://img.shields.io/badge/Polars-Blazing%20Fast-FFD43B?style=for-the-badge&logo=polars&logoColor=black)](https://pola.rs/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

Un'architettura completa di Data Science e Machine Learning applicata all'enorme **Yelp Academic Dataset** (oltre 150.000 attività commerciali e 4 milioni di recensioni). 
Il progetto dimostra come gestire in modo ottimale il dataset esteso sfruttando **Polars** per l'ingestion e l'aggregazione, e librerie classiche (Scikit-Learn, TensorFlow, NetworkX) per algoritmi complessi di NLP, Network Analysis e Sistemi di Raccomandazione.



---

## 🏆 Risultati e Performance

Il progetto ha raggiunto risultati di eccellenza sia per quanto riguarda l'NLP che i Sistemi di Raccomandazione:
- **Sentiment Analysis**: Il modello di classificazione raggiunge un **F1-score di 0.97** con un'area sotto la curva (AUC) pari a **0.986**.
- **Recommender System**: Il modello di Deep Learning ottiene un errore medio (MAE) di sole **0.73 stelle** (RMSE **0.92**).
- **Trade-off Latenza-Accuratezza**: La pipeline offre un motore flessibile che bilancia modelli in tempo reale (KNN, con latenza di ~**50 ms**) e modelli più complessi ma più precisi (Deep Learning, latenza ~**396 ms**).

---

## 🌟 Architettura e Moduli della Pipeline

L'analisi è suddivisa in 5 Jupyter Notebooks riproducibili e sequenziali, in `notebooks/`. La dashboard Streamlit legge i file che producono.

```text
├── app.py                  # Avvio della dashboard: uv run streamlit run app.py
├── dashboard/              # Codice della dashboard, diviso in file piccoli
│   ├── app_state.py        # Dati, modelli e filtri che ogni scheda riceve
│   ├── selection_filters.py  # Applica i filtri e restituisce i locali selezionati
│   ├── constants.py        # Valori fissi: topic LDA, recensioni di esempio, soglie
│   ├── loading/            # Lettura dei file: percorsi, catalogo, modelli, dati dei recommender
│   ├── ml/                 # Classificatore di sentiment e calcoli di SVD e Keras in NumPy
│   ├── ui/                 # Barra laterale, intestazione, componenti, colori, mappa Leaflet, CSS
│   ├── tabs/               # Una scheda per file: analisi, mappa, sentiment, benchmark
│   │   └── raccomandazioni/  # Scelta del locale, KNN, SVD, Neural CF (Keras) e profilo utente
│   └── assets/             # Logo, pagina della mappa e Leaflet
├── notebooks/
│   ├── Yelp_01_Ingestion_Preprocessing.ipynb        # Filtraggio, pulizia e conversione in Parquet con Polars
│   ├── Yelp_02_EDA_Geospatial_Networks.ipynb        # Analisi spaziali GIS (Folium) e grafi di interazione (NetworkX)
│   ├── Yelp_03_NLP_Sentiment_TopicModeling.ipynb    # Sentiment Analysis e Topic Modeling (LDA) sulle recensioni
│   ├── Yelp_04_Recommender_Systems.ipynb            # KNN content-based, Collaborative Filtering (SVD) e Deep Learning
│   └── Yelp_05_Pipeline_Integration_Benchmark.ipynb # Benchmark delle metriche e Report di Business Intelligence
├── scripts_test/           # Ricostruzione dei file per la dashboard e tempi della rete
├── data/                   # Parquet prodotti dai notebook e dagli script (non in git)
├── models/                 # Modelli .joblib e .keras, metriche .json, topic LDA (solo il .keras è in git)
└── docs/                   # Relazione e slide (docx, pptx, pdf) e immagini del README
```

### ✨ Novità: Motore Polars Integrato
L'intera pipeline è stata recentemente convertita da Pandas a **Polars**, permettendo:
- Caricamenti quasi istantanei da file Parquet.
- Utilizzo ottimizzato della RAM per le operazioni di `group_by` e `filter` su milioni di righe.
- Zero crash della memoria (Out-Of-Memory) durante la manipolazione del massiccio database delle recensioni.

---

## 📊 Analisi ed Esplorazione nei Notebook

Nel corso dei notebook vengono prodotte diverse visualizzazioni avanzate. Ecco alcuni esempi chiave (salva i tuoi grafici in `docs/assets/` con questi nomi per visualizzarli qui):

> 🕸️ **Grafo di Rete Bipartita (NetworkX - Louvain Modularity)**
> ![Network Graph](docs/assets/network_graph.png)

> ☁️ **WordCloud dei Topic e Sentiment Analysis**
> ![WordCloud](docs/assets/wordcloud.png)

---

## 💻 Streamlit Web Dashboard

Oltre all'analisi nei notebook, il progetto include un'applicazione **Streamlit** interattiva (Yelp AI Suite) per esplorare visualmente i risultati: mappe GIS dei ristoranti, report del Sentiment delle recensioni, grafi di rete e suggerimenti del Recommender System.

### Avviare l'App
```bash
uv run streamlit run app.py
```

La dashboard cerca i dati in `data/` (`yelp_businesses.parquet`) e i modelli e le metriche in `models/`, cioè i file che i notebook salvano su Drive in `yelp_data`.

Per le raccomandazioni live con i modelli SVD e Keras del Notebook 04 serve anche `data/yelp_cf_ratings.parquet`, che ricostruisce gli indici di utenti e locali (il notebook non li salva). Si crea una volta sola da `yelp_reviews.parquet`, e lo script verifica che RMSE, MAE e varianza spiegata coincidano con quelli del notebook:
```bash
uv run python -m scripts_test.build_cf_ratings /percorso/yelp_reviews.parquet
```

Per vedere nome, fan, amici e anzianità degli utenti (oltre alla nicchia, calcolata dalle loro recensioni) serve `data/yelp_cf_users.parquet`, estratto da `yelp_users.parquet` del Notebook 01:
```bash
uv run python -m scripts_test.build_cf_users /percorso/yelp_users.parquet
```

Il Notebook 02 non misura i tempi dell'analisi di rete. Questo script riesegue il suo codice sugli stessi dati, controlla che il grafo sia identico (nodi, archi, influencer) e salva in `models/network_metrics.json` il tempo di costruzione e analisi del grafo e la latenza di un suggerimento di amicizia:
```bash
uv run python -m scripts_test.time_network /percorso/yelp_users.parquet
```

### Anteprima della Dashboard
Ecco come si presenta la dashboard in azione:

> 📍 **Analisi Geospaziale e Mappe Interattive**
> ![Mappa GIS](docs/assets/gis_map.png)

> 💬 **Sentiment Analysis & Topic Modeling**
> ![Sentiment](docs/assets/sentiment_analysis.png)

> 🤖 **Motore di Raccomandazione Multi-Paradigma**
> ![Recommender](docs/assets/recommender.png)

> 📈 **Benchmark Architettura e Performance**
> ![Benchmark](docs/assets/benchmark.png)

---

## 📥 Come Ottenere i Dati (Dataset)

Il set di dati ufficiale non è incluso nella repository per via delle sue dimensioni.
1. Scarica il dataset gratuito dal sito ufficiale: **[Yelp Open Dataset](https://www.yelp.com/dataset)**.
2. Estrai i file `.json` (in particolare `yelp_academic_dataset_business.json` e `yelp_academic_dataset_review.json`).
3. Posizionali in una cartella accessibile dai notebook o su Google Drive (se usi Colab).

---

## 🚀 Setup e Installazione (Locale o Colab)

### Opzione A: Esecuzione Locale (Consigliata per macchine performanti)
1. Clona il repository:
   ```bash
   git clone https://github.com/valeriofiorentini/yelp-bigdata-mining-recommender.git
   cd yelp-bigdata-mining-recommender
   ```
2. Installa le dipendenze in modo ultra-rapido utilizzando il package manager `uv`:
   ```bash
   uv sync
   ```
   *(Le dipendenze principali includono: `polars`, `pandas`, `scikit-learn`, `tensorflow`, `networkx`, `folium`, `loguru`)*.
3. Esegui i notebook di `notebooks/` nell'ordine numerato da `01` a `05`.

### Opzione B: Esecuzione su Google Colab (Google Drive)
Se il tuo PC non ha abbastanza risorse, l'intero progetto è compatibile con **Google Colab**.
1. Carica i file `.json` del dataset all'interno del tuo Google Drive in una cartella specifica (es. `Mio Drive/Yelp_Dataset/`).
2. Apri i notebook con Google Colab.
3. Esegui la cella di setup iniziale che installerà le librerie necessarie (tramite `%pip install`) e monterà automaticamente il tuo Google Drive per leggere i dati e salvare gli output intermedi in formato compresso `.parquet`.

---

## 👤 Autore

**Valerio Fiorentini**
- Portfolio: [cv-fiorentini-valerio.vercel.app](https://cv-fiorentini-valerio.vercel.app)
- GitHub: [@valeriofiorentini](https://github.com/valeriofiorentini)
- Email: [valeriofiorentini2002@gmail.com](mailto:valeriofiorentini2002@gmail.com)
