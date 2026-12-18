# Topic induction nei dibattiti parlamentari — contesto del progetto

Questo file descrive il task, i dati e l'architettura del codice. Ogni modulo va scritto rispettando
gli schemi e la struttura definiti qui. In caso di dubbio su una scelta non coperta da questo file,
chiedere prima di implementare.

## 1. Contesto e obiettivo

Progetto di ricerca (Alessio e Camilla, Università di Trento / FBK, progetto Twin4Dem) sull'estrazione
**induttiva** di topic di policy dai discorsi parlamentari italiani (Camera dei Deputati, 2008–2022).

- I lavori precedenti usano tassonomie fisse (CAP, EuroVoc) o topic modeling sull'intero corpus.
  Le tassonomie sono rigide; il topic modeling non si aggiorna nel tempo e perde i temi di breve durata.
- Qui il topic viene estratto **dal singolo testo**, in forma libera, da un LLM aperto.
- Un topic di policy è una misura o scelta di politica pubblica verso cui si può essere a favore o
  contro (legge, decreto, emendamento, mozione, stanziamento, politica richiesta). Non sono topic:
  giudizi generici sul governo, eventi, questioni procedurali dell'Aula.
- Il topic è un sintagma nominale neutro (3–10 parole), autosufficiente (niente "provvedimento in
  esame"), senza la posizione del parlante. La stance esiste nelle annotazioni ma **non è oggetto
  del paper**.
- Ogni unità ha da 0 a 2 topic.

Target: long paper (8 pagine) al workshop MultiDems @ EACL 2027, scadenza 23 dicembre 2026.

### Le due domande di ricerca

1. **Equivalenza tra topic.** Come si decide automaticamente se due topic scritti liberamente indicano
   la stessa policy? Si confrontano similarità coseno (vari encoder) e un LLM giudice con il giudizio
   umano (gold di Sara, validato su un sottoinsieme da un secondo annotatore).
2. **Estrazione.** Quanto bene un LLM aperto estrae i topic rispetto alle annotazioni umane, misurato
   con la metrica di equivalenza scelta al punto 1? Si confrontano 4 condizioni di prompt: senza
   etichette, con etichette CAP, con etichette EuroVoc, con entrambe.

## 2. Dati di input

### Unità
Un'unità = tutti gli interventi di uno stesso deputato nella stessa seduta, concatenati.
Campione stratificato: 7 unità per anno, 2008–2022 (105 unità IT).

Colonne del foglio Excel delle annotazioni:

| Colonna | Tipo | Note |
|---|---|---|
| unit_id | str | es. `C16-2008-11-10-s82-tit00100-300304`; chiave primaria |
| legislature | int | |
| year | int | |
| date | date | |
| sitting | int | |
| agenda_item_id | str | |
| agenda_item | str | titolo del punto all'ordine del giorno; può contenere più titoli separati da ` \| ` |
| phase | str | fase (esame articolo, dichiarazioni di voto…); più fasi separate da ` \| ` |
| speaker | str | |
| speaker_id | int | |
| group | str | gruppo parlamentare; **può mancare** (circa un terzo delle righe) |
| government_role | str | può mancare |
| n_turns | int | numero di interventi concatenati (1–24) |
| text | str | testo; turni separati da righe vuote; 50–3.800 parole |
| topic, stance | str | primo topic e stance |
| topic 2, stance 2 | str | secondo topic e stance (nel file pilota: `topic-2`, `stance.1`) |
| altri topic | str | `sì` se l'annotatore avrebbe voluto un terzo topic (linee guida v2) |
| note | str | dubbi dell'annotatore |

Valori speciali: `[nessun topic]` in `topic` = l'unità non contiene topic di policy.
Una cella `topic` vuota = **non ancora annotata** (non è un "nessun topic").

Annotatori dei topic: `ida`, `camilla` (un file o un foglio per ciascuno).
Annotatori dell'equivalenza: `sara` e `alessio`, entrambi su tutte le coppie (per l'accordo).

I file originali vanno in `data/raw/` e **non si modificano mai**.

## 3. Pipeline

Ogni stadio legge i file dello stadio precedente e scrive file nuovi. Ogni stadio è un comando CLI
indipendente e rieseguibile.

| # | Stadio | Input | Output |
|---|---|---|---|
| 0 | Caricamento e normalizzazione | `data/raw/*.xlsx` | `data/processed/units.jsonl`, `data/processed/annotations/<annotatore>.jsonl` |
| 1 | Controllo delle annotazioni | annotations | `outputs/reports/annotation_check_<annotatore>.xlsx` |
| 2 | Etichette tassonomiche | units | `data/processed/labels/cap.jsonl`, `.../eurovoc.jsonl` |
| 3 | Estrazione con LLM | units, labels, `prompts/` | `outputs/runs/<run_id>/predictions.jsonl` |
| 4 | Costruzione delle coppie | annotations, units, labels | `data/processed/pairs.jsonl`, `outputs/annotation/pairs_<annotatore>.xlsx` |
| 5 | Punteggi di equivalenza | pairs | `outputs/equivalence/<metodo>.jsonl` |
| 6 | Validazione della metrica | punteggi, gold equivalenza | `outputs/tables/equivalence_*.csv` |
| 7 | Valutazione dell'estrazione | predictions, annotations, metrica scelta | `outputs/tables/extraction_*.csv` |
| 8 | Tabelle e figure del paper | `outputs/tables/` | `paper/tables/*.tex`, `paper/figures/*.pdf` |

### Stadio 0 — Caricamento
- Normalizza i nomi delle colonne (`topic-2` → `topic_2`, `stance.1` → `stance_2`, ecc.).
- Divide i dati in `units.jsonl` (testo e metadati, uguali per tutti gli annotatori) e un file di
  annotazioni per annotatore.
- Segnala unità presenti in un solo annotatore e differenze nei metadati tra i file.

### Stadio 1 — Controllo delle annotazioni
Report per gli annotatori (non modifica nulla). Segnala:
- celle `topic` vuote (non annotate);
- `stance` presente senza `topic` o viceversa;
- topic con parole valutative (`critica`, `no a`, `no al`, `sostegno`, `opposizione`, `difesa`,
  `tutela`, `mancato`, `rispetto d`) — lista configurabile;
- topic deittici (`in esame`, `ordine del giorno`, `il decreto`, `provvedimento`);
- topic più lunghi di 15 parole;
- nomi di partiti nel topic (lista configurabile).

### Stadio 2 — Etichette tassonomiche
- **CAP**: modello `classla/ParlaCAP-Topic-Classifier` (Hugging Face). Lunghezza massima 512 token:
  per testi più lunghi dividere in finestre per turno o per blocchi, classificare ciascuna e
  aggregare (media delle probabilità). Salvare le top-3 etichette con punteggio.
- **EuroVoc**: modello KEVLAR (percorso da definire, vedi §9). Salvare le top-5 etichette con
  punteggio e la descrizione testuale (in italiano) di ciascuna.
- Le etichette sono predizioni automatiche, non gold: il loro errore entra nell'esperimento.

### Stadio 3 — Estrazione con LLM
- Solo modelli aperti (Qwen, Llama, Gemma, Mistral). Client unico verso un endpoint
  **compatibile OpenAI** (vLLM o Ollama), configurato in `configs/models.yaml`.
- Condizioni: `none`, `cap`, `eurovoc`, `both`. Prompt in `prompts/extract_<condizione>.txt`.
  Tutti i prompt contengono la stessa sintesi delle linee guida; cambia solo il blocco delle etichette.
- Il prompt include `agenda_item` e `phase`.
- Output JSON vincolato: `{"topics": [{"topic": str}]}`, da 0 a 2 elementi. Se il JSON non è valido:
  un nuovo tentativo, poi l'unità viene marcata come errore (mai scartata in silenzio).
- Temperatura 0 per la run principale; N run aggiuntive (default 3) con temperatura > 0 per misurare
  la stabilità.
- Cache su disco di tutte le risposte, con chiave = hash(modello, prompt, parametri).
- Esempi few-shot (se usati) presi solo dalle linee guida, **mai** da unità del dataset.

### Stadio 4 — Coppie per l'equivalenza
Ida e Camilla annotano sempre le stesse unità. In ogni coppia un lato viene da `ida` e l'altro da
`camilla` (mai due topic della stessa annotatrice), anche nelle coppie artificiali.

**Fonti delle coppie.** La fonte non è l'etichetta: anche le coppie artificiali possono risultare
`EQ`; l'etichetta la decidono gli annotatori.
- **Allineate** (`aligned`): per ogni unità, prodotto cartesiano tra i topic di `ida` e di `camilla`
  (1×1 = 1 coppia, 1×2 o 2×1 = 2, 2×2 = 4). Nessuna coppia se una delle due ha `[nessun topic]` o se
  l'unità non è ancora annotata da entrambe (riportato nel log).
- **Artificiali**, tra topic di unità diverse:
  - `same_agenda`: unità diverse con lo stesso punto all'ordine del giorno. `agenda_item_id`
    (es. `tit00040`) è unico solo dentro una seduta: la chiave è legislatura + data + seduta +
    `agenda_item_id` (nel campione v2 nessuna coppia di unità la condivide);
  - `lexical_neighbor`: topic più simile per sovrapposizione lessicale (BM25 o Jaccard sulle parole
    piene); mai scelti con uno degli encoder valutati allo stadio 5;
  - `same_cap`: stessa etichetta CAP principale (dopo lo stadio 2);
  - `random`: estratte a caso.
- **Quantità**: le coppie artificiali sono al massimo il 50% delle allineate (rapporto configurabile).
  Al loro interno, circa 70% difficili (`same_agenda`, poi `lexical_neighbor`, poi `same_cap`) e 30%
  `random`. Per ora le artificiali sono facoltative: la prima versione può avere solo coppie allineate.

**Identità e ordine.**
- Il nome della topic annotator viene dal nome del file senza prefisso di versione
  (`v2-hida.xlsx` → `hida`), poi passa per gli alias di `configs/pairs.yaml` (`hida` → `ida`).
- `pair_id` = hash di unità e topic normalizzati (minuscolo, spazi compattati), indipendente
  dall'ordine dei due lati.
- Ordine A/B casuale ma deterministico (derivato da `pair_id`), identico nei fogli di tutti gli
  annotatori.
- Le coppie artificiali si estraggono in modo deterministico per topic (seed derivato dall'hash).

**Fogli di annotazione** (Google Sheets, uno per annotatore: `sara` e `alessio`, entrambi con
**tutte** le coppie; annotazioni indipendenti).
- Foglio principale, colonne visibili: `Codice` (`P0001`…, stabile e assegnato in ordine casuale,
  uguale nei due fogli), `Topic A`, `Topic B`, `Annotazione` (menu a discesa con le 4 etichette),
  `Contesto consultato` (menu `sì`), `Note`, `Stato`.
- Colonne raggruppate e nascoste: `pair_id`, `source`, `batch`, `added_on` e, per ciascun lato,
  annotatrice, `unit_id`, posizione del topic (1 o 2), topic e tutti i metadati dell'unità. Servono
  per risalire ai dati originali; non vanno modificate.
- Scheda `Contesto`: per `Codice`, metadati principali e testo delle unità di origine, da consultare
  solo in caso di dubbio.
- Righe in ordine completamente casuale, con un ordine diverso per ciascun annotatore.

**Rigenerazione incrementale** (le annotazioni esistenti non vanno mai perse).
- Prima di scrivere: copia datata dei fogli sorgente in `data/raw/` e backup locale dei fogli di
  annotazione.
- La fusione avviene su `pair_id`, mai sulla posizione della riga (ordinare o filtrare il foglio non
  rompe nulla).
- Coppia ancora presente: invariata. Coppia non più presente: `Stato = OBSOLETA` se annotata,
  eliminata se non annotata. Topic leggermente modificato: la nuova coppia riporta un suggerimento
  ("simile a …, verificare"), senza copiare l'annotazione.
- Coppie nuove: un blocco con allineate e artificiali nelle stesse proporzioni, mescolato e aggiunto in
  coda.
- Ogni rigenerazione scrive nel log seed, data, coppie aggiunte e rese obsolete.
- Comando: `tind pairs v2-hida.xlsx v2-camilla.xlsx [--dry-run]`. Se i fogli di annotazione non
  esistono vengono creati, altrimenti integrati.

- Etichette di equivalenza:

| Codice | Significato |
|---|---|
| `EQ` | stessa policy (anche se formulata in direzione opposta) |
| `A_IN_B` | A è più specifico di B / A implica B |
| `B_IN_A` | B è più specifico di A / B implica A |
| `UNRELATED` | non correlati |

Due binarizzazioni usate in tutto il codice: **strict** = `EQ`; **lenient** = `EQ`, `A_IN_B`, `B_IN_A`.

### Stadio 5 — Punteggi di equivalenza
- **Coseno**: almeno `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`,
  `intfloat/multilingual-e5-large` (con i prefissi richiesti dal modello), `BAAI/bge-m3`.
  Nome del modello come parametro.
- **LLM giudice**: prompt `prompts/judge.txt`, output una delle 4 etichette. Il giudice deve essere di
  una famiglia di modelli diversa da quella usata per l'estrazione che sta valutando.
- Output: un punteggio o un'etichetta per coppia, con il nome del metodo.

### Stadio 6 — Validazione della metrica
- Accordo del gold: Sara contro Alessio sulle coppie comuni (Cohen's kappa sulle 4 classi e sulle due
  binarizzazioni).
- Coseno: AUC rispetto al gold (strict e lenient); soglia scelta con cross-validation a 5 fold,
  riportando accuracy e F1 alla soglia scelta.
- LLM giudice: kappa e matrice di confusione rispetto al gold.
- Analisi degli errori: coppie `EQ` con polarità opposta, coppie `A_IN_B`/`B_IN_A`.

### Stadio 7 — Valutazione dell'estrazione
- **F1 semantica** per unità (§6) tra predizioni e ciascun annotatore, con la funzione di equivalenza
  scelta allo stadio 6 (anche le altre, per confronto).
- **Accordo umano**: la stessa F1 semantica tra `ida` e `camilla` (limite superiore di riferimento).
- **Nessun topic**: precision e recall del caso `[nessun topic]`.
- **Baseline**: `agenda_item` usato come unico topic.
- **Stabilità**: F1 semantica media tra le N run della stessa condizione.
- Risultati per condizione × modello, e scomposizione per `group` dove disponibile.

## 4. Struttura del repository

```
topic-induction/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── configs/
│   ├── models.yaml            # endpoint, nomi dei modelli, parametri di generazione
│   ├── paths.yaml
│   └── experiments/           # una configurazione per esperimento
├── prompts/
│   ├── guidelines_short.txt   # sintesi delle linee guida, inclusa in tutti i prompt
│   ├── extract_none.txt
│   ├── extract_cap.txt
│   ├── extract_eurovoc.txt
│   ├── extract_both.txt
│   └── judge.txt
├── data/
│   ├── raw/                   # file originali, mai modificati, non in git
│   └── processed/
├── src/tind/
│   ├── schemas.py             # modelli pydantic (§5)
│   ├── io.py                  # lettura e scrittura JSONL/Excel
│   ├── load.py                # stadio 0
│   ├── check_annotations.py   # stadio 1
│   ├── taxonomies/
│   │   ├── cap.py
│   │   └── eurovoc.py         # stadio 2
│   ├── llm/
│   │   ├── client.py          # client OpenAI-compatibile
│   │   └── cache.py
│   ├── extract.py             # stadio 3
│   ├── pairs.py               # stadio 4
│   ├── equivalence/
│   │   ├── embeddings.py
│   │   └── llm_judge.py       # stadio 5
│   ├── metrics/
│   │   ├── agreement.py
│   │   ├── semantic_f1.py
│   │   └── threshold.py       # stadi 6–7
│   ├── evaluate.py
│   ├── report.py              # stadio 8
│   └── cli.py                 # entry point unico
├── outputs/                   # non in git
└── tests/
```

## 5. Schemi dei file intermedi

Tutti i file intermedi sono JSONL, un oggetto per riga, validati con pydantic.

```python
class Unit(BaseModel):
    unit_id: str
    legislature: int
    year: int
    date: date
    sitting: int
    agenda_item_id: str
    agenda_item: str
    phase: str | None
    speaker: str
    speaker_id: int
    group: str | None
    government_role: str | None
    n_turns: int
    text: str

class Topic(BaseModel):
    topic: str
    stance: Literal["in_favor", "against", "neutral", "unknown"] | None = None

class Annotation(BaseModel):
    unit_id: str
    annotator: str
    status: Literal["annotated", "no_topic", "missing"]
    topics: list[Topic]            # 0–2 elementi; vuota se no_topic o missing
    other_topics: bool | None
    notes: str | None

class LabelInfo(BaseModel):
    label: str                     # codice EuroVoc o nome della classe CAP
    score: float
    description: str               # EuroVoc: descrizione in italiano; CAP: nome della classe (inglese)
    mt_label: str | None = None    # solo EuroVoc: microthesaurus
    mt_description: str | None = None
    do_label: str | None = None    # solo EuroVoc: dominio
    do_description: str | None = None

class TaxonomyLabels(BaseModel):
    unit_id: str
    taxonomy: Literal["cap", "eurovoc"]
    model: str
    labels: list[tuple[str, float]]  # (etichetta, punteggio), ordinate; tutte, senza soglia
    details: list[LabelInfo] = []    # stesso ordine di labels
    status: Literal["ok", "error"] = "ok"
    error: str | None = None

class Prediction(BaseModel):
    unit_id: str
    run_id: str
    model: str
    condition: Literal["none", "cap", "eurovoc", "both"]
    sample_idx: int                # 0 = temperatura 0
    topics: list[str]              # 0–2
    status: Literal["ok", "invalid_json", "error"]
    raw_output: str
    prompt_hash: str

class Pair(BaseModel):
    pair_id: str
    topic_a: str
    topic_b: str
    source: Literal["aligned", "same_agenda", "lexical_neighbor", "same_cap", "random"]
    unit_a: str
    unit_b: str
    annotator_a: str
    annotator_b: str

class EquivalenceLabel(BaseModel):
    pair_id: str
    annotator: str                 # "sara", "alessio" o il nome del metodo automatico
    label: Literal["EQ", "A_IN_B", "B_IN_A", "UNRELATED"] | None
    score: float | None            # per i metodi a punteggio continuo
    context_consulted: bool | None = None  # solo annotatori umani
    obsolete: bool = False         # coppia non più presente nelle annotazioni dei topic
```

Normalizzazione della stance dalle annotazioni: `In favor` → `in_favor`, `Against` → `against`,
`Neutral` → `neutral`, `Unknown` → `unknown` (case-insensitive, spazi rimossi).

## 6. Definizioni delle metriche

**F1 semantica per unità.** Dati l'insieme gold G e l'insieme predetto P (0–2 topic ciascuno) e una
funzione di equivalenza binaria `eq(p, g)`:
- si costruisce la matrice `eq` tra P e G e si calcola il massimo abbinamento uno-a-uno
  (algoritmo ungherese); TP = coppie abbinate;
- precision = TP / |P|, recall = TP / |G|;
- si aggregano TP, |P|, |G| su tutte le unità (micro-media); si riporta anche la macro-media;
- le unità con G vuoto e P vuoto non entrano nella F1: sono contate nella metrica del "nessun topic".

Riferimento per l'uso della F1 come accordo tra annotatori senza negativi definiti:
Hripcsak & Rothschild (2005). Riferimento per la valutazione semantica: KPEval (Wu et al., 2024).

**Accordo umano** = la stessa F1 semantica tra i due annotatori (simmetrica).

## 7. Convenzioni

- Python 3.11; `pydantic` v2, `pandas`, `typer` per la CLI, `sentence-transformers`,
  `transformers`, `scipy`, `scikit-learn`, `openai` (solo come client verso l'endpoint locale).
- Nessun percorso scritto nel codice: tutto da `configs/`.
- Seed fisso e scritto nei metadati di ogni run.
- Ogni run scrive `outputs/runs/<run_id>/meta.json` con modello, parametri, hash dei prompt, commit git
  e data.
- Le annotazioni gold non devono mai entrare nei prompt.
- Funzioni pure per le metriche, con test in `tests/` (casi con insiemi vuoti, 1 vs 2 topic, pareggi).
- Log con `logging`, niente `print`.
- Codice e commenti in inglese; i dati e i prompt sono in italiano.

## 8. Priorità per la scadenza

1. Stadio 0 e 1 (servono subito per correggere le annotazioni).
2. Stadio 4 (export delle coppie per Sara e Alessio).
3. Stadio 3 con la condizione `none` e un modello.
4. Stadi 5–6.
5. Stadio 2 e le altre condizioni dello stadio 3.
6. Stadio 7, poi 8.

Facoltativi se avanza tempo: baseline TopicGPT/BERTopic, dati in inglese (ParlVote+), coppie minime
con negazione per mettere alla prova il coseno.

## 9. Da definire

- [ ] Infrastruttura per gli LLM: vLLM o Ollama, macchina, GPU disponibili, modelli e taglie esatte.
- [ ] Percorso e formato del modello KEVLAR per EuroVoc.
- [ ] Formato dei file di annotazione per annotatore (un file ciascuno o fogli dello stesso file).
- [ ] Modello giudice per lo stadio 5.
