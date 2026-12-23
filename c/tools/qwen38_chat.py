"""Frozen, mixed eight-turn conversation for Qwen3.8 benchmarks.

Only the seven replies *in the history* are scripted. The engine is free to
generate on every turn. Replaying a fixed history keeps inputs identical even
when a candidate diverges. Do not feed candidate output into the next prompt.
"""
import json

# Native Qwen3.8 tokenizer counts, including the two-token generation
# suffix "<think>\n". The cached state ends just before this suffix.
CONTEXTS = (174, 1579, 1745, 2204, 5396, 5773, 6023, 6276)
REUSED = (0,) + tuple(n - 2 for n in CONTEXTS[:-1])


def sales():
    yield "giorno,negozio,sfornati,venduti"
    for day in range(1, 22):
        for i, shop in enumerate(("Porto", "Piazza", "Parco", "Stazione", "Museo")):
            baked = 64 + (day * 7 + 19 * i) % 40 + 18 * (day % 7 in (6, 0))
            left = (day * 13 + i * 5) % 9 + (2, 4, 0, 8, 2)[i]
            yield f"{day},{shop},{baked},{baked - left}"


def events():
    # A duplicate delivery, an out-of-order correction and a retry. The
    # revision, rather than arrival order, determines the final record.
    for n in range(1, 91):
        item = dict(event=f"e{n}", location=("Porto", "Parco", "Museo")[n % 3],
                    day=(n - 1) // 3 + 1, revision=1, baked=76 + n % 23, sold=62 + n % 17)
        if n == 11:
            yield dict(item, revision=2, sold=74)
        yield item
        if n == 17:
            yield item
        if n == 31:
            yield dict(item, revision=2, sold=71)


def turns():
    yield ("brief", """Stiamo organizzando «Pane in viaggio», una settimana di laboratori di quartiere.
Cinque forni consegnano il pane invenduto a due punti di raccolta. I volontari hanno un solo
furgone, disponibile dalle 18 alle 20. Il sabato il mercato occupa la piazza fino alle 19.
Il nostro obiettivo è recuperare pane senza aumentare la produzione. I responsabili dei negozi
possono mandare una sola comunicazione al giorno e il gruppo raccoglie soltanto dati aggregati.
Scrivi in italiano un piano operativo breve. Separa quello che sappiamo dalle ipotesi e indica
quali dati servono per scegliere il primo forno da coinvolgere.""",
           """Ogni forno invia il totale di sfornati e venduti prima del ritiro. Confrontiamo i pezzi rimasti
e la loro quota sul totale prodotto. Partiamo dal forno con più pezzi recuperabili. Verifichiamo
tempi di viaggio e capienza del furgone prima di fissare il percorso. Il sabato raggiungiamo la
piazza solo dopo le 19. Usiamo la produzione corrente come riferimento.""")

    yield ("csv", """Ho ricevuto tre settimane di dati. Calcola i totali per forno, ordinali per numero
di pezzi rimasti e scegli il primo candidato come da piano. Nella tabella mostra anche la percentuale
di invenduto sull'intera produzione di ciascun forno. Evita la media delle percentuali giornaliere.

""" + "\n".join(sales()),
           """Le coppie sfornati e rimasti sono Stazione 1866 e 246, Piazza 1868 e 168, Porto 1869 e 129,
Museo 1825 e 126, Parco 1827 e 81. Le quote sono rispettivamente 13,18%, 8,99%, 6,90%, 6,90% e 4,43%.
Coinvolgerei prima Stazione.""")

    yield ("correction", """Correzione del responsabile di Stazione. Il giorno 12 i venduti erano 80.
Ricalcola soltanto la riga interessata. Cambia la scelta?""",
           """Stazione scende da 246 a 243 pezzi rimasti su 1866 sfornati, pari al 13,02%.
Resta al primo posto. La correzione sostituisce il dato precedente.""")

    yield ("python", """Review the Python importer below. It runs once per day per shop and accepts
late corrections to earlier days. Use our corrected record as an example. The key is the shop
and day. A newer revision replaces the entire previous row, repeated identical updates must
be harmless, and conflicting values at the same revision should be reported explicitly.
Suggest a small patch and unit tests. Use only the standard library.

from collections import defaultdict
from dataclasses import dataclass
import csv

@dataclass(frozen=True)
class Sale:
    shop: str
    day: int
    revision: int
    baked: int
    sold: int

    @property
    def available(self):
        return self.baked - self.sold

def parse(source):
    for number, line in enumerate(csv.DictReader(source), start=2):
        try:
            yield Sale(line["shop"].strip(), int(line["day"]), int(line["revision"]),
                       int(line["baked"]), int(line["sold"]))
        except (KeyError, ValueError) as error:
            raise ValueError(f"line {number}") from error

class Register:
    def __init__(self):
        self.rows = {}
        self.remaining = defaultdict(int)

    def add(self, row):
        key = (row.shop, row.day)
        previous = self.rows.get(key)
        if previous is not None and row.revision < previous.revision:
            return
        self.rows[key] = row
        self.remaining[row.shop] += row.available

    def report(self):
        return sorted(self.remaining.items(), key=lambda item: (-item[1], item[0]))

def update(register, files):
    for source in files:
        for row in parse(source):
            register.add(row)
    return register.report()
""", """The old total survives replacement. Ignore older revisions and identical repeats, reject
equal revisions with different payloads, then adjust the total by the difference in available
pieces. For Stazione on day 12, 85 baked and 77 sold becomes 85 and 80. The total must go down
by three. Test duplicate deliveries, older revisions, conflicts and replacement separately.""")

    yield ("jsonl", """This is a month of simulated events from the second importer, which uses location for shop.
Apply the revision rules from your review. Identify retries and out-of-order records, count distinct
accepted shop/day pairs and return the final values for every corrected event. Do not merge this
test fixture into the three weeks of real sales.

""" + "\n".join(json.dumps(item, separators=(",", ":")) for item in events()),
           """The test fixture contains 90 distinct shop/day pairs. For e11 the later delivery of
revision 1 is stale. Keep revision 2 with 87 baked and 74 sold. Ignore the duplicate e17. For
e31 keep revision 2 with 84 baked and 71 sold. These records stay outside the sales totals.""")

    yield ("itinerary", """On passe à la logistique du samedi. Voici les durées en minutes. Elles
sont symétriques. Le fourgon part du dépôt à 18 h, charge pendant dix minutes dans chaque
boulangerie et décharge pendant cinq minutes au point de collecte avant de rentrer au dépôt.
Il doit passer par les deux premières boulangeries du classement corrigé. Les autres sont
facultatives. Le fourgon peut emporter tout le pain de deux boulangeries au maximum.
Prépare une feuille de route en français avec les heures d'arrivée et de départ. Respecte
les contraintes horaires du premier message et indique la marge disponible au retour.

| Trajet | Durée |
|---|---:|
| Dépôt – Stazione | 16 |
| Dépôt – Piazza | 12 |
| Stazione – Piazza | 21 |
| Stazione – Quai | 18 |
| Stazione – École | 12 |
| Piazza – Quai | 11 |
| Piazza – École | 20 |
| Quai – Dépôt | 14 |
| École – Dépôt | 19 |
| Parco – Piazza | 17 |
| Museo – Quai | 13 |
| Porto – École | 28 |""",
           """Départ à 18 h. Arrivée à Stazione à 18 h 16, départ à 18 h 26. Attendre treize minutes
avant de rejoindre Piazza à 19 h et repartir à 19 h 10. Arrivée au Quai à 19 h 21, départ à 19 h 26.
Retour au dépôt à 19 h 40, avec vingt minutes de marge.""")

    yield ("notice", """La scuola ha mandato questo avviso. Riscrivi il percorso e prepara un messaggio
di tre frasi per i volontari in italiano e in francese. Non pubblicare dati di vendita.

«Sabato il punto di raccolta Quai resterà chiuso per l'intera serata per lavori al portone.
Il cortile della scuola, indicato come École, accetta le consegne dalle 19 alle 19.40.
I furgoni devono lasciare il cortile entro quell'ora. C'è un solo posto per lo scarico.
Chi arriva prima dell'apertura può aspettare al deposito. Il mercato mantiene l'orario previsto.»""",
           """Sabato si parte alle 18 e si carica a Stazione dalle 18.16 alle 18.26 e a Piazza dalle
19 alle 19.10. Consegna a École dalle 19.30 alle 19.35. Rientro alle 19.54.
Samedi, départ à 18 h et chargement à Stazione de 18 h 16 à 18 h 26 puis à Piazza de 19 h à
19 h 10. Livraison à École de 19 h 30 à 19 h 35. Retour à 19 h 54.""")

    yield ("handover", """Chiudo la sessione. Restituisci un unico oggetto JSON con le due fermate
in ordine, i pezzi invenduti corretti delle tre settimane per ciascuna, il punto di consegna
aggiornato, l'orario di rientro, il margine in minuti e il caso di test da conservare per evitare
il doppio conteggio. Escludi i dati simulati dai totali e non aggiungere commenti.""", None)


def prompts():
    history = ("<|im_start|>system\nYou help a team plan a community project. Follow the language "
               "of each request and preserve corrections from earlier turns.<|im_end|>\n")
    for name, question, reply in turns():
        history += "<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n"
        yield name, (history + "<think>\n").encode()
        if reply is not None:
            history += "<think>\n\n</think>\n\n" + reply + "<|im_end|>\n"
