from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import spacy
import os

app = Flask(__name__)
CORS(app)

# Carica il modello italiano di SpaCy.
nlp = spacy.load("it_core_news_sm")

ART_DET = {"il", "lo", "la", "i", "gli", "le", "l", "l'"}
ART_IND = {"un", "uno", "una"}


def map_numero(morph):
    num = morph.get("Number")
    if "Sing" in num:
        return "singolare"
    if "Plur" in num:
        return "plurale"
    return None


def map_genere(morph):
    gen = morph.get("Gender")
    if "Masc" in gen:
        return "maschile"
    if "Fem" in gen:
        return "femminile"
    return None


def fallback_genere_numero(token_text):
    """
    Fallback semplice per casi in cui SpaCy non fornisce morfologia completa.
    Regole pensate per uso didattico elementare.
    """
    t = token_text.lower()
    invariabili_sing = {"papà", "città", "virtù"}
    if t in invariabili_sing:
        return "maschile", "singolare"
    if t.endswith("i"):
        return "maschile", "plurale"
    # Molti nomi in -e sono singolari (es. canzone, lezione).
    if t.endswith(("zione", "sione")):
        return "femminile", "singolare"
    if t.endswith("e"):
        return "maschile", "singolare"
    if t.endswith("a"):
        return "femminile", "singolare"
    return "maschile", "singolare"


def tipo_articolo(token_text):
    t = token_text.lower()
    if t in ART_DET:
        return "determinativo"
    if t in ART_IND:
        return "indeterminativo"
    return "determinativo"


def e_articolo(token_text):
    t = token_text.lower()
    return t in ART_DET or t in ART_IND


def tipo_nome(token):
    # Heuristica semplice: i nomi propri hanno POS PROPN.
    return "proprio" if token.pos_ == "PROPN" else "comune"


def classe_nome(token):
    # Heuristica minima per rispettare la struttura attesa dal frontend.
    # Con SpaCy base non sempre è disponibile una classificazione semantica affidabile.
    lemma = token.lemma_.lower()
    persone = {
        "mamma", "maestra", "nonna", "papà", "bimba", "zia", "contadino",
        "pittore", "cuoco", "dottore", "maestro", "atleta", "amico", "postino",
        "marinaio", "pastore", "vigile", "famiglia", "bambino", "bambina"
    }
    animali = {"cane", "gatto", "pesce", "uccello", "coniglio", "rana", "pecora", "leone", "topo", "formica"}
    if lemma in persone:
        return "persona"
    if lemma in animali:
        return "animale"
    return "cosa"


def sembra_aggettivo_predicativo(token):
    """
    Correttivo didattico:
    se una parola segue il verbo "essere" come predicato nominale,
    la trattiamo come aggettivo qualificativo nel contesto del gioco.
    """
    t = token.text.lower()
    if not token.is_alpha:
        return False
    # Evita di forzare articoli/preposizioni/parole molto corte.
    if len(t) < 3:
        return False
    # Caso principale: dipendenza dal verbo "essere".
    if token.head is not None and token.head.lemma_.lower() == "essere":
        return t.endswith(("o", "a", "i", "e"))
    # Fallback: parola immediatamente dopo una forma di "essere".
    if token.i > 0:
        prev = token.doc[token.i - 1]
        if prev.lemma_.lower() == "essere":
            return t.endswith(("o", "a", "i", "e"))
    return False


def analizza_token(token):
    testo = token.text
    pos = token.pos_
    morph = token.morph

    base = {
        "testo": testo,
        "daValutare": True,
        "categoria": None,
        "tipoArticolo": None,
        "genere": None,
        "numero": None,
        "tipoNome": None,
        "classeNome": None
    }

    if token.is_space or token.is_punct:
        return None

    # Correttivo prioritario: aggettivo predicativo dopo "essere"
    # anche se SpaCy lo etichetta in modo non didattico.
    if sembra_aggettivo_predicativo(token):
        base["categoria"] = "aggettivo"
        return base

    if pos in {"ADP", "CCONJ", "SCONJ"}:
        base["daValutare"] = False
        base["categoria"] = "non_studiata"
        return base

    if pos == "DET":
        # Non tutti i determinanti sono articoli (es. "molta", "questa").
        # Per il gioco elementare segniamo come "articolo" solo le forme note.
        if not e_articolo(testo):
            base["daValutare"] = False
            base["categoria"] = "non_studiata"
            return base
        base["categoria"] = "articolo"
        base["tipoArticolo"] = tipo_articolo(testo)
        base["genere"] = map_genere(morph)
        base["numero"] = map_numero(morph)
        if base["genere"] is None or base["numero"] is None:
            g, n = fallback_genere_numero(testo)
            base["genere"] = base["genere"] or g
            base["numero"] = base["numero"] or n
        return base

    if pos in {"NOUN", "PROPN"}:
        base["categoria"] = "nome"
        base["genere"] = map_genere(morph)
        base["numero"] = map_numero(morph)
        if base["genere"] is None or base["numero"] is None:
            g, n = fallback_genere_numero(testo)
            base["genere"] = base["genere"] or g
            base["numero"] = base["numero"] or n
        base["tipoNome"] = tipo_nome(token)
        base["classeNome"] = classe_nome(token)
        return base

    if pos in {"VERB", "AUX"}:
        base["categoria"] = "verbo"
        return base

    if pos == "ADJ":
        base["categoria"] = "aggettivo"
        return base

    # Tutto il resto non rientra nelle parti studiate.
    base["daValutare"] = False
    base["categoria"] = "non_studiata"
    return base


@app.route("/", methods=["GET"])
def home():
    return send_from_directory(".", "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "servizio": "Analisi grammaticale attivo"})


@app.route("/analizza", methods=["GET", "POST"])
def analizza():
    if request.method == "GET":
        return jsonify({
            "ok": True,
            "messaggio": "Usa POST su /analizza",
            "esempio": {"frase": "La maestra spiega la lezione"}
        })

    payload = request.get_json(silent=True) or {}
    frase = (payload.get("frase") or "").strip()
    if not frase:
        return jsonify({"errore": "Frase mancante"}), 400

    doc = nlp(frase)
    parole = []
    for token in doc:
        item = analizza_token(token)
        if item is not None:
            parole.append(item)

    return jsonify({"parole": parole})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
