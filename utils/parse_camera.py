#!/usr/bin/env python3
"""
Parser dei resoconti stenografici dell'Assemblea della Camera dei Deputati,
legislature XIII-XVIII.

Struttura attesa:
    camera/repubblica_<LEG>/<YYYYMMDD>/...
      - XIII, XIV : sezioni HTML  s<LEG>_<NUM>_s_sNNN.htm  (una o più sedute per giorno)
      - XV-XVIII  : XML           s<LEG>_<NUM>.xml
    Le cartelle "_l" e i file bf_* (bollettini delle Commissioni), gli allegati
    A/B e le votazioni vengono ignorati.

Per le legislature XIII-XIV lo stenografico non dice chi presiede a inizio
seduta: lo si ricava dalla pagina "spres" del sito della Camera
    https://leg<LEG>.camera.it/_dati/leg<LEG>/lavori/stenografici/sed<NNN>/spres.htm
che viene scaricata una sola volta nella cartella del giorno come
s<LEG>_<NNN>_spres.htm (pausa di 1 secondo dopo ogni richiesta).
Con --no-download si usano solo i file già presenti.

Output: un file JSON per giorno, scritto nella cartella del giorno:
    camera/repubblica_<LEG>/<YYYYMMDD>/<YYYYMMDD>.json

Uso:
    python3 parse_camera.py [--root camera] [--leg 13 14 ...] [--workers N]
                            [--limit N] [--days ...] [--no-infer-ids] [--out DIR]
                            [--no-download] [--solo-download]

Solo libreria standard (nessuna dipendenza esterna).
"""

import argparse
import glob
import html
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from multiprocessing import Pool

PARSER_VERSION = "1.0"

MESI = {
    "gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5, "giugno": 6,
    "luglio": 7, "agosto": 8, "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
}
GIORNI_SETTIMANA = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]

# Marcatori interni per il corsivo (servono a riconoscere il ruolo dopo il nome)
IT_ON, IT_OFF = "\x02", "\x03"

UP = "A-ZÀ-ÖØ-Þ"  # maiuscole, incluse accentate

# ----------------------------------------------------------------------------
# Utilità comuni
# ----------------------------------------------------------------------------


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def name_key(s):
    """Chiave normalizzata per confrontare nomi: minuscolo, senza accenti/apostrofi."""
    s = strip_accents(s or "").lower()
    s = re.sub(r"[^a-z]+", " ", s)
    return " ".join(s.split())


def clean_ws(s):
    s = s.replace("\xa0", " ")
    lines = [" ".join(line.split()) for line in s.split("\n")]
    out = "\n".join(line for line in lines if line)
    return out.strip()


def strip_it(s):
    return s.replace(IT_ON, "").replace(IT_OFF, "")


def title_case_name(s):
    """'DEL RE' -> 'Del Re', "D'ALEMA" -> "D'Alema"."""
    def cap(w):
        return "-".join("'".join(p[:1].upper() + p[1:].lower() for p in part.split("'"))
                        for part in w.split("-"))
    return " ".join(cap(w) for w in s.split())


def split_cognome_nome(cognome_nome, display):
    """
    Divide un 'Cognome Nome' (ordine anagrafico) usando il nome stampato
    ('NOME COGNOME'), cercando la rotazione dei token che li fa coincidere.
    Restituisce (cognome, nome) o (None, None).
    """
    a = cognome_nome.split()
    d = name_key(display).split()
    ak = [name_key(t) for t in a]
    for k in range(1, len(a)):
        rot = ak[k:] + ak[:k]
        if " ".join(rot).split() == d:
            return " ".join(a[:k]), " ".join(a[k:])
    return None, None


def split_xml_cognome_nome(cn):
    """'DEL RE Emanuela Claudia' -> ('Del Re', 'Emanuela Claudia') (il cognome è in maiuscolo)."""
    toks = cn.split()
    i = 0
    while i < len(toks) and toks[i] == toks[i].upper():
        i += 1
    if i == 0:
        return None, None
    if i == len(toks):  # solo cognome
        return title_case_name(cn), None
    return title_case_name(" ".join(toks[:i])), " ".join(toks[i:])


def parse_data_estesa(s):
    m = re.search(r"(\d{1,2})\s+([a-zà-ù]+)\s+(\d{4})", s or "", re.I)
    if not m or m.group(2).lower() not in MESI:
        return None
    return "%04d-%02d-%02d" % (int(m.group(3)), MESI[m.group(2).lower()], int(m.group(1)))


def times_from_avviso(text, seduta):
    t = strip_it(text)
    m = re.search(r"seduta comincia alle (?:ore )?([\d.,]+)", t, re.I)
    if m and not seduta.get("ora_inizio"):
        seduta["ora_inizio"] = norm_ora(m.group(1))
    m = re.search(r"seduta termina alle (?:ore )?([\d.,]+)", t, re.I)
    if m:
        seduta["ora_fine"] = norm_ora(m.group(1))


def norm_ora(s):
    s = s.strip(".,")
    parts = re.split(r"[.,]", s)
    try:
        h = int(parts[0])
        m = int(parts[1]) if len(parts) > 1 and parts[1] else 0
        return "%02d:%02d" % (h, m)
    except ValueError:
        return s


PRESIDENZA_RE = re.compile(
    r"^PRESIDEN(?:ZA|TE)\s+DEL(?:LA)?\s+(?P<carica>VICEPRESIDENTE|PRESIDENTE(?:\s+PROVVISORIO)?)\s+"
    r"(?P<nome>[^(]+?)\s*(?:\((?:ore\s*)?(?P<ora>[^)]*)\))?\s*\.?$",
    re.I,
)


def parse_presidenza(text):
    t = " ".join(strip_it(text).split())
    m = PRESIDENZA_RE.match(t)
    if not m:
        return None
    return {
        "testo": t,
        "carica": m.group("carica").lower(),
        "nome": m.group("nome").strip(),
        "ora": norm_ora(m.group("ora")) if m.group("ora") else None,
    }


# Testa dell'intervento dopo il nome: "(GRUPPO)", ", <i>Ruolo</i>", "." ...
HEAD_RE = re.compile(
    r"^\s*(?:\((?P<gruppo>[^)\n]{1,40})\))?"
    r"\s*(?:,?\s*" + IT_ON + r"\s*[,.]?\s*(?P<ruolo>[^" + IT_OFF + r"]*?)\s*[,.]?\s*" + IT_OFF + r")?"
    r"\s*(?:,\s*(?P<ruolo2>(?:Relat|Sottosegretari|Ministr|Segretari|Questor|Vicepresident|Presidente del)[^.,]{0,120}?)\s*[,.])?"
    r"\s*[.,:]?\s*"
)


def parse_head(rest):
    """Rimuove dall'inizio del testo gruppo/ruolo/punteggiatura. Ritorna (gruppo, ruolo, testo)."""
    m = HEAD_RE.match(rest)
    gruppo = ruolo = None
    if m:
        gruppo = m.group("gruppo")
        ruolo = m.group("ruolo") or m.group("ruolo2")
        if ruolo is not None:
            ruolo = strip_it(ruolo).strip(" ,.") or None
        rest = rest[m.end():]
    return gruppo, ruolo, rest


def new_speaker(**kw):
    sp = {
        "etichetta": None,       # come stampato nel resoconto (es. "PRESIDENTE", "ENRICO BUEMI")
        "cognome_nome": None,    # forma anagrafica della fonte (es. "BUEMI Enrico" / "Buemi Enrico")
        "cognome": None,
        "nome": None,
        "id": None,              # identificativo persona della Camera
        "id_fonte": None,        # "xml" | "link_html" | "inferito_da_nome" | null
        "ruolo": None,
        "gruppo": None,
        "presidente": False,     # True se parla come Presidente di turno
    }
    sp.update(kw)
    return sp


def new_seduta(leg, numero, formato):
    return {
        "legislatura": leg,
        "numero": numero,
        "data": None,
        "data_estesa": None,
        "ramo": "Camera dei deputati",
        "tipo_resoconto": "stenografico",
        "formato_fonte": formato,
        "file_fonte": [],
        "ora_inizio": None,
        "ora_fine": None,
        "presidenze": [],
        "argomenti": [],
        "avvisi": [],
        "dibattiti": [],
        "interventi": [],
    }


# ----------------------------------------------------------------------------
# XML (legislature XV-XVIII)
# ----------------------------------------------------------------------------

SKIP_XML = {"raccoltaVotazioni", "titoloCalendario", "errataCorrige", "gliErrataCorrige", "metadati"}


def xml_text(el, skip_nominativo=True, state=None):
    """Serializza un elemento XHTML in testo semplice (br -> a capo, corsivo marcato)."""
    out = []

    def rec(e):
        tag = e.tag.split("}")[-1]
        if tag == "nominativo" and skip_nominativo:
            out.append("\x04")  # segnaposto del nome
        elif tag == "pagina":
            if state is not None and state.get("pagina_iniziale") is None and not "".join(out).strip():
                state["pagina"] = e.get("numero")
        elif tag == "br":
            out.append("\n")
        else:
            italic = tag == "emphasis" and e.get("type") == "italic"
            if e.text:
                out.append((IT_ON if italic else "") + e.text + (IT_OFF if italic else ""))
            elif italic:
                pass
            for c in e:
                rec(c)
                if c.tail:
                    out.append((IT_ON if italic else "") + c.tail + (IT_OFF if italic else ""))
            if tag in ("p", "lista", "elemento"):
                out.append("\n")

    if el.text:
        out.append(el.text)
    for c in el:
        rec(c)
        if c.tail:
            out.append(c.tail)
    s = "".join(out)
    # chiusure/riaperture adiacenti del corsivo
    s = s.replace(IT_OFF + IT_ON, "")
    return s


class FonteNonValida(Exception):
    pass


def parse_xml_seduta(path, leg):
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise FonteNonValida("XML non valido: %s" % e)
    if root.tag != "seduta" or root.get("numero") is None:
        # es. pagina d'errore del webservice salvata al posto del resoconto
        raise FonteNonValida("il file non contiene un resoconto (radice <%s>): %s"
                             % (root.tag, " ".join("".join(root.itertext()).split())[:120]))
    numero = int(root.get("numero"))
    sed = new_seduta(leg, numero, "xml")
    sed["file_fonte"].append(os.path.basename(path))
    try:
        sed["data"] = "%04d-%02d-%02d" % (int(root.get("anno")), int(root.get("mese")), int(root.get("giorno")))
    except (TypeError, ValueError):
        pass
    md = root.find("metadati")
    if md is not None:
        de = md.findtext("dataEstesa")
        sed["data_estesa"] = de.strip() if de else None
        for arg in md.iter("argomento"):
            atti = [{"tipo": a.get("tipologiaAtto"), "codice": a.get("codiceArgomento")} for a in arg.iter("atto")]
            sed["argomenti"].append({"dibattito_id": arg.get("idDibattito"), "atti": atti})
        gruppi = md.find("gruppi")
        if gruppi is not None and len(gruppi):
            sed["gruppi"] = [{**g.attrib, "nome": (g.text or "").strip()} for g in gruppi]

    ctx = {"pagina": None, "presidenza": None, "dibattito": None, "dibattito_id": None,
           "fase": None, "fase_id": None, "sezione": "resoconto"}

    def handle_intervento(it):
        nom = it.find(".//nominativo")
        sp = new_speaker()
        if nom is not None:
            cn = nom.get("cognomeNome")
            sp["etichetta"] = " ".join((nom.text or "").split()) or None
            sp["cognome_nome"] = cn
            if cn:
                sp["cognome"], sp["nome"] = split_xml_cognome_nome(cn)
            if nom.get("id") and nom.get("id").isdigit():  # a volte id="xxx" (non è un oratore)
                sp["id"] = nom.get("id")
                sp["id_fonte"] = "xml"
        sp["presidente"] = (sp["etichetta"] or "").upper() == "PRESIDENTE"
        carica = it.get("caricaRuolo")
        if carica and carica.lower() != "presidente":
            sp["ruolo"] = carica
        if it.get("siglaGruppo"):
            sp["gruppo"] = it.get("siglaGruppo")

        state = {"pagina": ctx["pagina"], "pagina_iniziale": None}
        paragraphs = []
        for child in it:
            tag = child.tag
            if tag in ("testoXHTML", "interventoVirtuale"):
                paragraphs.append(xml_text(child, state=state))
            elif tag == "pagina":
                ctx["pagina"] = child.get("numero")
            elif tag == "presidenza":
                p = parse_presidenza(xml_text(child))
                if p:
                    ctx["presidenza"] = p["testo"]
                    sed["presidenze"].append(p)
            elif tag == "avviso":
                paragraphs.append(xml_text(child))
            # le pagine dentro il testo aggiornano il contesto
            for pg in child.iter("pagina"):
                ctx["pagina"] = pg.get("numero")
        text = "\n".join(paragraphs)
        # testa dell'intervento (dopo il segnaposto del nome, o all'inizio)
        if "\x04" in text:
            text = text.split("\x04", 1)[1]
        text = text.replace("\x04", "")
        gruppo, ruolo, text = parse_head(text)
        if gruppo and not sp["gruppo"]:
            sp["gruppo"] = gruppo.strip()
        if ruolo and not sp["ruolo"]:
            sp["ruolo"] = ruolo
        text = clean_ws(strip_it(text))
        sed["interventi"].append({
            "n": len(sed["interventi"]) + 1,
            "id_fonte": it.get("id"),
            "sezione": ctx["sezione"],
            "dibattito_id": ctx["dibattito_id"],
            "dibattito": ctx["dibattito"],
            "fase_id": ctx["fase_id"],
            "fase": ctx["fase"],
            "pagina": int(state["pagina"]) if state["pagina"] and str(state["pagina"]).isdigit() else state["pagina"],
            "presidenza": ctx["presidenza"],
            "speaker": sp,
            "testo": text,
        })

    def walk(el):
        for child in el:
            tag = child.tag
            if tag in SKIP_XML:
                continue
            if tag == "pagina":
                ctx["pagina"] = child.get("numero")
            elif tag == "presidenza":
                p = parse_presidenza(xml_text(child))
                txt = clean_ws(strip_it(xml_text(child)))
                ctx["presidenza"] = p["testo"] if p else txt
                if p:
                    sed["presidenze"].append(p)
            elif tag == "avviso":
                t = clean_ws(strip_it(xml_text(child)))
                sed["avvisi"].append(t)
                times_from_avviso(t, sed)
            elif tag == "dibattito":
                tit = child.find("titolo")
                ctx["dibattito"] = clean_ws(strip_it(xml_text(tit))) if tit is not None else None
                ctx["dibattito_id"] = child.get("id")
                ctx["fase"] = ctx["fase_id"] = None
                sed["dibattiti"].append({"id": child.get("id"), "titolo": ctx["dibattito"], "sezione": ctx["sezione"]})
                walk(child)
            elif tag == "fase":
                tit = child.find("titolo")
                ctx["fase"] = clean_ws(strip_it(xml_text(tit))) if tit is not None else None
                ctx["fase_id"] = child.get("id")
                walk(child)
                ctx["fase"] = ctx["fase_id"] = None
            elif tag == "intervento":
                handle_intervento(child)
            elif tag == "allegati":
                ctx["sezione"] = "allegati"
                ctx["dibattito"] = ctx["dibattito_id"] = ctx["fase"] = ctx["fase_id"] = None
                walk(child)
            elif tag == "resoconto":
                walk(child)

    res = root.find("resoconto")
    if res is not None:
        walk(res)
    return sed


# ----------------------------------------------------------------------------
# HTML (legislature XIII-XIV)
# ----------------------------------------------------------------------------

PAGE_RE = re.compile(r"<H5>\s*<HR[^>]*>\s*<CENTER>\s*Pag\.\s*(\w+)\s*</CENTER>\s*<HR[^>]*>\s*</H5>", re.I)
TABLE_RE = re.compile(r"<TABLE\b.*?</TABLE>", re.I | re.S)
P_SPLIT_RE = re.compile(r"<P\b[^>]*>", re.I)
ANCHOR_NAME_RE = re.compile(r'<A\s+NAME\s*=\s*"([^"]*)"', re.I)
ACRONYM_RE = re.compile(r'<ACRONYM\s+title\s*=\s*"([^"]*)"', re.I)
DEPUTATO_RE = re.compile(r"Deputato=0?d(\d+)", re.I)
SEDUTA_HDR_RE = re.compile(r"Seduta\s+n\.\s*(\d+)\s+del\s+(\d{1,2})/(\d{1,2})/(\d{4})", re.I)
SPEAKER_ANCHOR_RE = re.compile(r"^(?P<nome>[^\d]+?)\s+\d+(?:\s+\d+)*\s*$")
NON_SPEAKER_ANCHOR = re.compile(r"^(S?Titolo|Sospensione|Avviso|DOC)", re.I)
TOK = r"[" + UP + r"][" + UP + r"'’`\-]*"
NAME_RE = re.compile(
    r"^(?P<name>PRESIDENTE|" + TOK + r"(?:\s+" + TOK + r"){1,6})(?=\s*(?:[,.:(]|" + IT_ON + r"))"
)
NOT_NAMES = {"PRESIDENZA", "ALLEGATO", "ARTICOLO", "ART", "ORDINE", "VOTAZIONE", "VOTAZIONI",
             "LA", "IL", "LE", "GLI", "CAMERA", "SENATO", "TESTO", "CAPO", "TITOLO", "TABELLA",
             "COMUNICAZIONI", "RISOLUZIONE", "MOZIONE", "INTERPELLANZA", "INTERROGAZIONE",
             "PROPOSTA", "DISEGNO", "SEGUE", "ELENCO", "RESOCONTO", "INDICE", "SEDUTA", "SI", "NO"}


def read_text(path):
    b = open(path, "rb").read()
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("cp1252", errors="replace")


def html_to_text(s):
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<!/?[^>]*>", "", s)
    s = re.sub(r"<BR\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<(I|EM)\b[^>]*>", IT_ON, s, flags=re.I)
    s = re.sub(r"</(I|EM)\s*>", IT_OFF, s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = s.replace("\r", "")
    s = s.replace(IT_OFF + IT_ON, "")
    # elimina marcatori di corsivo vuoti
    s = re.sub(IT_ON + r"(\s*)" + IT_OFF, r"\1", s)
    return s


def is_bold_only(raw):
    """Paragrafo interamente in grassetto (es. 'La seduta comincia alle ...')."""
    r = re.sub(r"<!/?[^>]*>|</?(CENTER|A|P|BR|FONT)\b[^>]*>|<A\s+NAME[^>]*>", "", raw, flags=re.I).strip()
    return bool(re.match(r"^<B>.*</B>\s*\.?$", r, re.I | re.S)) and r.upper().count("<B>") >= 1


def detect_speaker(raw, text, anchors):
    """Ritorna (speaker_dict, testo_residuo) o None."""
    t = text.lstrip()
    m = NAME_RE.match(t)
    person_anchor = None
    for a in anchors:
        if NON_SPEAKER_ANCHOR.match(a):
            continue
        am = SPEAKER_ANCHOR_RE.match(a)
        if am:
            person_anchor = am.group("nome").strip()
            break
    if not m and person_anchor:
        # es. "FRANCESCO STAGNO d'ALCONTRES": accetta il testo fino a [.,(] se coincide con l'ancora
        m2 = re.match(r"^(?P<name>[^.,(:\n" + IT_ON + r"]{2,80}?)(?=\s*(?:[,.:(]|" + IT_ON + r"))", t)
        if m2 and sorted(name_key(m2.group("name")).split()) == sorted(name_key(person_anchor).split()):
            m = m2
    if not m:
        return None
    name = " ".join(m.group("name").split())
    first = name.split()[0]
    if first in NOT_NAMES and name != "PRESIDENTE":
        return None
    if not person_anchor:
        # senza ancora: richiede almeno due token "veri" e che non sembri un titolo in maiuscolo
        toks = name.split()
        if name != "PRESIDENTE" and (len(toks) < 2 or any(len(x) < 2 and x not in ("E",) for x in toks)):
            return None
        if any(tk in NOT_NAMES for tk in toks):
            return None
    rest = t[m.end():]
    if not person_anchor and re.match(r"\s*,\s*da\s", strip_it(rest)):
        return None  # elenco delle petizioni: "MARIO ROSSI, da Roma, chiede..."
    gruppo, ruolo, rest = parse_head(rest)
    sp = new_speaker(etichetta=name, ruolo=ruolo, gruppo=gruppo)
    if name == "PRESIDENTE":
        sp["presidente"] = True
        acr = ACRONYM_RE.search(raw)
        if acr:
            sp["cognome_nome"] = acr.group(1)
            sp["cognome"], sp["nome"] = split_xml_cognome_nome(acr.group(1))
    else:
        if person_anchor and person_anchor.lower() != "presidente":
            sp["cognome_nome"] = person_anchor
            c, n = split_cognome_nome(person_anchor, name)
            sp["cognome"], sp["nome"] = c, n
    dm = DEPUTATO_RE.search(raw)
    if dm:
        sp["id"] = dm.group(1).lstrip("0") or dm.group(1)
        sp["id_fonte"] = "link_html"
    return sp, rest


def section_files(day_dir, leg):
    """{numero_seduta: [file sezioni ordinati]}"""
    out = defaultdict(list)
    for f in glob.glob(os.path.join(day_dir, "s%d_*_s_s*.htm" % leg)):
        m = re.search(r"s%d_(\d+)_s_s(\d+)\.htm$" % leg, f)
        if m:
            out[int(m.group(1))].append((int(m.group(2)), f))
    return {k: [f for _, f in sorted(v)] for k, v in out.items()}


SPRES_URL = "https://leg{leg}.camera.it/_dati/leg{leg}/lavori/stenografici/sed{num:03d}/spres.htm"
USER_AGENT = "Mozilla/5.0 (compatible; parlamento-parser/1.0)"


def spres_path(day_dir, leg, numero):
    return os.path.join(day_dir, "s%d_%03d_spres.htm" % (leg, numero))


def download_spres(jobs, pausa=1.0, timeout=30):
    """
    jobs: lista di (day_dir, leg, numero). Scarica solo i file mancanti, in
    sequenza, con una pausa dopo ogni richiesta. Ritorna un riepilogo.
    """
    todo = [j for j in jobs if not os.path.exists(spres_path(*j))]
    rep = {"gia_presenti": len(jobs) - len(todo), "scaricati": 0, "non_trovati": [], "errori": []}
    if todo:
        print("Download pagine presidenza: %d da scaricare (%d già presenti), ~%d min"
              % (len(todo), rep["gia_presenti"], len(todo) * (pausa + 0.3) // 60 + 1), file=sys.stderr)
    errori_consecutivi = 0
    for k, (day_dir, leg, numero) in enumerate(todo, 1):
        url = SPRES_URL.format(leg=leg, num=numero)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
            if b"PRESIDENZA" in body.upper():
                tmp = spres_path(day_dir, leg, numero) + ".part"
                with open(tmp, "wb") as fh:
                    fh.write(body)
                os.replace(tmp, spres_path(day_dir, leg, numero))
                rep["scaricati"] += 1
            else:
                rep["non_trovati"].append(url)
            errori_consecutivi = 0
        except urllib.error.HTTPError as e:
            (rep["non_trovati"] if e.code == 404 else rep["errori"]).append("%s (%s)" % (url, e.code))
            errori_consecutivi = 0 if e.code == 404 else errori_consecutivi + 1
        except (urllib.error.URLError, OSError) as e:
            rep["errori"].append("%s (%s)" % (url, e))
            errori_consecutivi += 1
        if errori_consecutivi >= 10:
            print("Troppi errori di rete consecutivi: interrompo il download (si riprende al prossimo avvio).",
                  file=sys.stderr)
            break
        if k % 50 == 0:
            print("  presidenze: %d/%d" % (k, len(todo)), file=sys.stderr)
        time.sleep(pausa)
    return rep


SPRES_ITEM_RE = re.compile(
    r"DEL(?:LA)?\s+(?P<carica>VICEPRESIDENTE|PRESIDENTE(?:\s+PROVVISORIO)?)\s*(?:<BR>\s*)*<B>\s*(?P<nome>[^<]+?)\s*</B>",
    re.I)


SPRES_CARICA_RE = re.compile(
    # tollera refusi della fonte ("DELI VICEPRESIDENTE", "PRESIDENTIE")
    r"\bDE\w{0,3}\s+(?P<carica>(?:VICE)?PRESIDENT\w{0,3}(?:\s+PROVVISORIO)?)\b", re.I)


def parse_spres(path):
    """Lista ordinata delle presidenze della seduta: [{'carica','nome'}...] (la prima è quella iniziale)."""
    if not os.path.exists(path):
        return []
    raw = read_text(path)
    i = raw.upper().find("PRESIDENZA")
    if i < 0:
        return []
    # lavora sul testo senza tag: il markup varia (<B> prima o dopo <BR>, <B> mancante...)
    txt = re.sub(r"<BR\s*/?>", " , ", raw[i:], flags=re.I)
    txt = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", txt)).split())
    out = []
    ms = list(SPRES_CARICA_RE.finditer(txt))
    for k, m in enumerate(ms):
        seg = txt[m.end(): ms[k + 1].start() if k + 1 < len(ms) else len(txt)]
        seg = re.sub(r"(?:\s|,|\b(?:indi|E)\b)+$", "", seg, flags=re.I).strip(" ,")
        c = m.group("carica").upper()
        plurale = c.startswith("VICE") and re.match(r"VICEPRESIDENT\w*I$", c.split()[0]) is not None
        carica = ("vicepresidenti" if plurale else "vicepresidente") if c.startswith("VICE") else \
            ("presidente provvisorio" if "PROVVISORIO" in c else "presidente")
        # "DEI VICEPRESIDENTI A, B E C" -> più voci
        nomi = re.split(r"\s*,\s*|\s+E\s+", seg) if carica == "vicepresidenti" else [seg.replace(",", " ")]
        for nome in nomi:
            nome = " ".join(nome.split())
            nome = re.sub(r"^(?:(?:E|indi)\b\s*)+", "", nome, flags=re.I)
            if re.match(r"PROVVISORIO\b", nome, re.I):  # "DEL PRESIDENTE<BR>PROVVISORIO NOME"
                nome = nome[len("PROVVISORIO"):].strip()
                carica = "presidente provvisorio" if carica == "presidente" else carica
            if nome:
                out.append({"carica": "vicepresidente" if carica == "vicepresidenti" else carica, "nome": nome})
    return out


def parse_html_seduta(files, leg, numero, day_dir):
    sed = new_seduta(leg, numero, "html")
    stats = {"paragrafi_non_attribuiti": 0}
    cur = None
    ctx = {"pagina": None, "presidenza": None, "presidenza_nome": None, "dibattito": None,
           "dibattito_id": None, "fase": None, "fase_id": None}
    n_dib = 0

    # indice della seduta (_s.htm): data estesa
    idx = os.path.join(day_dir, "s%d_%03d_s.htm" % (leg, numero))
    if not os.path.exists(idx):
        idx = os.path.join(day_dir, "s%d_%d_s.htm" % (leg, numero))
    if os.path.exists(idx):
        it = html_to_text(read_text(idx))
        m = re.search(r"Seduta di\s+([a-zà-ù]+\s+\d{1,2}\s+[a-zà-ù]+\s+\d{4})", strip_it(it), re.I)
        if m:
            sed["data_estesa"] = " ".join(m.group(1).split())
        m = re.search(r"\((continuata[^)]*)\)", strip_it(it), re.I)
        if m:
            sed["nota"] = " ".join(m.group(1).split())

    # presidenze dalla pagina "spres": la prima vale fino al primo cambio indicato nel testo
    spres = parse_spres(spres_path(day_dir, leg, numero))
    if spres:
        sed["presidenze_spres"] = spres
        ctx["presidenza"] = "PRESIDENZA DEL %s %s" % (spres[0]["carica"].upper(), spres[0]["nome"])
        ctx["presidenza_nome"] = spres[0]["nome"]
        ctx["presidenza_fonte"] = "spres"

    def close():
        nonlocal cur
        if cur is not None:
            cur["testo"] = clean_ws(strip_it(cur["testo"]))
            sed["interventi"].append(cur)
        cur = None

    for f in files:
        sed["file_fonte"].append(os.path.basename(f))
        raw = read_text(f)
        hm = SEDUTA_HDR_RE.search(raw)
        if hm and not sed["data"]:
            sed["data"] = "%04d-%02d-%02d" % (int(hm.group(4)), int(hm.group(3)), int(hm.group(2)))
            am = re.search(r"\((antimeridiana|pomeridiana|notturna|mattutina|serale)\)", raw[hm.end():hm.end() + 200], re.I)
            if am:
                sed["denominazione"] = am.group(1).lower()
        # rimuove intestazione e tabelle di navigazione
        tables = list(TABLE_RE.finditer(raw))
        if tables:
            body = raw[tables[0].end():]
            body = TABLE_RE.sub("", body)
        else:
            body = raw
        body = re.sub(r"</?BODY[^>]*>|</?HTML>", "", body, flags=re.I)
        body = PAGE_RE.sub(lambda mm: "\x01PAG%s\x01" % mm.group(1), body)

        for chunk in P_SPLIT_RE.split(body):
            # pagine: quelle prima del testo aggiornano la pagina d'inizio del paragrafo
            after_page_break = False
            pieces = re.split(r"\x01PAG(\w+)\x01", chunk)
            # pieces: [txt, pag, txt, pag, txt ...]
            lead_pages = []
            j = 0
            while j < len(pieces):
                if j % 2 == 1:
                    lead_pages.append(pieces[j])
                    j += 1
                    continue
                if html_to_text(pieces[j]).strip():
                    break
                j += 1
            if lead_pages:
                ctx["pagina"] = lead_pages[-1]
                after_page_break = True
            chunk_html = re.sub(r"\x01PAG\w+\x01", " ", chunk)
            later_pages = [pieces[k] for k in range(1, len(pieces), 2)][len(lead_pages):]

            text = html_to_text(chunk_html)
            text = re.sub(r"^\s*(?:\.\.\.|…)\s*", "", text)
            if "PRESIDENZA" in text and not parse_presidenza(" ".join(strip_it(text).split())):
                kept = []
                for line in text.split("\n"):
                    pres = parse_presidenza(line)
                    if pres:
                        ctx["presidenza"] = pres["testo"]
                        ctx["presidenza_nome"] = pres["nome"]
                        ctx["presidenza_fonte"] = "testo"
                        sed["presidenze"].append(pres)
                    else:
                        kept.append(line)
                text = "\n".join(kept)
            plain = " ".join(strip_it(text).split())
            anchors = ANCHOR_NAME_RE.findall(chunk_html)

            if not plain:
                if later_pages:
                    ctx["pagina"] = later_pages[-1]
                continue
            if plain in ("...", "…"):
                continue

            # Titoli (dibattito / fase)
            tit = next((a for a in anchors if re.match(r"^S?Titolo", a)), None)
            if tit:
                close()
                if tit.startswith("STitolo"):
                    ctx["fase"] = plain
                    ctx["fase_id"] = tit.split()[0]
                else:
                    n_dib += 1
                    ctx["dibattito"] = plain
                    ctx["dibattito_id"] = tit.split()[0]
                    ctx["fase"] = ctx["fase_id"] = None
                    sed["dibattiti"].append({"id": ctx["dibattito_id"], "titolo": plain, "sezione": "resoconto"})
            else:
                pres = parse_presidenza(plain)
                if pres:
                    ctx["presidenza"] = pres["testo"]
                    ctx["presidenza_nome"] = pres["nome"]
                    ctx["presidenza_fonte"] = "testo"
                    sed["presidenze"].append(pres)
                elif any(a.startswith("Sospensione") for a in anchors) or is_bold_only(chunk_html):
                    close()
                    sed["avvisi"].append(plain)
                    times_from_avviso(plain, sed)
                else:
                    det = detect_speaker(chunk_html, text, anchors)
                    if det:
                        close()
                        sp, rest = det
                        if sp["presidente"] and not sp["cognome_nome"] and ctx["presidenza_nome"]:
                            sp["nome_da_presidenza"] = ctx["presidenza_nome"]
                            sp["presidenza_fonte"] = ctx.get("presidenza_fonte")
                        cur = {
                            "n": len(sed["interventi"]) + 1,
                            "id_fonte": next((a for a in anchors if SPEAKER_ANCHOR_RE.match(a)
                                              and not NON_SPEAKER_ANCHOR.match(a)), None),
                            "sezione": "resoconto",
                            "dibattito_id": ctx["dibattito_id"],
                            "dibattito": ctx["dibattito"],
                            "fase_id": ctx["fase_id"],
                            "fase": ctx["fase"],
                            "pagina": int(ctx["pagina"]) if ctx["pagina"] and ctx["pagina"].isdigit() else ctx["pagina"],
                            "presidenza": ctx["presidenza"],
                            "speaker": sp,
                            "testo": rest,
                        }
                    elif cur is not None:
                        prev = strip_it(cur["testo"]).rstrip()
                        sep = " " if (after_page_break and prev and prev[-1] not in ".!?:;)»\"") else "\n"
                        cur["testo"] += sep + text
                    else:
                        stats["paragrafi_non_attribuiti"] += 1
                        # testo senza oratore (calendari, errata, testi allegati...)
                        sed.setdefault("testi_non_attribuiti", []).append(
                            {"dibattito_id": ctx["dibattito_id"], "dibattito": ctx["dibattito"],
                             "pagina": ctx["pagina"], "testo": clean_ws(strip_it(text))})
                        times_from_avviso(plain, sed)
            if later_pages:
                ctx["pagina"] = later_pages[-1]
        close()  # ogni file di sezione inizia con un titolo: l'intervento si chiude a fine file
    close()
    sed["statistiche_parser"] = stats
    return sed


# ----------------------------------------------------------------------------
# Giorno
# ----------------------------------------------------------------------------


def finalize_seduta(sed):
    if not sed.get("data_estesa") and sed.get("data"):
        y, m, d = map(int, sed["data"].split("-"))
        import datetime
        wd = GIORNI_SETTIMANA[datetime.date(y, m, d).weekday()]
        mese = [k for k, v in MESI.items() if v == m][0]
        sed["data_estesa"] = "%s %d %s %d" % (wd, d, mese, y)
    if not sed.get("data") and sed.get("data_estesa"):
        sed["data"] = parse_data_estesa(sed["data_estesa"])
    sed["n_interventi"] = len(sed["interventi"])
    # rimuove intestazioni vuote
    for i in sed["interventi"]:
        sp = i["speaker"]
        if sp.get("cognome"):
            sp["cognome"] = title_case_name(sp["cognome"]) if sp["cognome"].isupper() else sp["cognome"]
    # ordine chiavi: interventi in fondo
    inter = sed.pop("interventi")
    sed["interventi"] = inter
    return sed


def parse_day(day_dir, leg):
    sedute = []
    if leg >= 15:
        for f in sorted(glob.glob(os.path.join(day_dir, "s%d_*.xml" % leg))):
            if not re.search(r"s%d_\d+\.xml$" % leg, f):
                continue
            try:
                sedute.append(finalize_seduta(parse_xml_seduta(f, leg)))
            except FonteNonValida as e:
                print("ATTENZIONE: %s ignorato (%s)" % (f, e), file=sys.stderr)
    else:
        for num, files in sorted(section_files(day_dir, leg).items()):
            sedute.append(finalize_seduta(parse_html_seduta(files, leg, num, day_dir)))
    sedute.sort(key=lambda s: s["numero"])
    return sedute


def day_doc(day_dir, leg, sedute):
    day = os.path.basename(day_dir.rstrip("/"))
    return {
        "legislatura": leg,
        "ramo": "Camera dei deputati",
        "giorno": "%s-%s-%s" % (day[:4], day[4:6], day[6:8]),
        "cartella": day,
        "parser_versione": PARSER_VERSION,
        "n_sedute": len(sedute),
        "n_interventi": sum(len(s["interventi"]) for s in sedute),
        "sedute": sedute,
    }


def out_path(day_dir, out_root=None, root=None):
    day = os.path.basename(day_dir.rstrip("/"))
    if out_root:
        rel = os.path.relpath(day_dir, root)
        d = os.path.join(out_root, rel)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, day + ".json")
    return os.path.join(day_dir, day + ".json")


def worker(args):
    day_dir, leg, out_root, root = args
    try:
        sedute = parse_day(day_dir, leg)
    except Exception as e:  # noqa
        return {"day": day_dir, "error": "%s: %s" % (type(e).__name__, e)}
    if not sedute:
        return {"day": day_dir, "skipped": True}
    doc = day_doc(day_dir, leg, sedute)
    p = out_path(day_dir, out_root, root)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    # fatti nome -> id per l'inferenza
    facts = []
    names = []
    for s in sedute:
        for i in s["interventi"]:
            sp = i["speaker"]
            if sp["id"] and sp["cognome"] and sp["nome"]:
                facts.append((leg, sp["cognome"], sp["nome"], sp["id"]))
            elif sp["cognome"] and sp["nome"]:
                names.append((leg, sp["cognome"], sp["nome"]))
    return {"day": day_dir, "path": p, "sedute": len(sedute),
            "interventi": doc["n_interventi"],
            "senza_nome": sum(1 for s in sedute for i in s["interventi"]
                              if not i["speaker"]["cognome_nome"] and not i["speaker"].get("nome_da_presidenza")),
            "non_attribuiti": sum(s.get("statistiche_parser", {}).get("paragrafi_non_attribuiti", 0) for s in sedute),
            "facts": facts, "names": names}


# ----------------------------------------------------------------------------
# Inferenza ID (XIII-XIV) per nome
# ----------------------------------------------------------------------------


def build_index(facts):
    """Indici: (cognome,nome)->ids  e  'nome cognome'->set((cognome,nome))."""
    by_cn = defaultdict(set)
    by_cn_leg = defaultdict(set)
    disp = defaultdict(set)
    for leg, c, n, i in facts:
        k = (name_key(c), name_key(n))
        by_cn[k].add(i)
        by_cn_leg[(leg,) + k].add(i)
        disp[name_key(n + " " + c)].add((c, n))
    return by_cn, by_cn_leg, disp


_IDX = None


def _init_infer(idx):
    global _IDX
    _IDX = idx


def infer_worker(path):
    by_cn, by_cn_leg, disp, disp_all = _IDX
    doc = json.load(open(path, encoding="utf-8"))
    leg = doc["legislatura"]
    changed = 0
    for s in doc["sedute"]:
        for i in s["interventi"]:
            sp = i["speaker"]
            # PRESIDENTE senza nome: usa l'intestazione "PRESIDENZA DEL ... NOME COGNOME"
            npres = sp.get("nome_da_presidenza") if sp["presidente"] else sp["etichetta"]
            if not sp["cognome"] and npres:
                cands = disp_all.get(name_key(npres), set())
                if len(cands) == 1:
                    c, n = next(iter(cands))
                    sp["cognome"], sp["nome"] = c, n
                    sp["cognome_nome"] = "%s %s" % (c, n)
                    sp["nome_risolto_da"] = ("presidenza_" + (sp.get("presidenza_fonte") or "testo")) \
                        if sp["presidente"] else "etichetta"
                    changed += 1
            if sp["id"] or not sp["cognome"] or not sp["nome"]:
                continue
            k = (name_key(sp["cognome"]), name_key(sp["nome"]))
            ids = by_cn_leg.get((leg,) + k) or by_cn.get(k)
            if ids and len(ids) == 1:
                sp["id"] = next(iter(ids))
                sp["id_fonte"] = "inferito_da_nome"
                changed += 1
    if changed:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
    return changed


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera"))
    ap.add_argument("--leg", type=int, nargs="*", default=[13, 14, 15, 16, 17, 18])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="massimo numero di giorni per legislatura (test)")
    ap.add_argument("--days", nargs="*", help="solo questi giorni (YYYYMMDD)")
    ap.add_argument("--no-infer-ids", action="store_true", help="non dedurre gli ID mancanti dai nomi")
    ap.add_argument("--no-download", action="store_true",
                    help="non scaricare le pagine di presidenza (XIII-XIV); usa solo quelle già presenti")
    ap.add_argument("--solo-download", action="store_true", help="scarica le pagine di presidenza e termina")
    ap.add_argument("--pausa", type=float, default=1.0, help="secondi di attesa dopo ogni download (default 1)")
    ap.add_argument("--out", help="scrive i JSON in questa cartella (stessa struttura) invece che nelle cartelle dei giorni")
    a = ap.parse_args()

    tasks = []
    for leg in a.leg:
        base = os.path.join(a.root, "repubblica_%d" % leg)
        days = sorted(d for d in os.listdir(base)
                      if re.fullmatch(r"\d{8}", d) and os.path.isdir(os.path.join(base, d)))
        if a.days:
            days = [d for d in days if d in a.days]
        if a.limit:
            days = days[: a.limit]
        tasks += [(os.path.join(base, d), leg, a.out, a.root) for d in days]

    if not a.no_download:
        jobs = [(day_dir, leg, num) for day_dir, leg, _, _ in tasks if leg in (13, 14)
                for num in sorted(section_files(day_dir, leg))]
        if jobs:
            r = download_spres(jobs, pausa=a.pausa)
            print("Presidenze: %d già presenti, %d scaricate, %d non trovate, %d errori"
                  % (r["gia_presenti"], r["scaricati"], len(r["non_trovati"]), len(r["errori"])))
            for x in (r["non_trovati"] + r["errori"])[:20]:
                print("  ", x)
    if a.solo_download:
        return

    facts, names, written, errors, skipped = [], [], [], [], 0
    tot_int = senza_nome = non_attr = 0
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(worker, tasks, chunksize=4), 1):
            if "error" in r:
                errors.append(r)
            elif r.get("skipped"):
                skipped += 1
            else:
                written.append(r["path"])
                facts += r["facts"]
                names += r["names"]
                tot_int += r["interventi"]
                senza_nome += r["senza_nome"]
                non_attr += r["non_attribuiti"]
            if k % 200 == 0:
                print("  %d/%d giorni..." % (k, len(tasks)), file=sys.stderr)

    print("Giorni: %d  scritti: %d  senza resoconto d'Aula: %d  errori: %d" %
          (len(tasks), len(written), skipped, len(errors)))
    print("Interventi: %d  (senza nome prima della deduzione per nome: %d; paragrafi non attribuiti: %d)" %
          (tot_int, senza_nome, non_attr))
    for e in errors[:20]:
        print("  ERRORE", e["day"], e["error"])

    if not a.no_infer_ids and written:
        # indice nome->id da tutte le legislature con ID (XML e link HTML)
        all_facts = facts
        if set(a.leg) != {13, 14, 15, 16, 17, 18}:
            print("Attenzione: l'inferenza degli ID usa solo le legislature elaborate in questa esecuzione.")
        by_cn, by_cn_leg, disp = build_index(all_facts)
        # per 'PRESIDENTE' nelle XIII-XIV serve anche l'indice dei nomi senza ID
        disp_all = defaultdict(set)
        for k, v in disp.items():
            disp_all[k] |= v
        for leg, c, n in names:
            disp_all[name_key(n + " " + c)].add((c, n))
        # chiavi ambigue per accenti/maiuscole: tieni una sola forma per (cognome, nome) normalizzati
        for k, v in list(disp_all.items()):
            uniq = {}
            for c, n in sorted(v):
                uniq.setdefault((name_key(c), name_key(n)), (c, n))
            disp_all[k] = set(uniq.values())
        idx = (by_cn, by_cn_leg, disp, disp_all)
        targets = [p for p in written if re.search(r"repubblica_1[34]", p)]
        changed = 0
        with Pool(a.workers, initializer=_init_infer, initargs=(idx,)) as pool:
            for c in pool.imap_unordered(infer_worker, targets, chunksize=8):
                changed += c
        print("ID/nomi dedotti per nome: %d interventi aggiornati" % changed)


if __name__ == "__main__":
    main()
