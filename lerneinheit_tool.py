# Tool "Lerneinheit laden" für den adaptiven Lern-Bot (Idee aus der Fallstudie von Frau Wenige)
# Der Bot wählt passend zu Thema und Niveau eine Lerneinheit und zeigt sie direkt im Chat an.
import json
from langchain_core.tools import tool

# Alle Lerneinheiten mit Thema, Schwierigkeit und Lumi-Link
LERNEINHEITEN = {
    "LE1": {"titel": "LE1: Wie funktionieren LLMs?", "niveau": "einfach",
            "themen": "Grundlagen, Training, Tokens, Embeddings, Transformer, Attention, nächstes Wort",
            "run": "Fu66cH"},
    "LE2": {"titel": "LE2: Probleme von LLMs", "niveau": "mittel",
            "themen": "Halluzination, Datenschutz, DSGVO, Urheberrecht",
            "run": "kicrHr"},
    "LE3": {"titel": "LE3: Wofür nutzt shmz.wear KI?", "niveau": "mittel",
            "themen": "Workflow, RAG, KI-Agent, Prompt Injection",
            "run": "QKDnlw"},
    "LE4": {"titel": "LE4: Fahrstunde mit Langdock und n8n", "niveau": "schwer",
            "themen": "Langdock-Assistent bauen, guter Prompt, n8n-Workflow, welche Daten erlaubt sind",
            "run": ""},  # hier den Lumi-Run-Code von LE4 eintragen
}


@tool
def lerneinheit_laden(lerneinheit: str) -> str:
    """Öffnet eine Lerneinheit direkt im Chat.
    lerneinheit: "LE1", "LE2", "LE3" oder "LE4".
    LE1 = einfach (Grundlagen: Tokens, Embeddings, Transformer, Attention).
    LE2 = mittel (Halluzination, Datenschutz, Urheberrecht).
    LE3 = mittel (Workflow, RAG, KI-Agent, Prompt Injection).
    LE4 = schwer (Langdock und n8n selbst nutzen)."""
    key = lerneinheit.strip().upper().replace(" ", "")
    le = LERNEINHEITEN.get(key)
    if le is None:
        return json.dumps({"fehler": "Diese Lerneinheit gibt es nicht. Erlaubt: LE1, LE2, LE3, LE4."})
    if not le["run"]:
        return json.dumps({"fehler": f"{le['titel']} ist noch nicht online."})
    return json.dumps({"lerneinheit": key, "titel": le["titel"], "niveau": le["niveau"],
                       "url": f"https://app.lumi.education/run/{le['run']}",
                       "embed": f"https://app.lumi.education/api/v1/run/{le['run']}/embed"},
                      ensure_ascii=False)