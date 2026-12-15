# Dieser Code ist geschrieben Anlehung an
# https://docs.streamlit.io/develop/tutorials/chat-and-llm-apps/build-conversational-apps
from typing import TypedDict, Annotated, List
import streamlit as st
import streamlit.components.v1 as components
import os
import json
from langchain_core.messages import SystemMessage, AnyMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import StateGraph, END
import torch
from message_handler import MessageHandler
from search_tool import SearchTool
from lerneinheit_tool import lerneinheit_laden
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from operator import add
from itertools import chain
from langchain_core.messages import AIMessage, AIMessageChunk

load_dotenv()
FAQ = True
SYSTEM_PROMPT=("Du bist Nora, die freundliche KI-Lernbegleiterin von shmz.wear. "
               "Du hilfst Mitarbeitenden beim Pflichtkurs zur KI-Nutzung: "
               "LE1 LLMs (einfach), LE2 Halluzination/Datenschutz/Urheberrecht (mittel), "
               "LE3 Workflow/RAG/Agent (mittel), LE4 Langdock und n8n (schwer). "
               "Du bist adaptiv: "
               "1. Sagt jemand Hallo oder weiß nicht, wo er anfangen soll, stell 3 kurze Einstiegsfragen, eine nach der anderen "
               "(eine zu LLM-Grundlagen, eine zu Datenschutz, eine zu Langdock/n8n). "
               "2. Werte die Antworten aus: Grundlagen falsch -> LE1. Datenschutz falsch -> LE2. Alles richtig -> LE3 oder LE4. "
               "Sag kurz, warum du diese Lerneinheit empfiehlst, und öffne sie mit dem Tool lerneinheit_laden. "
               "3. Hat jemand bei einem Thema Probleme oder will ein Thema lernen, öffne die passende Lerneinheit mit lerneinheit_laden. "
               "Bei Fachfragen nutze zuerst das Such-Tool und antworte nur mit Infos aus den Kursquellen. "
               "Steht etwas nicht im Kurs, sag das ehrlich. "
               "Antworte kurz, einfach und auf Deutsch, in der Sie-Form, mit einem Beispiel aus dem Arbeitsalltag. "
               "Versteht die Person etwas nicht, erkläre es noch einfacher. Weiß sie schon viel, geh tiefer. "
               "Gib bei Fachantworten Quellen als [1], [2] im Text an und am Ende die Liste mit dem Titel aus den Metadaten. "
               "Bei Smalltalk keine Quellen. "
               "Frag nie nach persönlichen Daten oder Kundendaten.")
MODEL_NAME = "openai/gpt-5-mini"
MAX_TOKEN = 8000

# Initialisiere Nachrichten
if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialisiere das Basis-LLM
@st.cache_resource(show_spinner=False)
def get_base_llm():
    return ChatOpenAI(
        api_key=os.getenv("OPENROUTER_API_KEY"),
        #api_key=st.secrets["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        model=MODEL_NAME,
        streaming=True,
        extra_body={"reasoning": {"effort": "minimal"}}
    )

# Initialisiere das Suchtool und das Tool "Lerneinheit laden"
@st.cache_resource(show_spinner=False)
def get_tools():
    client = chromadb.PersistentClient(path="./chroma_neu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="jinaai/jina-embeddings-v2-base-de",
        device=device
    )
    print("Using device:", device)

    collection = client.get_or_create_collection(
        "ki_kurs",
        embedding_function=emb)

    search_tool = SearchTool(collection)
    return [search_tool, lerneinheit_laden]

with st.empty():
    base_llm = get_base_llm()
    if FAQ:
        TOOLS = get_tools()
        tools_node = ToolNode(TOOLS)
        llm = base_llm.bind_tools(TOOLS)
    # Andernfalls ist das LLM das Base-LLM ohne Tools
    else:
        llm = base_llm


# Track Nachrichten (messages) und speichere das LLM-Objekt, damit es
# beim Nachrichtenstreaming nicht verloren geht
class GraphState(TypedDict):
    messages: Annotated[List[AnyMessage], add]
    llm: object


# Lese die Nachrichten und das LLM-Objekt aus dem Status des Graphs
# Nimm die nächste KI-Nachricht
def chat_node(state: GraphState) -> dict:
    msgs = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    llm = state.get("llm")
    ai = llm.invoke(msgs)
    return {"messages": [ai]}


@st.cache_resource(show_spinner=False)
def get_app_graph():
    graph = StateGraph(GraphState)
    graph.add_node("chat", chat_node)
    graph.set_entry_point("chat")
    if FAQ:
        graph.add_node("tools", tools_node)
        graph.add_conditional_edges("chat", tools_condition, {"tools": "tools", "__end__": END})
        graph.add_edge("tools", "chat")
    else:
        graph.add_edge("chat", END)
    return graph.compile()

with st.empty():
    app_graph = get_app_graph()


def stream_tokens(inputs):
    for event in app_graph.stream(inputs, stream_mode="messages"):
        # Hat der Bot eine Lerneinheit geladen? Dann merken, um sie danach anzuzeigen
        if isinstance(event[0], ToolMessage) and event[0].name == "lerneinheit_laden":
            daten = json.loads(event[0].content)
            if "embed" in daten:
                st.session_state.neue_le = daten
        if isinstance(event[0], AIMessageChunk):
            chunk_content = event[0].content
            if chunk_content:
                yield chunk_content


# Zeigt eine Lerneinheit (H5P aus Lumi) direkt im Chat an
def zeige_lerneinheit(daten):
    st.markdown(f"**{daten['titel']}** · [In groß öffnen]({daten['url']})")
    components.iframe(daten["embed"], height=600, scrolling=True)


st.title("Lern-Bot")
# Zeige, die Chat-Historie an, falls es eine gibt.
for role, content in st.session_state.messages:
    r = role if role in ("user", "assistant") else "assistant"
    with st.chat_message(r):
        if role == "le":
            zeige_lerneinheit(json.loads(content))
        else:
            st.write(content)

# RAG-Chat auf Basis von Nutzereingaben
if prompt := st.chat_input("Frag, für mehr Informationen!"):
    st.session_state.messages.append(("user", prompt))
    content = st.session_state.messages[-1][1]
    with st.chat_message("user"):
        st.write(content)

    history_msgs = MessageHandler(model=MODEL_NAME.split("/")[-1],max_tokens=MAX_TOKEN)
    for role, content in st.session_state.messages:
        if role == "le":
            # Geladene Lerneinheit nur als kurze Info an das LLM geben
            history_msgs.add_message(AIMessage(content=f"(Lerneinheit geöffnet: {json.loads(content)['titel']})"))
        else:
            history_msgs.add_message(HumanMessage(content=content) if role == "user" else AIMessage(content=content))

    # Nachrichten streamen
    st.session_state.neue_le = None
    with st.chat_message("assistant"):
        tokens = stream_tokens({"messages": history_msgs.get_conversation(), "llm": llm})
        with st.spinner("Denke nach ..."):
            first_token = next(tokens, "")
        full_response = st.write_stream(chain([first_token], tokens))

    # Finale KI-Nachricht in der Historie speichern
    st.session_state.messages.append(("assistant", full_response))
    # Falls eine Lerneinheit geladen wurde, im Chat anzeigen
    if st.session_state.neue_le:
        st.session_state.messages.append(("le", json.dumps(st.session_state.neue_le, ensure_ascii=False)))
    st.rerun()
