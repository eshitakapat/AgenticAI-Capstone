from tools import get_current_time
from sentence_transformers import SentenceTransformer
import chromadb

# ---------------- SETUP ----------------
embedder = SentenceTransformer('all-MiniLM-L6-v2')

chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="products")

docs = [
    ("Milk", "Milk costs ₹60 per litre. Current stock is 20 units."),
    ("Rice", "Rice costs ₹50 per kg. Current stock is 5 units. Low stock."),
    ("Bread", "Bread costs ₹40 per packet. Stock is 15 units."),
    ("Eggs", "Eggs cost ₹6 each. Stock is 100 units."),
    ("Oil", "Cooking oil costs ₹120 per litre. Stock is 8 units."),
    ("Sugar", "Sugar costs ₹45 per kg. Stock is 25 units."),
    ("Salt", "Salt costs ₹20 per packet. Stock is 30 units."),
    ("Biscuits", "Biscuits cost ₹10 per packet. Stock is 50 units."),
    ("Soap", "Soap costs ₹30 per piece. Stock is 40 units."),
    ("Shampoo", "Shampoo costs ₹5 sachet. Stock is 60 units.")
]

for i, (topic, text) in enumerate(docs):
    collection.add(
        documents=[text],
        metadatas=[{"topic": topic}],
        ids=[f"id_{i}"]
    )

# ---------------- NODES ----------------

def memory_node(state):
    msgs = state.get("messages", [])
    msgs.append(state["question"])
    return {**state, "messages": msgs[-6:]}

def router_node(state):
    q = state["question"].lower()

    if "time" in q or "date" in q:
        route = "tool"
    elif "previous" in q or "earlier" in q:
        route = "skip"
    else:
        route = "retrieve"

    return {**state, "route": route}

def retrieval_node(state):
    results = collection.query(
        query_texts=[state["question"]],
        n_results=3
    )

    retrieved = "\n".join(results["documents"][0])
    sources = [m["topic"] for m in results["metadatas"][0]]

    return {**state, "retrieved": retrieved, "sources": sources}

def skip_node(state):
    return {**state, "retrieved": "", "sources": []}

def tool_node(state):
    result = get_current_time()
    return {**state, "tool_result": result}

def answer_node(state):
    if state["route"] == "tool":
        answer = state["tool_result"]
    elif state["retrieved"]:
        answer = f"Based on data:\n{state['retrieved']}"
    else:
        answer = "I don't know based on available data."

    return {**state, "answer": answer}

def eval_node(state):
    # simple fake scoring (keeps it working)
    score = 1.0 if state["retrieved"] else 0.5
    retries = state.get("eval_retries", 0)

    return {
        **state,
        "faithfulness": score,
        "eval_retries": retries + 1
    }

def save_node(state):
    msgs = state.get("messages", [])
    msgs.append(state["answer"])
    return {**state, "messages": msgs}