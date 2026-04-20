from graph import build_graph

app = build_graph()

def ask(question, thread_id="1"):
    state = {
        "question": question,
        "messages": [],
        "eval_retries": 0
    }

    result = app.invoke(state)
    return result["answer"]