"""Offline Streamlit care desk console grounded in the help-centre articles."""
import json

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL, hash_embed, mock_answer
from rag import build_chunks, make_prompt, rank_chunks


@st.cache_resource
def load_store():
    articles = pd.read_csv("data/kb_articles.csv", dtype=str, keep_default_na=False)
    choice = json.load(open("outputs/rag_choice.json", encoding="utf-8"))
    chunks = build_chunks(articles)[choice["strategy"]]
    embeddings = [hash_embed(c["text"]) for c in chunks]
    return chunks, embeddings, choice


def answer_question(question, chunks, embeddings, choice):
    order, sims = rank_chunks(chunks, embeddings, hash_embed(question))
    if sims[order[0]] < choice["threshold"]:
        return FALLBACK
    texts = [chunks[i]["text"] for i in order[:choice["k"]]]
    return mock_answer(make_prompt(texts, question))


def main():
    st.title("Airtel Care Desk")
    chunks, embeddings, choice = load_store()
    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            st.warning("Blocked: " + decision)
            outcome = "Blocked: " + decision
        else:
            answer = answer_question(question, chunks, embeddings, choice)
            if answer in (FALLBACK, REFUSAL):
                st.error(answer)
            else:
                st.success(answer)
            outcome = answer
        st.session_state.history.append({"question": question, "outcome": outcome})

    for i, item in enumerate(st.session_state.history):
        st.sidebar.markdown("**Q%d:** %s" % (i + 1, item["question"]))
        st.sidebar.markdown(item["outcome"])
        st.sidebar.divider()


if __name__ == "__main__":
    main()
