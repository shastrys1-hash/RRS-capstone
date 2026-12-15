import json
import pandas as pd
import streamlit as st
from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import RagIndex


@st.cache_resource
def load_rag_and_config():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        cfg = json.load(f)
    kb_df = pd.read_csv("data/kb_articles.csv")
    index = RagIndex(kb_df, strategy=cfg["strategy"])
    return index, cfg


st.title("Airtel Customer Care Desk")

if "history" not in st.session_state:
    st.session_state.history = []

rag_index, rag_cfg = load_rag_and_config()

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        msg = f"Blocked: {decision}"
        st.warning(msg)
        st.session_state.history.append({"question": question, "outcome": msg})
    else:
        ans = rag_index.answer(
            question,
            k=int(rag_cfg["k"]),
            threshold=float(rag_cfg["threshold"]),
        )
        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
        else:
            st.success(ans)
        st.session_state.history.append({"question": question, "outcome": ans})

st.sidebar.header("Session History")
for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
    st.sidebar.divider()