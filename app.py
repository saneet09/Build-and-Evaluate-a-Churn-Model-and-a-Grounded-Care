import json
from pathlib import Path
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import SYSTEM_PROMPT, answer_question, build_chunks, embed_chunks

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_rag_store():
    choice_path = ROOT / "outputs/rag_choice.json"
    with open(choice_path, encoding="utf-8") as f:
        cfg = json.load(f)
    articles_df = pd.read_csv(ROOT / "data/kb_articles.csv")
    strategy = cfg["strategy"]
    chunks = build_chunks(articles_df, strategy)
    vecs = embed_chunks(chunks)
    return cfg, chunks, vecs


def main() -> None:
    st.title("Airtel Care Assistant Console")

    if "history" not in st.session_state:
        st.session_state.history = []

    cfg, chunks, vecs = load_rag_store()

    st.text_input("Ask the care desk", key="question")
    ask_clicked = st.button("Ask", key="ask")

    if ask_clicked:
        q = st.session_state.get("question", "")
        decision = guard(q)
        if decision != "allow":
            msg = f"Blocked: {decision}"
            st.warning(msg)
            st.session_state.history.append({"question": q, "outcome": msg})
        else:
            ans = answer_question(
                q,
                chunks,
                vecs,
                k=int(cfg["k"]),
                threshold=float(cfg["threshold"]),
                system_prompt=SYSTEM_PROMPT,
            )
            if ans in (FALLBACK, REFUSAL):
                st.error(ans)
            else:
                st.success(ans)
            st.session_state.history.append({"question": q, "outcome": ans})

    st.sidebar.markdown("### Session History")
    for item in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {item['question']}  \n**A:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()