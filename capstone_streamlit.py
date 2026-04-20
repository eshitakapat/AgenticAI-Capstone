import streamlit as st
from agent import ask

st.title("🛒 Smart Retail AI Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.text_input("Ask something:")

if user_input:
    response = ask(user_input)

    st.session_state.messages.append(("You", user_input))
    st.session_state.messages.append(("Bot", response))

for sender, msg in st.session_state.messages:
    st.write(f"**{sender}:** {msg}")

if st.button("New Conversation"):
    st.session_state.messages = []