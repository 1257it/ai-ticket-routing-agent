import streamlit as st
import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("AI Ticket Classifier")

text = st.text_input("Enter Ticket")

if st.button("Classify"):

    vec = vectorizer.transform([text])
    pred = model.predict(vec)

    st.write("Category:", pred[0])