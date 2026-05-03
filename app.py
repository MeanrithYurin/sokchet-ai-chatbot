import streamlit as st
import pickle
import pandas as pd
import os
from datetime import datetime
import matplotlib.pyplot as plt

# Load ML model
with open("mental_health_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


# Supportive responses
responses = {
    "happy": "That is great to hear. Keep doing what makes you feel positive today.",
    "normal": "It is okay to have a normal day. Try to do one small thing that makes you feel good.",
    "stress": "It sounds like you are under pressure. Try taking a short break, breathing slowly, and doing one task at a time.",
    "sad": "I am sorry you feel this way. You can try talking to someone you trust, resting, or writing down your feelings.",
    "anxious": "It sounds like you are worried. Try slow breathing, focus on what you can control, and take one small step first."
}

khmer_responses = {
    "happy": "ល្អណាស់! សូមបន្តធ្វើអ្វីដែលធ្វើឱ្យអ្នកមានអារម្មណ៍ល្អ។",
    "normal": "មិនអីទេ បើថ្ងៃនេះមានអារម្មណ៍ធម្មតា។ សាកធ្វើអ្វីតូចមួយដែលធ្វើឱ្យអ្នកសប្បាយ។",
    "stress": "ស្តាប់ទៅដូចជាអ្នកកំពុងមានសម្ពាធ។ សាកសម្រាកបន្តិច ដកដង្ហើមយឺតៗ ហើយធ្វើការម្តងមួយៗ។",
    "sad": "ខ្ញុំសោកស្តាយដែលអ្នកមានអារម្មណ៍បែបនេះ។ សាកនិយាយជាមួយមនុស្សដែលអ្នកទុកចិត្ត ឬសរសេរអារម្មណ៍របស់អ្នកចេញ។",
    "anxious": "ស្តាប់ទៅដូចជាអ្នកកំពុងព្រួយបារម្ភ។ សាកដកដង្ហើមយឺតៗ ហើយផ្តោតលើអ្វីដែលអ្នកអាចគ្រប់គ្រងបាន។"
}


def save_mood(user_text, mood):
    new_data = pd.DataFrame({
        "datetime": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        "message": [user_text],
        "mood": [mood]
    })

    if os.path.exists("mood_history.csv"):
        old_data = pd.read_csv("mood_history.csv")
        final_data = pd.concat([old_data, new_data], ignore_index=True)
    else:
        final_data = new_data

    final_data.to_csv("mood_history.csv", index=False)


def predict_mood(text):
    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)[0]
    return prediction


# Streamlit UI
st.set_page_config(page_title="Khmer Mental Health Chatbot", page_icon="💬")

st.title("Khmer AI Mental Health Chatbot")
st.write("A simple AI chatbot for student emotional support.")

st.warning("This chatbot is not a doctor or therapist. It only gives basic emotional support.")

user_text = st.text_area("How are you feeling today? / ថ្ងៃនេះអ្នកមានអារម្មណ៍យ៉ាងដូចម្តេច?")

language = st.selectbox("Choose response language", ["English", "Khmer"])

if st.button("Analyze Mood"):
    if user_text.strip() == "":
        st.error("Please type something first.")
    else:
        mood = predict_mood(user_text)
        save_mood(user_text, mood)

        st.subheader("Detected Mood")
        st.success(mood)

        st.subheader("Chatbot Response")

        if language == "English":
            st.write(responses[mood])
        else:
            st.write(khmer_responses[mood])


st.divider()

st.subheader("Mood History Chart")

if os.path.exists("mood_history.csv"):
    history = pd.read_csv("mood_history.csv")

    mood_count = history["mood"].value_counts()

    fig, ax = plt.subplots()
    mood_count.plot(kind="bar", ax=ax)
    ax.set_xlabel("Mood")
    ax.set_ylabel("Count")
    ax.set_title("Mood History")

    st.pyplot(fig)

    st.write("Mood History Data")
    st.dataframe(history)
else:
    st.info("No mood history yet.")