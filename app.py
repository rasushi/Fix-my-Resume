import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Load model
model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Streamlit UI
st.set_page_config(page_title="Fix My Resume")
st.title("Fix My Resume - Hugging Face")
st.write("Enter your resume bullets and get improved, professional versions.")

# User input
bullets_input = st.text_area(
    "Enter your resume bullets (one per line)"
)
role = st.text_input(
    "Enter Target Role (e.g., AI/ML Intern, Data Analyst)", "General")

# Button
if st.button("Improve Bullets"):
    bullets = [b.strip() for b in bullets_input.split("\n") if b.strip() != ""]

    if not bullets:
        st.warning("Please enter at least one bullet point.")
    else:
        st.subheader("Improved Bullets")
        for bullet in bullets:
            prompt = f"""
            Improve the following resume bullet for the role: {role}.
            Make it concise, professional, and ATS-friendly.
            Original bullet:
            {bullet}
            """
            inputs = tokenizer(prompt, return_tensors="pt")
            outputs = model.generate(**inputs, max_new_tokens=100)
            improved = tokenizer.decode(outputs[0], skip_special_tokens=True)
            st.success(improved)
