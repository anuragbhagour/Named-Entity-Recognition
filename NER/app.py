import streamlit as st
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# Load model and tokenizer
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
    model = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
    return pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

ner_pipeline = load_model()

# Streamlit UI
st.title("📝 Named Entity Recognition (NER) App")
st.write("Enter a text and the model will highlight entities like PERSON, ORG, DATE, and LOCATION.")

# Example texts
examples = [
    "Apple Inc. announced a partnership with Microsoft in San Francisco yesterday.",
    "Joe Biden met Rishi Sunak in London to discuss climate change policies.",
    "Cristiano Ronaldo joined Al Nassr football club in Saudi Arabia in 2023.",
]

# Dropdown for examples
example = st.selectbox("Choose an example text:", [""] + examples)
text_input = st.text_area("Or enter your own text:", value=example, height=150)

if st.button("Analyze"):
    if text_input.strip() != "":
        results = ner_pipeline(text_input)
        st.subheader("🔎 Detected Entities")
        for r in results:
            st.markdown(f"- **{r['word']}** → {r['entity_group']} (score: {r['score']:.2f})")
    else:
        st.warning("⚠️ Please enter some text.")
