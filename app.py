import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForMultipleChoice


# ============================================================
# CONFIG
# ============================================================

MODEL_ID = "22f3001807/Smart_Mcq_solver"

LABELS = ["A", "B", "C", "D", "E"]


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="Smart MCQ Solver",
    page_icon="🧠",
    layout="centered"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    model = AutoModelForMultipleChoice.from_pretrained(
        MODEL_ID
    )

    model.eval()

    return tokenizer, model


# ============================================================
# TITLE
# ============================================================

st.title("🧠 Smart MCQ Solver")

st.write(
    "Predict the top 3 most likely answers using your fine-tuned DeBERTa model."
)


# ============================================================
# QUESTION
# ============================================================

question = st.text_area(
    "Question",
    placeholder="Enter your MCQ question...",
    height=120
)


# ============================================================
# OPTIONS
# ============================================================

st.subheader("Answer Options")

col1, col2 = st.columns(2)

with col1:

    option_a = st.text_input(
        "A",
        placeholder="Option A"
    )

    option_c = st.text_input(
        "C",
        placeholder="Option C"
    )


with col2:

    option_b = st.text_input(
        "B",
        placeholder="Option B"
    )

    option_d = st.text_input(
        "D",
        placeholder="Option D"
    )


option_e = st.text_input(
    "E",
    placeholder="Option E"
)


# ============================================================
# PREDICT
# ============================================================

if st.button(
    "🚀 Predict",
    use_container_width=True
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

        st.stop()


    choices = [
        option_a,
        option_b,
        option_c,
        option_d,
        option_e
    ]


    if any(
        not str(x).strip()
        for x in choices
    ):

        st.warning(
            "Please enter all five answer options."
        )

        st.stop()


    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    with st.spinner(
        "Loading DeBERTa model..."
    ):

        tokenizer, model = load_model()


    # --------------------------------------------------------
    # TOKENIZE
    # --------------------------------------------------------

    encoding = tokenizer(
        [question] * 5,
        choices,
        truncation=True,
        max_length=256,
        padding=True,
        return_tensors="pt"
    )


    # --------------------------------------------------------
    # MODEL INPUT
    # --------------------------------------------------------

    inputs = {
        "input_ids":
            encoding["input_ids"].unsqueeze(0),

        "attention_mask":
            encoding["attention_mask"].unsqueeze(0)
    }


    if "token_type_ids" in encoding:

        inputs["token_type_ids"] = (
            encoding["token_type_ids"]
            .unsqueeze(0)
        )


    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            **inputs
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]


    # --------------------------------------------------------
    # TOP 3
    # --------------------------------------------------------

    top_values, top_indices = torch.topk(
        probabilities,
        k=3
    )


    st.subheader(
        "🏆 Top 3 Predictions"
    )


    for rank, (index, probability) in enumerate(
        zip(
            top_indices.tolist(),
            top_values.tolist()
        ),
        start=1
    ):

        st.write(
            f"### {rank}. {LABELS[index]}"
        )

        st.progress(
            float(probability)
        )

        st.write(
            f"Probability: {probability * 100:.2f}%"
        )


    # --------------------------------------------------------
    # ALL PROBABILITIES
    # --------------------------------------------------------

    st.subheader(
        "All Answer Probabilities"
    )


    for label, probability in zip(
        LABELS,
        probabilities.tolist()
    ):

        st.write(
            f"{label}: {probability * 100:.2f}%"
        )
