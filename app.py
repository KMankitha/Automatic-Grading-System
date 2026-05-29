import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

st.set_page_config(page_title="Automatic Grading System")

st.title("Automatic Grading System using NLP")

st.write(
    "This system evaluates student answers automatically using Machine Learning."
)

# Teacher Answer
correct_answer = st.text_area(
    "Enter Correct Answer",
    height=150
)

# Student Answer
student_answer = st.text_area(
    "Enter Student Answer",
    height=150
)

# Evaluate Button
if st.button("Evaluate Answer"):

    if correct_answer and student_answer:

        answers = [correct_answer, student_answer]

        # Convert text to vectors
        vectorizer = CountVectorizer()

        vectors = vectorizer.fit_transform(answers)

        # Similarity calculation
        similarity = cosine_similarity(vectors)[0][1]

        # Marks calculation
        marks = round(similarity * 10, 2)

        st.subheader("Evaluation Result")

        st.write(f"Similarity Score: {similarity:.2f}")

        st.success(f"Marks Awarded: {marks}/10")

        # Feedback
        if similarity > 0.8:
            feedback = "Excellent Answer"
            st.success(feedback)

        elif similarity > 0.5:
            feedback = "Good Answer"
            st.warning(feedback)

        else:
            feedback = "Needs Improvement"
            st.error(feedback)

        # ---------------- GRAPH ---------------- #

        st.subheader("Performance Graph")

        labels = ['Similarity Score', 'Marks']

        values = [similarity * 100, marks * 10]

        fig, ax = plt.subplots()

        bars = ax.bar(labels, values)

        ax.set_ylim(0, 100)

        ax.set_ylabel("Percentage")

        ax.set_title("Student Performance Analysis")

        # Value labels on top
        for bar in bars:

            yval = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width()/2,
                yval + 2,
                f'{round(yval,2)}%',
                ha='center'
            )

        st.pyplot(fig)

    else:

        st.warning("Please enter both answers.")