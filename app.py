import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Spider Movie Recommendation",
    page_icon="🕷️",
    layout="centered"
)

# ---------------- SPIDER-MAN THEME ----------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #050505, #071a3d, #120000);
    color: white;
}

/* Main title */
h1 {
    text-align: center;
    color: #ff1e1e;
    font-family: "Trebuchet MS", sans-serif;
    font-size: 40px;
    font-weight: bold;
    text-shadow: 2px 2px 8px #003cff;
}

/* Headings */
h2, h3 {
    color: #3b82f6;
    font-family: "Trebuchet MS", sans-serif;
}

/* Normal text */
p, label {
    font-family: "Trebuchet MS", sans-serif;
}

/* Selectbox label */
.stSelectbox label {
    color: white !important;
    font-size: 18px;
    font-weight: bold;
}

/* Button */
.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #e50914, #003cff);
    color: white;
    font-family: "Trebuchet MS", sans-serif;
    font-size: 18px;
    font-weight: bold;
    border-radius: 12px;
    padding: 12px;
    border: 2px solid #ff1e1e;
}

/* Button hover */
.stButton > button:hover {
    background: linear-gradient(90deg, #003cff, #e50914);
    transform: scale(1.02);
}

/* Movie cards */
.movie-card {
    background: linear-gradient(
        135deg,
        rgba(180, 0, 0, 0.35),
        rgba(0, 55, 160, 0.35)
    );
    padding: 16px;
    margin: 12px 0;
    border-radius: 15px;
    border: 2px solid rgba(255, 30, 30, 0.7);
    box-shadow: 0px 4px 15px rgba(0, 0, 0, 0.4);
}

/* Movie title */
.movie-title {
    color: #ff3333;
    font-size: 21px;
    font-weight: bold;
}

/* Similarity */
.similarity {
    color: #60a5fa;
    font-size: 16px;
    font-weight: bold;
}

/* Spider text */
.spider-text {
    text-align: center;
    color: #ffffff;
    font-size: 18px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ---------------- TITLE ----------------
st.title("🕷️🎬 Movie Recommendation System")

st.markdown(
    '<p class="spider-text">🕷️ Choose a movie and discover movies you may love! 🕷️</p>',
    unsafe_allow_html=True
)


# ---------------- LOAD DATASET ----------------
movies = pd.read_csv("movies.csv")


# ---------------- CREATE FEATURES ----------------
movies["features"] = (
    movies["title"].fillna("") + " " +
    movies["genre"].fillna("") + " " +
    movies["description"].fillna("")
)


# ---------------- TF-IDF ----------------
vectorizer = TfidfVectorizer(stop_words="english")

feature_matrix = vectorizer.fit_transform(
    movies["features"]
)


# ---------------- COSINE SIMILARITY ----------------
similarity = cosine_similarity(feature_matrix)


# ---------------- MOVIE SELECTION ----------------
selected_movie = st.selectbox(
    "🕷️🎥 Select a Movie",
    movies["title"]
)


# ---------------- SELECTED MOVIE DETAILS ----------------
movie_data = movies[
    movies["title"] == selected_movie
].iloc[0]

st.markdown("### 🔴 Selected Movie")

st.write("**🎬 Genre:**", movie_data["genre"])
st.write("**📝 Description:**", movie_data["description"])


# ---------------- RECOMMEND BUTTON ----------------
if st.button("🕷️🍿 Recommend Movies"):

    movie_index = movies[
        movies["title"] == selected_movie
    ].index[0]

    similarity_scores = list(
        enumerate(similarity[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    st.markdown("### 🕷️✨ Recommended Movies")

    count = 0

    for index, score in similarity_scores:

        if index != movie_index:

            movie_name = movies.iloc[index]["title"]

            percentage = round(score * 100, 2)

            st.markdown(
                f"""
                <div class="movie-card">
                    <div class="movie-title">
                        🕷️ 🎬 {movie_name}
                    </div>
                    <div class="similarity">
                        🔵 Similarity: {percentage}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            count += 1

        if count == 5:
            break


# ---------------- FOOTER ----------------
st.markdown("---")

st.markdown(
    '<p class="spider-text">🕷️ Made with Python + Machine Learning 🕷️</p>',
    unsafe_allow_html=True
)