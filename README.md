# MovieMate – Personalized Movie Recommendation System

A **B.Tech 2nd-Year Foundation of Data Science** academic project built with **Python**, **Pandas**, **NumPy**, **Scikit-learn**, and **Streamlit** using the MovieLens dataset (`movie.csv` and `rating.csv`).

## Features

- **Home Page**: Netflix-inspired dark UI, dataset KPIs, live title & genre search, and Bayesian-weighted popular movies.
- **Collaborative Filtering**: User-Based Collaborative Filtering using mean-centered user-item matrices and Cosine Similarity.
- **Content-Based Filtering**: TF-IDF Vectorization + Cosine Similarity over movie titles and genres.
- **Hybrid Recommendation**: Weighted blend of Collaborative Filtering and Content-Based Filtering with transparent score breakdowns.
- **About Project**: Complete academic documentation covering problem statement, objectives, methodology, technologies, and conclusion.

## Project Structure

```text
movierecommandation/
├── .streamlit/
│   └── config.toml        # Dark Netflix-inspired Streamlit theme
├── data/
│   ├── movie.csv          # MovieLens movies metadata
│   └── rating.csv         # MovieLens user ratings
├── app.py                 # Streamlit web application UI
├── recommender.py         # Modular ML recommendation engine
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation & run instructions
```

## How to Run

1. **Install dependencies** (from the project root):
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

3. Open the local URL shown in the terminal (typically `http://localhost:8501`) in your browser.
