import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# Sample movie dataset
data = {
    "Movie": [
        "Avengers", "Titanic", "Inception", "Interstellar",
        "The Dark Knight", "The Notebook", "Iron Man"
    ],
    "Genre": [
        "Action Sci-Fi",
        "Romance Drama",
        "Action Sci-Fi Thriller",
        "Sci-Fi Drama",
        "Action Crime Thriller",
        "Romance Drama",
        "Action Sci-Fi"
    ]
}

df = pd.DataFrame(data)

# Convert text data into vectors
vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(df["Genre"])

# Calculate similarity
similarity = cosine_similarity(genre_matrix)

# Recommendation function
def recommend(movie_name):
    if movie_name not in df["Movie"].values:
        print("Movie not found!")
        return

    index = df[df["Movie"] == movie_name].index[0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"\nRecommendations for '{movie_name}':")
    for i in scores[1:4]:
        print("-", df.iloc[i[0]]["Movie"])

# User input
movie = input("Enter a movie you like: ")
recommend(movie)