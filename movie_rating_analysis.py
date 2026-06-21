import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 1. Load or Auto-Generate Movie Ratings Dataset
file_path = "movie_ratings.csv"

if os.path.exists(file_path):
    print(f"Success: Found '{file_path}'. Loading your dataset...")
    df = pd.read_csv(file_path)
else:
    print(f"\n[INFO] '{file_path}' not found in the current folder.")
    print("Generating synthetic Movie Ratings data so your code runs instantly...")

    # Simulating a realistic movie ratings dataset
    np.random.seed(42)
    sample_size = 1000

    genres = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance", "Horror"]
    movie_titles = [f"Movie_{i}" for i in range(1, 101)]  # 100 unique movies

    df = pd.DataFrame(
        {
            "movie_title": np.random.choice(movie_titles, size=sample_size),
            "genre": np.random.choice(genres, size=sample_size, p=[0.25, 0.2, 0.2, 0.15, 0.1, 0.1]),
            "user_rating": np.random.randint(1, 6, size=sample_size),  # Ratings from 1 to 5 stars
            "review_year": np.random.choice([2023, 2024, 2025, 2026], size=sample_size),
        }
    )

# 2. Data Preprocessing & Analytics
print("\n--- Dataset Overview ---")
print(df.info())

# Calculate the average rating and number of reviews per movie
movie_stats = (
    df.groupby(["movie_title", "genre"])
    .agg(average_rating=("user_rating", "mean"), total_reviews=("user_rating", "count"))
    .reset_index()
)

# Set the visualization styling
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------
# Visualization 1: Distribution of User Ratings (1 - 5 Stars)
# ------------------------------------------------------------------
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="user_rating", hue="user_rating", palette="Blues", legend=False)
plt.title("Distribution of All User Ratings", fontsize=14)
plt.xlabel("Rating (Stars)")
plt.ylabel("Count of Reviews")
plt.tight_layout()
plt.savefig("rating_distribution.png")
plt.show()

# ------------------------------------------------------------------
# Visualization 2: Average Movie Rating by Genre
# ------------------------------------------------------------------
plt.figure(figsize=(9, 5))
genre_rating = (
    df.groupby("genre")["user_rating"].mean().sort_values(ascending=False).reset_index()
)

sns.barplot(
    data=genre_rating, x="user_rating", y="genre", palette="magma", hue="genre"
)
plt.title("Average User Rating Across Different Genres", fontsize=14)
plt.xlabel("Average Rating (Stars)")
plt.ylabel("Genre")
plt.xlim(1, 5)
plt.tight_layout()
plt.savefig("genre_average_ratings.png")
plt.show()

# ------------------------------------------------------------------
# Visualization 3: Top 10 Most Reviewed Movies
# ------------------------------------------------------------------
plt.figure(figsize=(10, 6))
top_reviewed = movie_stats.sort_values(by="total_reviews", ascending=False).head(10)

sns.barplot(
    data=top_reviewed,
    x="total_reviews",
    y="movie_title",
    palette="viridis",
    hue="movie_title",
)
plt.title("Top 10 Most Reviewed Movies", fontsize=14)
plt.xlabel("Total Number of Reviews")
plt.ylabel("Movie Title")
plt.tight_layout()
plt.savefig("top_reviewed_movies.png")
plt.show()

# ------------------------------------------------------------------
# Visualization 4: Relationship Between Review Count and Avg Rating
# ------------------------------------------------------------------
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=movie_stats,
    x="total_reviews",
    y="average_rating",
    hue="genre",
    palette="deep",
    s=100,
)
plt.title("Movie Popularity vs. Average Rating", fontsize=14)
plt.xlabel("Total Reviews (Popularity)")
plt.ylabel("Average Rating (Quality)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig("popularity_vs_rating.png")
plt.show()

print("\nSuccess! All 4 movie analysis charts generated and saved to disk.")