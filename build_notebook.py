"""Fill in the scaffolded cells of Recommendations_with_IBM.ipynb.

Loads the original starter notebook and replaces the empty scaffold cells (by
position) with completed implementations, preserving every original markdown
cell verbatim. Run inside the Docker container from the archive/ directory:

    python ../build_notebook.py
"""
import nbformat as nbf

SRC = "Recommendations_with_IBM.ipynb"
nb = nbf.read(SRC, as_version=4)

# --- Completed CODE cells, keyed by cell position in the notebook ----------
code_cells = {}

code_cells[4] = '''# Some interactions do not have a user associated with it (null email).
n_null = df["email"].isna().sum()
print(f"Number of Null email values is: {n_null}")'''

code_cells[6] = '''# Fill email NaNs with "unknown_user" so all null interactions map to one user.
df["email"] = df["email"].fillna("unknown_user")'''

code_cells[9] = '''# Descriptive statistics of the number of interactions per user.
user_interactions = df["email"].value_counts()
user_interactions.describe()'''

code_cells[10] = '''# Distribution of the number of articles each user interacts with.
user_interactions = df["email"].value_counts()
user_interactions.hist(bins=50)
plt.xlabel('number of articles')
plt.ylabel('number of users')
plt.title('Number of Users Reading Articles')
plt.show()'''

code_cells[11] = '''# Distribution of how many times each article was read (interactions per article).
article_usage = df["article_id"].value_counts()
article_usage.hist(bins=50)
plt.xlabel('number of users')
plt.ylabel('number of articles')
plt.title('Distribution of Article Usage')
plt.show()'''

code_cells[12] = '''# Fill in the median and maximum number of user_article interactions below
user_interactions = df["email"].value_counts()

median_val = int(user_interactions.median())   # 50% of individuals interact with this many articles or fewer.
max_views_by_user = int(user_interactions.max())  # The maximum number of user-article interactions by any 1 user.

print("median_val:", median_val)
print("max_views_by_user:", max_views_by_user)'''

code_cells[14] = '''unique_articles = df["article_id"].nunique()        # Unique articles with at least one interaction
total_articles = df["article_id"].nunique()         # Unique articles on the IBM platform
unique_users = df["email"].nunique()                # Unique users (the null user is mapped to "unknown_user")
user_article_interactions = df.shape[0]             # Each row is one user-article interaction

print(unique_articles, total_articles, unique_users, user_article_interactions)'''

code_cells[16] = '''article_views = df["article_id"].value_counts()

most_viewed_article_id = int(article_views.index[0])  # article_id of the most viewed article
max_views = int(article_views.iloc[0])                # how many times it was viewed

print("most_viewed_article_id:", most_viewed_article_id)
print("max_views:", max_views)'''

code_cells[20] = '''def get_top_articles(n, df=df):
    """
    INPUT:
    n - (int) the number of top articles to return
    df - (pandas dataframe) df as defined at the top of the notebook

    OUTPUT:
    top_articles - (list) A list of the top 'n' article titles

    """
    top_ids = df["article_id"].value_counts().index[:n]
    id_to_title = df.drop_duplicates("article_id").set_index("article_id")["title"]
    top_articles = [id_to_title.loc[article_id] for article_id in top_ids]

    return top_articles  # Return the top article titles from df


def get_top_article_ids(n, df=df):
    """
    INPUT:
    n - (int) the number of top articles to return
    df - (pandas dataframe) df as defined at the top of the notebook

    OUTPUT:
    top_articles - (list) A list of the top 'n' article ids

    """
    top_articles = list(df["article_id"].value_counts().index[:n])

    return top_articles  # Return the top article ids'''

code_cells[24] = '''# create the user-article matrix with 1's and 0's

def create_user_item_matrix(df, fill_value=0):
    """
    INPUT:
    df - pandas dataframe with article_id, title, user_id columns

    OUTPUT:
    user_item - user item matrix

    Description:
    Return a matrix with user ids as rows and article ids on the columns with 1 values where a user interacted with
    an article and a 0 otherwise
    """
    # Count interactions per (user, article), pivot, then binarize to 1/0.
    user_item = (
        df.groupby(["user_id", "article_id"]).size().unstack(fill_value=fill_value) > 0
    ).astype(int)

    return user_item  # return the user_item matrix

user_item = create_user_item_matrix(df)'''

code_cells[28] = '''def find_similar_users(user_id, user_item=user_item, include_similarity=False):
    """
    INPUT:
    user_id - (int) a user_id
    user_item - (pandas dataframe) matrix of users by articles:
                1's when a user has interacted with an article, 0 otherwise
    include_similarity - (bool) whether to include the similarity in the output

    OUTPUT:
    similar_users - (list) an ordered list where the closest users
                    are listed first

    Description:
    Computes the cosine similarity of every user to the provided user_id and
    returns an ordered list of user ids (most similar first, excluding the user
    itself). If include_similarity is True, returns a list of [user_id, similarity].
    """
    # compute similarity of each user to the provided user (cosine similarity)
    similarity = cosine_similarity(user_item.loc[[user_id]], user_item)[0]
    sim_series = pd.Series(similarity, index=user_item.index)

    # sort by similarity (descending) and remove the user's own id
    sim_series = sim_series.drop(user_id).sort_values(ascending=False)

    # create list of just the ids and list of just the similarities
    most_similar_users = list(sim_series.index)
    similarities = list(sim_series.values)

    if include_similarity:
        return [[uid, sim] for uid, sim in zip(most_similar_users, similarities)]
    return most_similar_users  # return a list of the users in order from most to least similar'''

code_cells[31] = '''def get_article_names(article_ids, df=df):
    """
    INPUT:
    article_ids - (list) a list of article ids
    df - (pandas dataframe) df as defined at the top of the notebook

    OUTPUT:
    article_names - (list) a list of article names associated with the list of article ids
                    (this is identified by the title column in df)
    """
    id_to_title = df.drop_duplicates("article_id").set_index("article_id")["title"]
    article_names = [id_to_title.loc[article_id] for article_id in article_ids]

    return article_names  # Return the article names associated with list of article ids


def get_ranked_article_unique_counts(article_ids, user_item=user_item):
    """
    INPUT:
    article_ids - (list) a list of article ids to evaluate (a subset to rank).
    user_item - (pandas dataframe) a binary matrix of users by articles.

    OUTPUT:
    ranked_article_unique_counts - (list) a list of [article_id, unique_user_count]
                     sorted by the number of unique users in descending order

    Description:
    For each `article_id`, count the number of unique users who interacted with it
    (column sum in the binary `user_item` matrix), then sort descending.
    """
    ranked_article_unique_counts = [
        [article_id, int(user_item[article_id].sum())] for article_id in article_ids
    ]
    ranked_article_unique_counts.sort(key=lambda pair: pair[1], reverse=True)

    return ranked_article_unique_counts


def get_user_articles(user_id, user_item=user_item):
    """
    INPUT:
    user_id - (int) a user id
    user_item - (pandas dataframe) matrix of users by articles

    OUTPUT:
    article_ids - (list) a list of the article ids seen by the user
    article_names - (list) a list of article names associated with the list of article ids

    Description:
    Provides a list of the article_ids and article titles seen by a user
    """
    row = user_item.loc[user_id]
    article_ids = list(row[row == 1].index)
    article_names = get_article_names(article_ids)

    return article_ids, article_names  # return the ids and names


def user_user_recs(user_id, m=10):
    """
    INPUT:
    user_id - (int) a user id
    m - (int) the number of recommendations you want for the user

    OUTPUT:
    recs - (list) a list of recommendations for the user

    Description:
    Loops through users from most to least similar. For each, recommends articles
    the input user has not yet seen, until m recommendations are gathered.
    """
    recs = []
    seen_ids = set(get_user_articles(user_id)[0])

    for neighbor in find_similar_users(user_id):
        neighbor_ids, _ = get_user_articles(neighbor)
        new_ids = [a for a in neighbor_ids if a not in seen_ids and a not in recs]
        recs.extend(new_ids)
        if len(recs) >= m:
            break

    return recs[:m]  # return your recommendations for this user_id'''

code_cells[36] = '''def get_top_sorted_users(user_id, user_item=user_item):
    """
    INPUT:
    user_id - (int)
    user_item - (pandas dataframe) matrix of users by articles

    OUTPUT:
    neighbors_df - (pandas dataframe) with columns:
                    neighbor_id - a neighbor user_id
                    similarity - similarity of each neighbor to the provided user_id
                    num_interactions - the number of articles viewed by the neighbor

    Sorted by similarity then num_interactions, both descending.
    """
    sims = find_similar_users(user_id, user_item, include_similarity=True)
    num_interactions = user_item.sum(axis=1)

    neighbors_df = pd.DataFrame(sims, columns=["neighbor_id", "similarity"])
    neighbors_df["num_interactions"] = neighbors_df["neighbor_id"].map(num_interactions)
    neighbors_df = neighbors_df.sort_values(
        ["similarity", "num_interactions"], ascending=False
    ).reset_index(drop=True)

    return neighbors_df  # Return the dataframe specified in the doc_string


def user_user_recs_part2(user_id, m=10):
    """
    INPUT:
    user_id - (int) a user id
    m - (int) the number of recommendations you want for the user

    OUTPUT:
    recs - (list) a list of recommendations for the user by article id
    rec_names - (list) a list of recommendations for the user by article title

    Description:
    Loops through neighbors ordered by similarity then number of interactions.
    For each neighbor, recommends unseen articles ranked by total interactions
    (most interacted-with first), until m recommendations are gathered.
    """
    recs = []
    seen_ids = set(get_user_articles(user_id)[0])

    for neighbor in get_top_sorted_users(user_id, user_item)["neighbor_id"]:
        neighbor_ids = get_user_articles(neighbor)[0]
        new_ids = [a for a in neighbor_ids if a not in seen_ids and a not in recs]
        # rank the candidate articles by their total (unique-user) interactions
        ranked = get_ranked_article_unique_counts(new_ids)
        recs.extend([article_id for article_id, _ in ranked])
        if len(recs) >= m:
            break

    recs = recs[:m]
    return recs, get_article_names(recs)  # return your recommendations for this user_id'''

code_cells[40] = '''### Tests with a dictionary of results
user1_most_sim = int(get_top_sorted_users(1).iloc[0]["neighbor_id"])     # most similar to user 1
user2_6th_sim = int(get_top_sorted_users(2).iloc[5]["neighbor_id"])      # 6th most similar to user 2
user131_10th_sim = int(get_top_sorted_users(131).iloc[9]["neighbor_id"]) # 10th most similar to user 131

print(user1_most_sim, user2_6th_sim, user131_10th_sim)'''

code_cells[45] = '''# A new user has no history, so collaborative filtering cannot help -> recommend
# the most popular (most interacted-with) articles instead.
new_user_recs = get_top_article_ids(10)
new_user_recs'''

code_cells[50] = '''# unique articles (one row per article_id) used as the corpus for content recs
df_unique_articles = df.drop_duplicates(subset="article_id").reset_index(drop=True)
df_unique_articles.head()'''

code_cells[51] = '''# Create a vectorizer using TfidfVectorizer and fit it to the article titles
max_features = 200
max_df = 0.75
min_df = 5

vectorizer = TfidfVectorizer(
    max_df=max_df,
    min_df=min_df,
    stop_words="english",
    max_features=max_features,
)
print("Running TF-IDF")
X_tfidf = vectorizer.fit_transform(df_unique_articles["title"])  # Fit the vectorizer to the article titles

print(f"n_samples: {X_tfidf.shape[0]}, n_features: {X_tfidf.shape[1]}")

lsa = make_pipeline(TruncatedSVD(n_components=50), Normalizer(copy=False))
X_lsa = lsa.fit_transform(X_tfidf)  # Fit the LSA model to the vectorized article titles
explained_variance = lsa[0].explained_variance_ratio_.sum()

print(f"Explained variance of the SVD step: {explained_variance * 100:.1f}%")'''

code_cells[54] = '''n_clusters = 50  # Number of clusters (elbow is around 50)
kmeans = KMeans(
    n_clusters=n_clusters,
    max_iter=max_iter,
    n_init=n_init,
    random_state=random_state,
).fit(X_lsa)'''

code_cells[55] = '''# Map each article_id to its cluster label, then apply to the full df.
article_cluster_map = dict(zip(df_unique_articles["article_id"], kmeans.labels_))
df["title_cluster"] = df["article_id"].map(article_cluster_map)'''

code_cells[57] = '''def get_similar_articles(article_id, df=df):
    """
    INPUT:
    article_id - (int) an article id
    df - (pandas dataframe) df as defined at the top of the notebook

    OUTPUT:
    article_ids - (list) a list of article ids that are in the same title cluster

    Description:
    Returns a list of the article ids that are in the same title cluster
    """
    title_cluster = df.loc[df["article_id"] == article_id, "title_cluster"].iloc[0]
    articles_in_cluster = list(df.loc[df["title_cluster"] == title_cluster, "article_id"].unique())

    # remove the input article_id from the list
    if article_id in articles_in_cluster:
        articles_in_cluster.remove(article_id)

    return articles_in_cluster'''

code_cells[58] = '''def make_content_recs(article_id, n, df=df):
    """
    INPUT:
    article_id - (int) an article id
    n - (int) the number of recommendations you want similar to the article id
    df - (pandas dataframe) df as defined at the top of the notebook

    OUTPUT:
    n_ranked_similar_articles - (list) article ids in the same title cluster, ranked by popularity
    n_ranked_article_names - (list) the associated article names

    Description:
    Returns the n most popular articles that share the input article's title
    cluster, ranked using get_ranked_article_unique_counts.
    """
    similar_ids = get_similar_articles(article_id, df)
    ranked = get_ranked_article_unique_counts(similar_ids)

    n_ranked_similar_articles = [article_id for article_id, _ in ranked][:n]
    n_ranked_article_names = get_article_names(n_ranked_similar_articles, df=df)

    return n_ranked_similar_articles, n_ranked_article_names'''

code_cells[73] = '''def get_svd_similar_article_ids(article_id, vt, user_item=user_item, include_similarity=False):
    """
    INPUT:
    article_id - (int) an article id
    vt - (numpy array) vt matrix from SVD (k latent features x n_articles)
    user_item - (pandas dataframe) matrix of users by articles
    include_similarity - (bool) whether to include the similarity in the output

    OUTPUT:
    most_similar_items - (list) a list of article ids most similar in latent space

    Description:
    Returns a list of the article ids similar to the input using the SVD V^T
    matrix and cosine similarity between articles' latent feature vectors.
    """
    cols = list(user_item.columns)
    # Find the index of the article_id
    article_idx = cols.index(article_id)
    # Cosine similarity between all articles in latent space (transpose vt -> articles x features)
    cos_sim = cosine_similarity(vt.T)
    # Similarities for the requested article, sorted descending, excluding itself
    sims = cos_sim[article_idx]
    order = [i for i in np.argsort(sims)[::-1] if i != article_idx]

    most_similar_items = [cols[i] for i in order]

    if include_similarity:
        return [[cols[i], sims[i]] for i in order]
    return most_similar_items'''

# --- Markdown response cells ------------------------------------------------
md_cells = {}

md_cells[43] = """**Your response here**

For a brand-new user we have **no interaction history**, so none of the
collaborative-filtering functions (`find_similar_users`, `user_user_recs`,
`user_user_recs_part2`) can be used — they all rely on the row of the
`user_item` matrix for that user, which would be entirely zeros. There is no
"most similar user" signal to exploit. This is the classic **cold-start
problem**.

A better approach for new users is to fall back on **rank-based
recommendations** (`get_top_article_ids`): recommend the most popular
(most interacted-with) articles. Once the user interacts with a few articles we
can switch to collaborative filtering, and as soon as we know anything about the
content they viewed we can blend in the **content-based** recommender."""

md_cells[62] = """**Write an explanation of your content based recommendation system here.**

The content-based recommender works in three steps:

1. **Vectorize the text.** Each article's `title` is converted to a TF-IDF vector
   (English stop-words removed, capped at the 200 most informative terms). TF-IDF
   weights words by how distinctive they are to a title relative to the corpus.
2. **Reduce + cluster.** TruncatedSVD (LSA) compresses the sparse TF-IDF vectors
   into 50 dense latent dimensions that capture topical structure, after which
   **KMeans** groups the articles into 50 content clusters. The elbow of the
   inertia curve sits near 50 clusters.
3. **Recommend.** `get_similar_articles` returns the other articles in the same
   cluster as the input article, and `make_content_recs` ranks those by
   popularity (unique-user interaction count) and returns the top *n*.

**Possible improvements / other useful text:** the title alone is very short.
Incorporating the **article body/abstract, tags, author, and section** would
give the TF-IDF model far more signal. We could also replace bag-of-words TF-IDF
with **semantic embeddings** (e.g. sentence transformers) and use cosine
similarity directly rather than hard cluster membership, which would produce
smoother, more granular similarity than discrete clusters."""

md_cells[71] = """**Provide your response here.**

As the number of latent features grows, accuracy, precision and recall on the
**reconstructed** user-item matrix all keep improving — but that is partly
**overfitting**: with enough features SVD can memorize the training 1's and 0's,
which does not guarantee good recommendations for *unseen* interactions.

Because the matrix is extremely sparse and dominated by 0's, accuracy is
misleading (predicting all 0's already scores very high). I would choose a
**moderate number of latent features — around 200** — which is past the steep
part of the curve (most of the recoverable structure is captured) while keeping
the model compact and less prone to overfitting the sparse signal. The only way
to choose this reliably is with an **offline train/test split** (or live A/B
test) measuring how well held-out interactions are predicted, rather than how
well the training matrix is reconstructed."""

md_cells[80] = """**Your response here.**

The SVD article-article recommendations (e.g. for article 4) return articles
whose **latent feature profiles** are closest in cosine distance — items that
tend to be interacted with by similar groups of users, which is a useful
"because you read this" signal.

**How to test whether the engine actually helps users:** the offline metrics
above only measure matrix reconstruction, not real engagement. The right test is
an **online A/B test**: serve the new recommendations to a random subset of users
and the current experience to the rest, then compare engagement metrics
(click-through rate on recommended articles, number of articles read per session,
dwell time, return rate). A statistically significant lift in CTR/engagement for
the treatment group is the real evidence the recommender works.

**Trade-offs between the methods and when to use each:**

- **New users (no history):** only **rank-based** recommendations work — show the
  most popular articles (cold-start fallback).
- **Recently-new users (little history):** **content-based** recommendations let
  us suggest articles similar to the one or two they have read, without needing
  many neighbors.
- **Users with lots of history:** **collaborative filtering** and **SVD matrix
  factorization** shine, since there is enough signal to find genuinely similar
  users/articles and personalize strongly.

In practice a production system would **blend** all three (a hybrid recommender),
weighting them by how much history the user has."""

# --- Apply replacements -----------------------------------------------------
for idx, source in code_cells.items():
    assert nb.cells[idx].cell_type == "code", f"cell {idx} is not code"
    nb.cells[idx]["source"] = source
    nb.cells[idx]["outputs"] = []
    nb.cells[idx]["execution_count"] = None

for idx, source in md_cells.items():
    assert nb.cells[idx].cell_type == "markdown", f"cell {idx} is not markdown"
    nb.cells[idx]["source"] = source

# Final cell: modern nbconvert requires an explicit output format.
nb.cells[-1]["source"] = (
    "from subprocess import call\n"
    "call(['python', '-m', 'nbconvert', '--to', 'html', 'Recommendations_with_IBM.ipynb'])"
)
nb.cells[-1]["outputs"] = []
nb.cells[-1]["execution_count"] = None

nbf.write(nb, SRC)
print(f"Updated {SRC}: filled {len(code_cells)} code cells and {len(md_cells)} markdown responses.")
