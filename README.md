# Recommendations with IBM

A recommendation engine for the **IBM Watson Studio** community platform. Using
real user–article interaction data, the project builds several complementary
recommenders and evaluates them, following the Udacity *Recommendation Systems*
project rubric.

## What it does

The notebook (`archive/Recommendations_with_IBM.ipynb`) implements five
approaches, each suited to a different amount of information about the user:

1. **Exploratory Data Analysis** — users, articles, and interaction
   distributions (45,993 interactions, 5,149 users, 714 articles).
2. **Rank-Based Recommendations** — most-popular articles by interaction count;
   the cold-start fallback for brand-new users.
3. **User-User Collaborative Filtering** — recommends articles read by the most
   **cosine-similar** users, with an improved version that breaks ties by total
   interactions and ranks candidates by popularity.
4. **Content-Based Recommendations** — TF-IDF on article titles → LSA
   (TruncatedSVD) → KMeans clustering (50 clusters) to recommend topically
   similar articles.
5. **Matrix Factorization (SVD)** — TruncatedSVD on the user-item matrix;
   article–article recommendations via cosine similarity in latent space, with a
   discussion of latent-feature selection and how to A/B test the engine.

All of Udacity's provided tests pass (`project_tests.py` dictionary tests plus
the in-notebook `assert` checks) and the notebook runs end-to-end with no errors.

## Repository structure

```
.
├── Dockerfile              # Python 3.11 + JupyterLab environment
├── docker-compose.yml      # One-command launch of the notebook server
├── requirements.txt        # Python dependencies
├── build_notebook.py       # Fills the scaffolded cells (keeps source under version control)
├── README.md               # This file
└── archive/
    ├── Recommendations_with_IBM.ipynb   # The completed project notebook
    ├── Recommendations_with_IBM.html    # Executed notebook export (for submission)
    ├── project_tests.py                 # Udacity-provided tests
    ├── top_5.p / top_10.p / top_20.p    # Test fixtures
    └── data/
        └── user-item-interactions.csv   # The interaction dataset
```

## Getting started (Docker)

No local Python setup needed — everything runs in the container.

### Prerequisites

- Docker Desktop (Docker Engine + Compose v2) running.

### Build the image

```bash
docker compose build
```

### Run the notebook server

```bash
docker compose up
```

Open the printed URL (http://localhost:8889) and run
`archive/Recommendations_with_IBM.ipynb` top to bottom. The repo is mounted, so
edits persist on the host. (Port 8889 is used on the host to avoid clashing with
other Jupyter servers; it maps to 8888 in the container.)

### Run headless (full execution + test check)

```bash
docker compose run --rm notebook \
  jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1800 Recommendations_with_IBM.ipynb
```

### Export the HTML submission file

```bash
docker compose run --rm notebook \
  jupyter nbconvert --to html Recommendations_with_IBM.ipynb
```

### Regenerate the notebook from source

The completed cells are defined in `build_notebook.py`:

```bash
docker compose run --rm notebook python ../build_notebook.py
```

## Key results

| Test | Status |
|------|--------|
| `t.sol_1_test` (EDA values) | ✅ Pass |
| `t.sol_2_test` (top 5/10/20 articles) | ✅ Pass |
| User-item matrix shape & sums | ✅ Pass |
| Part III function asserts | ✅ Pass |
| `t.sol_5_test` (similar users) | ✅ Pass |
| New-user recommendations | ✅ Pass |
| Content-based recommendations | ✅ Pass |
| SVD article recommendations | ✅ Pass |

## Built With

* [pandas](https://pandas.pydata.org/) / [NumPy](https://numpy.org/) — data handling
* [scikit-learn](https://scikit-learn.org/) — TF-IDF, TruncatedSVD, KMeans, cosine similarity
* [matplotlib](https://matplotlib.org/) — exploratory visualizations
* [JupyterLab](https://jupyter.org/) in Docker — reproducible environment
