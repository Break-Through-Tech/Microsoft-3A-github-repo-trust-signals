# Evaluating GitHub Repository Trust with Machine Learning - Microsoft
An interpretable, machine learning-based approach to evaluating the quality and trustworthiness of GitHub repositories using publicly available repository data.

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Neha Modi        | @NehaM2025    | Trust signal evaluation, individual and composite logistic regression feature modeling, ROC-AUC analysis, project documentation via research paper writing, and task management |
| Sonakshi Sharma  | @sonak11      | Data collection, shared dataset pipeline, signal engineering, exploratory data analysis, and extensive project documentation through a paper |
| Aiden Xie        | @2luxuria86   | Combined model training & evaluation, community engagement feature engineering and analysis, live repository error analysis |
| Losritha Nallamala | @losritha24 | API Data Extraction, Creating dataset and training set, Improving trust score, interactive demo app interface |
| Deborah Folorunsho | @deborahfolorunsho5 | Random forest model and evaluation, owner reputation and archived signals, dataset v2, `score_repo` trust score entry point, final model validation and findings |
| Shawnaundrae Davidson | @iqmajj | Live repository testing and validation, Live testing pipeline development, Feature engineering & integration, & composite trust scoring system implementation |


---

## 🎯 Project Highlights

- **Near-perfect separation of good and uncertain repos:** Our 18-signal trust score (logistic regression + random forest) reached a mean cross-validated ROC-AUC of **0.997**, up from 0.964 for repository age alone, and correctly classified all 22 held-out repositories.
- **Engagement beats popularity:** Watchers per star (0.954) nearly matched age as the strongest single signal, while raw star count, the easiest metric to buy, scored only 0.705. 19 of 23 signals cleared our 0.6 ROC-AUC target on their own.
- **We stress-tested our own result:** Once we took owner reputation out of the model, most of our improvement over age alone disappeared. Testing on 20 outside repositories also showed that young and individually owned projects score lower, so we added an "uncertain" tier instead of calling them bad.
- **Reproducible and safe by design:** 106 repositories × 23 signals built from public GitHub metadata, rebuildable with one command and hash-verified, without ever downloading or running repository code.
- **Usable by anyone:** An interactive demo turns any public repo URL into a 0-100 trust score, a tier, and a signal-by-signal breakdown, positioned as a guide for human review rather than a verdict.

---

## 🛠️ Setup and Installation

### Repository Structure

```text
├── data/               # Labeled datasets, splits, and evaluation CSVs
├── docs/               # Evaluation writeups and generated report figures
├── notebooks/          # Exploratory data analysis and model evaluation notebooks
├── src/gh_signals/     # Core Python package (API client, feature extraction, scoring, evaluation)
└── tests/              # Unit tests
```

### Option A: Use the Live Web Demo (No Setup Required)
1. Navigate to the [Repository Trust Score Demo](https://losritha24.github.io/github-repo-trust-score/).
2. Paste a public GitHub repository URL (e.g., `https://github.com/microsoft/vscode`) into the **Repository URL** input field, or select one of the quick-test sample repositories.
3. Click **Score repository** to view the 0–100 trust score, assigned tier, and individual signal breakdown.


### Option B: Run Locally

Ensure that [uv](https://docs.astral.sh/uv/getting-started/installation/) is installed and available. Check with:

```bash
uv --version
```

### Create the Virtual Environment and Install Dependencies

```bash
uv sync --frozen --all-extras --all-groups
```

To update existing dependencies:

```bash
uv sync -U --all-extras --all-groups
```

### Code Quality

Format, lint, and type check:

```bash
uv run ruff format && uv run ruff check --fix && uv run ty check
```

### Testing

Run tests:

```bash
uv run pytest
```

### GitHub API Token

Authentication is optional but recommended to increase GitHub API rate limits.

There are a few options:

- **Recommended:** Install the [GitHub CLI](https://cli.github.com/) and run `gh auth token`.
- Set a `GITHUB_TOKEN` environment variable.
- Create a [fine-grained personal access token](https://github.com/settings/personal-access-tokens/new):
  - Set the owner to your GitHub account.
  - Set repository access to "Public repositories."
  - No additional permissions are required.
  - Generate and configure the token as an environment variable.

**Important:** NEVER commit, include in a notebook, or share your token!

### Run the Analysis
```bash
# 1. Build the unified dataset and standardized 80/20 train/test splits
uv run python -m gh_signals.build_dataset

# 2. Extract engineered trust signals
uv run python notebooks/build_features.py

# 3. Run cross-validation, combined model evaluation, and external repos
uv run python -m gh_signals.evaluate
uv run python -m gh_signals.score_eval
uv run python -m gh_signals.external_eval

# 4. Regenerate report figures in docs/figures/
uv run python -m gh_signals.eda_figures
```

You can also explore interactive visualizations and step by step model comparisons in:
`notebooks/004_random_forest_evaluation.ipynb`
`notebooks/005_repeated_signal_auc_evaluation.ipynb`
`notebooks/006_combined_model.ipynb`

---

## 🏗️ Project Overview

The rapid adoption of AI coding agents has accelerated software creation, and GitHub reported 121 million new repositories in 2025, its biggest year yet. That growth gives developers more projects to choose from, but it also makes it harder to tell which ones are worth relying on. Star counts are a common shortcut, yet stars can be bought or coordinated, so a popular repository is not always a trustworthy one.

Developed through the Break Through Tech AI Studio Fall 2026 program in collaboration with Microsoft, our project estimates how confident we can be that a GitHub repository is high quality, using only public metadata. We started with 106 repositories labeled by our challenge advisor as either known-good or uncertain and engineered 23 signals. We then combined the strongest ones into a single 0 to 100 trust score with a tier and a list of limitations. We label the second group "uncertain" rather than "bad" on purpose, because a low score means limited evidence, not that a repository is malicious or unusable.

This work matters to Microsoft because GitHub is central to how developers build, share, and adopt software. Product engineering teams, developer platform teams, security researchers, and organizations that use open-source code all need to evaluate repositories before relying on them, and doing that by hand is slow. A transparent, signal-based score can help them decide which projects deserve a closer look while explaining the evidence behind each result. Because automated scoring can disadvantage newer or less-established projects, we designed the score as a guide for human review rather than a final verdict, and we are open about where it falls short.

---

## 📊 Data Exploration

The project draws on publicly available GitHub data and repository datasets provided through the challenge.

### Repository Datasets

The dataset has 106 labeled repositories.
Our advisor chose both lists, and people reviewed them.
Neither list is a statement of fact about quality, so we treat the labels as the best available ground truth.

- **Known-good repositories (`data/good_repos.csv`):** 82 well-used projects from reputable organizations or users.
- **Uncertain repositories (`data/uncertain.csv`):** 24 projects with limited history, little engagement for their stars, or heavy marketing. "Uncertain" means we lack evidence, not that a repository is bad.

The advisor gave us names only, so we collected every value ourselves from public GitHub data.
We never download or run any repository's code.

| Item | Value |
|---|---|
| Source | GitHub REST API metadata and daily star counts, snapshot taken 2026-11-08 |
| Size | 106 rows by 28 columns (5 identifiers and 23 signals) |
| Class balance | 82 good and 24 uncertain |
| Split | 84 train and 22 test rows, stratified 80/20, seed 42 |
| Range | 633 to 254,897 stars, and 119 days to 18.6 years old |
| Shared files | `data/features.csv`, `data/train_split.csv`, `data/test_split.csv`, `data/manifest.json` (see [data/README.md](data/README.md)) |

`full_name` is the key across every file.
Three repositories were renamed or re-cased since they were listed, so `listed_as` keeps the original name.

### GitHub REST API

The GitHub REST API provides public repository metadata and activity, including contributors, issues, and star history.
These data are the foundation for every signal.

### Data Preprocessing, Cleaning, and Assumptions

1. **One shared dataset.** `src/gh_signals/build_dataset.py` builds `data/features.csv` for everyone, so all results are comparable.
2. **Bots removed.** Bot accounts are excluded from both contributor signals so automation does not look like real people.
3. **Undefined ratios stay empty.** A ratio with no valid denominator is left blank, never set to 0. The 2026-11-08 snapshot has no missing values, but models still impute.
4. **Star timing from daily counts.** GitHub limited access to the list of who starred a repository, so the star timing signals use daily star counts through the day before the snapshot.
5. **Fit on training data only.** Median imputation and standardization are fit inside each training fold, and on the train rows only for the final split.
6. **Incomplete data is flagged.** When signals cannot be fetched, scoring imputes them, lists them in `missing_signals`, and falls back to `uncertain` if too many are missing.

Assumptions and limits:

- The sample is small, so every result is an estimate and not a guarantee.
- Age and owner type are confounded with the labels. Almost every good repository is old and organization-owned, so models can lean on those two signals alone.
- The labels were chosen with AI assistance and human review, and could contain mistakes.

### Feature Engineering

We engineered 23 metadata features with the goal of separating easily manufactured or botted metrics from community activity:

1. **Popularity & Size (5 signals):** `stargazers_count`, `forks_count`, `subscribers_count`, `open_issues_count`, and codebase `size`.
2. **Activity Engagement Ratios (4 signals):**
   - `subscriber_star_ratio` (watchers per star measures current developer interest)
   - `fork_star_ratio` (forks per star measures developers building or adding to the code)
   - `issues_per_star` (community reports and discussions relative to stars)
   - `star_to_follower_ratio` (repository stars relative to owner followers)
3. **Star Timing & Burstiness (4 signals):** `peak_stars`, `max_day_share` (share of total stars gained on the single busiest day), `active_day_ratio` (days with stars), and `burstiness` (`src/gh_signals/star_burstiness.py`) to detect artificial star inflated repos.
4. **Maintenance (5 signals):** `age_days`, `days_since_push`, `stars_per_day`, `has_license`, and archived status.
5. **Contributors & Owner Reputation (5 signals):** `contributor_activity_ratio`, `ghost_contributor_ratio`, `is_org_owned`, owner followers, and owner public repository count.

### Exploratory Data Analysis

We compared known-good and uncertain repositories on every signal.
Medians below are good versus uncertain.

![Age distribution](docs/figures/age_distribution.png)

**Age is the strongest single separator.**
Good repositories have a median age of 10.7 years, and uncertain ones 0.9 years.
14 of the 15 repositories under one year old are uncertain, and 70 of the 71 repositories over five years old are good.
This is why we tested models with and without age.

![Engagement and owner signals](docs/figures/engagement_signals.png)

**Engagement per star is higher for good repositories.**
Stars alone separate the classes weakly (median 48,983 versus 11,322), because stars are easy to inflate.
Watchers per 1,000 stars (19.5 versus 3.9) and forks per star (0.22 versus 0.09) separate them far better, since watching and forking take more effort.

**Owner reputation differs sharply.**
Owners of good repositories have a median of 16,213 followers, versus 530 for uncertain ones.
81 of 82 good repositories are organization-owned, versus 13 of 24 uncertain ones.
Much of the combined model's gain comes from these owner signals, so we do not treat the score as proof.

**Star timing separates the classes.**
The busiest single day holds a median of 8.5% of an uncertain repository's stars, versus 1.3% for a good one.

**Some signals carry little information on their own.**
License presence, archived status, and ghost contributors do not help. Only one repository lacks a license, none are archived, and only three have any ghost contributors.

Regenerate the figures with:

```bash
uv run python -m gh_signals.eda_figures
```

---

## Model Development

The project approaches repository trust assessment as a feature engineering and classification problem.

Rather than relying on a single repository characteristic, the approach examines multiple signals that may independently or collectively provide evidence of repository quality.

### Individual Signal Evaluation

To understand the predictive value of individual signals, we trained a separate logistic regression model for each signal.

The evaluation used:

- **Cross-validation:** Stratified 5-fold cross-validation.
- **Repeated evaluation:** 10 different random seeds to examine consistency across splits.
- **Preprocessing:** Median imputation and feature standardization performed within each training fold.
- **Evaluation metric:** ROC-AUC (Area Under the Receiver Operating Characteristic Curve).

This approach allows us to compare individual signals while examining how consistently they distinguish known-good repositories from uncertain repositories across different data splits.

### Combined Trust Score

The final trust score is the mean of two classifiers, a logistic regression and a random forest, each predicting the probability that a repository belongs to the known-good class.
The probability is scaled to 0-100 and placed in one of three tiers: `trusted` (70 and up), `uncertain` (40 to 70), or `low_confidence` (under 40).
A low score means little evidence of trust, never that a repository is bad.

### Why These Methods

- **Small labeled set.** With 106 repositories (82 good, 24 uncertain), simple models with few parameters generalize better than deep or heavily tuned models.
- **Two complementary models.** Logistic regression is linear and interpretable but extrapolates on extreme values. The random forest captures thresholds and interactions but cannot extrapolate. They fail in different ways, so their disagreement is a useful signal in its own right.
- **Uncertain by default.** The challenge asks us to prefer an uncertain label over a wrong one. When the two models differ by 30 or more points, or fewer than 80% of signals could be fetched, the tier is forced to `uncertain` whatever the score.
- **scikit-learn pipelines.** Imputation, scaling, and the model are fitted together, so preprocessing never sees test data and the same object scores labeled and live repositories.

### Model Inputs

The combined models use 16 of the engineered features: the popularity and size signals, `fork_star_ratio`, `subscriber_star_ratio`, `issues_per_star`, `days_since_push`, `has_license`, archived status, and the contributor and owner reputation signals.

Repository age (`age_days`) and `stars_per_day`, which is mostly a function of age, are deliberately excluded.
The uncertain repositories are mostly young, so an age-based model learns "new" rather than "low quality" and penalizes new, well-meaning projects.
Age is returned alongside the score as context only.

### Pipeline and Training

1. `gh_signals.build_dataset` fetches public metadata through the GitHub REST API and builds one row per labeled repository in `data/features.csv`. Repository contents are never downloaded.
2. The data is split 80/20, stratified, with seed 42: 84 training and 22 test repositories.
3. Each model is a pipeline. Missing values are imputed with the training median, and the logistic regression standardizes its inputs. The random forest uses 100 trees, a maximum depth of 5, and balanced class weights to offset the 82/24 imbalance.
4. Models are evaluated with test ROC-AUC, precision, recall, and F1 at a 0.5 threshold, and with 5-fold cross-validation repeated 10 times on the training set, which is more stable than a 22-repository test set.
5. A grid search with 5-fold cross-validation confirmed the random forest settings (0.992 AUC, tied with the best configuration).
6. For live scoring, `score_repo` in `src/gh_signals/score.py` refits both models on all 106 labeled repositories and applies them to any public repository.

---

## 💻 Code Highlights

* **`src/` (Scoring & Feature Extraction Pipeline):** Extracts public GitHub REST API metadata signals (e.g., star history, repository activity, contributor metrics) and runs them through standardized preprocessing and logistic regression evaluation models.
* **`dataset-training-model/` (Model Training & Cross-Validation):** Contains the scripts for stratified 5-fold cross-validation across 10 random seeds, performing median imputation, feature standardization, and ROC-AUC evaluation for individual trust signals.
* **`notebooks/` (Exploratory Data Analysis):** Houses the Jupyter notebooks used to inspect dataset distributions, validate label quality (known-good vs. uncertain repositories), and generate signal performance visualizations.
* **Interactive Web Demo (`losritha24.github.io/github-repo-trust-score/`):** Frontend application that accepts any public GitHub URL, evaluates public metadata without cloning repository files, and outputs a **0–100 trust score**, a trust tier (**Established**, **Mixed**, or **Limited**), and the underlying signal breakdown.


## Results & Key Findings

### Model Performance

All results are on dataset v2. Precision, recall, and F1 treat good as the positive class at a 0.5 threshold.

| Model | Signals | CV AUC | Test AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 16 | 0.989 ± 0.023 | 0.988 | 0.895 | 1.000 | 0.944 |
| Random forest | 16 | 0.992 ± 0.023 | 1.000 | 1.000 | 0.941 | 0.970 |
| Baseline: `subscriber_star_ratio` alone | 1 | 0.963 ± 0.058 | 0.965 | 0.842 | 0.941 | 0.889 |

Both models beat the strongest single signal and are more stable across folds.
On the test set, the random forest calls no uncertain repository good and misses one good repository (`recommenders-team/recommenders`).
The logistic regression misses no good repository but calls two uncertain repositories good.
The combined score separates the classes completely: the highest uncertain repository scores 52.2 and the lowest good repository 59.0, and both land in the `uncertain` tier rather than on the wrong side.

![Test-set ROC curves](docs/figures/roc_curves.png)

![Confusion matrices at a 0.5 threshold](docs/figures/confusion_matrices.png)

### Individual Signals

Of the 18 non-age signals evaluated individually, 15 reach a repeated cross-validation AUC above the 0.6 target on their own.
The strongest are `subscriber_star_ratio` (0.95), `max_day_share` (0.90), `open_issues_count` (0.90), and `issues_per_star` (0.85).
`contributor_activity_ratio` (0.56), `has_license` (0.48), and `ghost_contributor_ratio` (0.45) are weak because they barely vary across the labeled repositories.
Full results are in `data/signal_cv_results.csv`.

![Random forest feature importance](docs/figures/feature_importance.png)

The random forest relies most on engagement relative to popularity: watchers per star and open issues per star.
Importance describes what the model uses, not what makes a repository high quality.

### Key Findings

- **Removing age costs little.** Without the two age signals, out-of-fold AUC over all 106 repositories drops only from 0.998 to 0.991, while young good repositories rise sharply: `anthropics/skills` from 40.4 to 78.3 and `openai/symphony` from 40.2 to 58.7.
- **Tiers favor caution.** With the shipped tier rules, 74 of 82 good repositories are `trusted` and none is `low_confidence`. 18 of 24 uncertain repositories are `low_confidence`, and only one is `trusted`.
- **Model disagreement catches ambiguous repositories.** The models disagree by 30 or more points on 9 labeled repositories, and all 9 are placed in the `uncertain` tier.
- **Adding complexity does not clearly help.** Adding five star-timing signals raises cross-validation AUC slightly but lowers test AUC, so those signals stay out of the score.

### Limitations

The test set has only 5 uncertain repositories, so one repository changing sides moves uncertain-class recall by 20 points.
The near-perfect AUCs mostly show that the two labeled lists are easy to separate. They differ in ways that still track age, such as fewer watchers and owner followers.
Owner reputation favors established owners, and individually owned repositories are underrepresented among good examples.
A larger and more varied uncertain set is needed before these metrics can be taken at face value.
The full evaluation is in [notebooks/004_random_forest_evaluation.ipynb](notebooks/004_random_forest_evaluation.ipynb).

---

## 💭 Discussion and Reflection

Throughout the project we learned that evaluating GitHub repositories requires more than just looking at metrics such as stars and forks that are purely based on popularity. Combining single features and composite features through Logistic Regression and Random Forest models allowed us to get a more complete picture of repository activity, engagement & overall trustworthiness. One thing that worked well for us was using multiple evaluation methods like cross-validation, ROC-AUC scores, and confusion matrices to compare our models and gain a greater understanding of their performance. Our dataset could've used some expanding since it only contained 106 repositories, which limited how confidently our model could generalize our results to other repositories. We also found that owner reputation and repository age could influence predictions, potentially disadvantage newer projects and individually maintain repositories. There was also GitHub API limitations also made collecting some other repository data more difficult. As a whole, we learned that a high trust score does not guarantee that a repository is safe or high quality, likewise, a low score doesn't constitute an untrustworthy repository. The uncertain classification tier was important because it prevents the model from automatically treating repositories with limited evidence as untrustworthy, simply, the model just didn't have enough evidence to classify. Given some more time, we would expand our existing dataset and improve how the system communicates prediction confidence.

---

## 🚀 Next Steps

Repository trust cannot be established through a single metric. Individual signals may be misleading when evaluated without considering a repository's purpose, development stage, and context.

Potential limitations and areas for further development include:

- **New repository bias:** Newer or smaller repositories may have limited activity despite being legitimate, useful projects.
- **False classifications:** Unusual repository characteristics do not necessarily indicate malicious intent or poor quality.
- **Signal reliability:** Individual signals may have limited predictive power when considered independently.
- **Data limitations:** Public GitHub metadata does not capture every aspect of software quality, security, or maintainability.
- **Decision-Aid Positioning & Guardrails:** Keep the product scoped as a decision aid rather than an automated gatekeeper—continuing to withhold numerical scores for repositories under 90 days old or with fewer than 50 stars to prevent premature or noisy judgments.
- **Uncertainty & Confidence Communication:** Pair every numerical score with an explicit score range or confidence statement so users understand the reliability and variance behind each rating.
- **Human-in-the-Loop Feedback Evaluation:** Review existing user feedback notes (*"about right"*, *"too high"*, *"too low"*) strictly as a held-out evaluation set to audit model calibration, keeping them excluded from model training unless manually verified and labeled.


Future development may include combining multiple signals into an overall repository-level trust score, evaluating the approach on additional repositories, and further examining the reliability and potential biases of individual signals.

---

## 📝 License

This project is licensed under the MIT License.

You are free to use, modify, and distribute this project in accordance with the terms of the license.

---

## 📄 References

- He, H., et al. "4.5 Million (Suspected) Fake Stars in GitHub: A Growing Spiral of Popularity Contests, Scams, and Malware." ICSE 2026. [arXiv:2412.13459](https://arxiv.org/abs/2412.13459)
- [StarScout: fake star detection tool and dataset](https://github.com/hehao98/StarScout)
- [GitHub REST API Documentation](https://docs.github.com/en/rest)
- Borges, H., and Valente, M. T. "What's in a GitHub Star? Understanding Repository Starring Practices in a Social Coding Platform." Journal of Systems and Software, 2018. [arXiv:1811.07643](https://arxiv.org/abs/1811.07643)
- Goh, K.-I., and Barabasi, A.-L. "Burstiness and Memory in Complex Systems." EPL, 2008. [arXiv:physics/0610233](https://arxiv.org/abs/physics/0610233)
- [OpenSSF Scorecard](https://github.com/ossf/scorecard)
- [GitHub Octoverse](https://github.blog/news-insights/octoverse/)
- Breiman, L. "Random Forests." Machine Learning, 45(1), 2001. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
- Pedregosa, F., et al. "Scikit-learn: Machine Learning in Python." JMLR, 12, 2011. [jmlr.org](https://jmlr.org/papers/v12/pedregosa11a.html)

---

## 🙏 Acknowledgements

Special thanks to our Challenge Advisor, David Koleczek, and AI Studio Coach, Sai Duddu, for their mentorship throughout the past several months. We're also grateful to Break Through Tech for the opportunity to work on this challenge.
