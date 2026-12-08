# Evaluating GitHub Repository Trust with Machine Learning - Microsoft
An interpretable, machine learning-based approach to evaluating the quality and trustworthiness of GitHub repositories using publicly available repository data.

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Neha Modi        | @NehaM2025    | Trust signal evaluation, logistic regression modeling, ROC-AUC analysis, research paper writing, and task management |
| Sonakshi Sharma  | @sonak11      | Data collection, shared dataset pipeline, signal engineering, exploratory data analysis, and extensive project documentation through a paper |
| Aiden Xie        | @2luxuria86   | Combined model training & evaluation, community engagement feature engineering & analysis, live repository error analysis |
| Losritha Nallamala | @losritha24 | API Data Extraction, Creating dataset and training set, Improving trust score, interactive demo app interface |


---

## 🎯 Project Highlights

- **Near-perfect separation of good and uncertain repos:** Our 18-signal trust score (logistic regression + random forest) reached a mean cross-validated ROC-AUC of **0.997**, up from 0.964 for repository age alone, and correctly classified all 22 held-out repositories.
- **Engagement beats popularity:** Watchers per star (0.954) nearly matched age as the strongest single signal, while raw star count, the easiest metric to buy, scored only 0.705. 19 of 23 signals cleared our 0.6 ROC-AUC target on their own.
- **We stress-tested our own result:** Once we took owner reputation out of the model, most of our improvement over age alone disappeared. Testing on 20 outside repositories also showed that young and individually owned projects score lower, so we added an "uncertain" tier instead of calling them bad.
- **Reproducible and safe by design:** 106 repositories × 23 signals built from public GitHub metadata, rebuildable with one command and hash-verified, without ever downloading or running repository code.
- **Usable by anyone:** An interactive demo turns any public repo URL into a 0-100 trust score, a tier, and a signal-by-signal breakdown, positioned as a guide for human review rather than a verdict.

---

## 🛠️ Setup and Installation

### Option A: Use the Live Web Demo (No Setup Required)
1. Navigate to the [Repository Trust Score Demo](https://losritha24.github.io/github-repo-trust-score/).
2. Paste a public GitHub repository URL (e.g., `https://github.com/microsoft/vscode`) into the **Repository URL** input field, or select one of the quick-test sample repositories.
3. Click **Score repository** to view the 0–100 trust score, assigned tier, and individual signal breakdown.


### Option B: Run Locally

## 👩🏽‍💻 Setup and Installation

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

[Insert verified commands for generating repository features, training models, and evaluating results.]

---

## 🏗️ Project Overview

The rapid adoption of AI coding agents has accelerated software creation, and GitHub reported 121 million new repositories in 2025, its biggest year yet. That growth gives developers more projects to choose from, but it also makes it harder to tell which ones are worth relying on. Star counts are a common shortcut, yet stars can be bought or coordinated, so a popular repository is not always a trustworthy one.

Developed through the Break Through Tech AI Studio Fall 2026 program in collaboration with Microsoft, our project estimates how confident we can be that a GitHub repository is high quality, using only public metadata. We started with 106 repositories labeled by our challenge advisor as either known-good or uncertain, engineered 23 signals covering popularity, engagement, star timing, maintenance, contributors, and ownership, and tested each signal on its own. We then combined the strongest ones into a single 0 to 100 trust score with a tier and a list of limitations. We label the second group "uncertain" rather than "bad" on purpose, because a low score means limited evidence, not that a repository is malicious or unusable.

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

## 🧠 Model Development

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

### Additional Modeling Approaches

[Document any additional models, feature selection strategies, or combined scoring methodologies implemented by the team.]

---

## 💻 Code Highlights

* **`src/` (Scoring & Feature Extraction Pipeline):** Extracts public GitHub REST API metadata signals (e.g., star history, repository activity, contributor metrics) and runs them through standardized preprocessing and logistic regression evaluation models.
* **`dataset-training-model/` (Model Training & Cross-Validation):** Contains the scripts for stratified 5-fold cross-validation across 10 random seeds, performing median imputation, feature standardization, and ROC-AUC evaluation for individual trust signals.
* **`notebooks/` (Exploratory Data Analysis):** Houses the Jupyter notebooks used to inspect dataset distributions, validate label quality (known-good vs. uncertain repositories), and generate signal performance visualizations.
* **Interactive Web Demo (`losritha24.github.io/github-repo-trust-score/`):** Frontend application that accepts any public GitHub URL, evaluates public metadata without cloning repository files, and outputs a **0–100 trust score**, a trust tier (**Established**, **Mixed**, or **Limited**), and the underlying signal breakdown.


## 📈 Results & Key Findings

[Insert final evaluation results, including individual signal performance, mean and standard deviation of ROC-AUC, and comparisons between signals.]

### Key Findings

- [Finding 1]
- [Finding 2]
- [Finding 3]

### Visualizations

[Insert cross-validation performance comparisons, signal evaluation plots, and other relevant visualizations.]

Potential visualizations include:

- Mean ROC-AUC comparison across individual trust signals.
- ROC-AUC variability across repeated cross-validation runs.
- Distribution of individual signal performance.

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

[Specify the license selected for the project.]

This project is licensed under the [License Name] License.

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

This project was completed as part of the Break Through Tech AI Studio Fall 2026 program in collaboration with Microsoft.

Special thanks to our Challenge Advisor, David Koleczek, and AI Studio Coach, Sai Duddu, for their guidance and support.
