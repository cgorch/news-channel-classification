# News Article Channel Classification

A three-phase machine learning project that predicts which **news channel** an article belongs to (Business, Entertainment, Lifestyle, Social Media, Tech or World) from 16 statistics about the article's content, such as word count, number of images and videos, keyword count and sentiment scores.

Group project for the course DS3000 at Western University, completed in a team of four. This repository holds the three phase notebooks, the key figures, and a write-up of the results and of my part in the work.

**Headline result:** a tuned neural network reached **0.432 macro F1 and 52.3% accuracy on a held-out test set**, compared with 0.068 macro F1 and 25.4% accuracy for a majority-class baseline. The test set was opened exactly once, after every model decision had been made on training and validation data.

![Class sizes in the training set](images/class-distribution.png)

## Contents

- [The problem and the data](#the-problem-and-the-data)
- [How the project is organized](#how-the-project-is-organized)
- [Phase 1: data understanding and baseline](#phase-1-data-understanding-and-baseline)
- [Phase 2: modeling and comparison](#phase-2-modeling-and-comparison)
- [Phase 3: advanced models and final evaluation](#phase-3-advanced-models-and-final-evaluation)
- [Results summary](#results-summary)
- [Limitations](#limitations)
- [My contributions](#my-contributions)
- [Team](#team)
- [Use of AI tools](#use-of-ai-tools)
- [Running the notebooks](#running-the-notebooks)

## The problem and the data

- **Task:** 6-class classification. Given an article's numeric content features, predict its channel.
- **Dataset:** OpenML dataset #46652 (originally from the UCI repository), with 20,284 articles and 16 numeric features. There are no categorical features and no missing values.
- **Features include:** article length (`n_tokens_content`), rate of unique words, number of links, images and videos, average word length, number of keywords, subjectivity, and positive/negative sentiment rates.
- **Target classes** (share of the training set): World 25.4%, Tech 21.8%, Entertainment 20.9%, Business 18.6%, Social Media 6.9%, Lifestyle 6.4%.
- **Metric:** macro F1, which weights all six channels equally. Plain accuracy would reward a model that ignores the two small channels.
- **Split:** a stratified 60/20/20 split with a fixed seed, giving 12,170 training, 4,057 validation and 4,057 test articles. The test rows stay sealed until the final evaluation in Phase 3.

## How the project is organized

| Phase | Notebook | What it covers |
|---|---|---|
| 1 | [`01_data_understanding_and_baseline.ipynb`](notebooks/01_data_understanding_and_baseline.ipynb) | Loading, data dictionary, frozen split and leakage checks, exploration, cleaning decisions, preprocessing pipeline, majority-class baseline |
| 2 | [`02_modeling_and_comparison.ipynb`](notebooks/02_modeling_and_comparison.ipynb) | Cross-validation, three model families, hyperparameter tuning, comparison, feature importance, error analysis, leakage audit |
| 3 | [`03_advanced_models_and_final_evaluation.ipynb`](notebooks/03_advanced_models_and_final_evaluation.ipynb) | Neural network, PCA, subgroup and fairness analysis, one-time test evaluation |

Figures from the notebooks are saved in [`images/`](images/).

## Phase 1: data understanding and baseline

**What was done**
- Wrote a data dictionary, froze the train/validation/test split, and wrote checks that confirm no article appears in more than one set.
- Explored the training data with five figures and chose macro F1 as the main metric.
- Checked for missing values (none), flagged outliers with the 1.5 x IQR rule, and built a preprocessing pipeline (median imputation and standard scaling) fitted on the training rows only.
- Built a baseline that always predicts the most common channel (World).

**What it found**
- **Class imbalance:** Lifestyle and Social Media make up only about 6 to 7% of articles each, which is why macro F1 was chosen.
- **Media use differs by channel:** 56.6% of Entertainment articles contain a video, versus 22.2% of Business articles.
- **Article length differs a little:** median word count is 402 for Tech and 509.5 for Lifestyle.
- **Redundant features:** `n_unique_tokens` and `n_non_stop_unique_tokens` are strongly correlated (Pearson r = 0.93).
- **Outliers were kept:** `num_imgs` had the most (17.3% of rows), but the team judged them to be real differences between articles, so none were removed.
- **Baseline:** 0.0675 macro F1 and 25.4% accuracy, the bar every later model had to beat.

<p>
<img src="images/media-use-by-channel.png" width="48%" alt="Image and video use by channel">
<img src="images/word-count-by-channel.png" width="48%" alt="Article word count by channel">
</p>

<p>
<img src="images/feature-correlations.png" width="48%" alt="Correlations between features">
<img src="images/channel-mix-by-keyword-count.png" width="48%" alt="Channel mix by keyword count">
</p>

## Phase 2: modeling and comparison

**What was done**
- Compared three model families (logistic regression, k-nearest neighbors, random forest) using 5-fold stratified cross-validation on the training rows, then tuned one hyperparameter for each with grid search.
- Picked the best model on the validation rows, examined what it learned (coefficients and permutation importance), and analyzed where it fails.
- Ran a leakage audit, and all checks passed.

**Results (macro F1)**

| Model | CV mean | Validation | Validation accuracy |
|---|---:|---:|---:|
| Baseline (most frequent) | 0.0675 | 0.0675 | 25.4% |
| Logistic regression, tuned (C = 10) | 0.3573 | 0.3656 | 47.5% |
| k-nearest neighbors, tuned (k = 15) | 0.3706 | 0.3837 | 46.7% |
| **Random forest, tuned (max depth 20)** | **0.3976** | **0.4218** | **51.1%** |

**What it found**
- **Most useful features for the random forest:** `num_imgs` (permutation importance 0.0619), `average_token_length` (0.0511) and `num_keywords` (0.0476). Image count also had the largest-magnitude logistic regression coefficient for the Business class (-0.64), so the signal is not specific to one model.
- **Errors concentrate in the small channels:** the random forest got 1,984 of 4,057 validation articles wrong (48.9%). Only 40 Lifestyle and 28 Social Media articles were classified correctly, and most errors were pulled toward the larger channels. The biggest confusions were Business predicted as World and Entertainment predicted as Tech (151 articles each).
- **Longer articles are easier:** the error rate falls from 55.5% in the shortest word-count quartile to 41.8% in the longest. Three of the ten most confident wrong predictions were articles with zero words, where every text feature is zero.
- **KNN overfits at small k:** at k = 3 the training score was 0.59 against a cross-validation score of 0.34, and the cross-validation score peaked at k = 15.

<p>
<img src="images/knn-tuning-curve.png" width="48%" alt="KNN tuning curve">
<img src="images/random-forest-permutation-importance.png" width="48%" alt="Random forest permutation importance">
</p>

<p>
<img src="images/logistic-regression-coefficients.png" width="48%" alt="Logistic regression coefficients">
<img src="images/random-forest-confusion-matrix.png" width="48%" alt="Random forest confusion matrix">
</p>

## Phase 3: advanced models and final evaluation

**What was done**
- **Neural network:** tuned a small multi-layer perceptron and compared it with the Phase 2 models on the same metric and folds. The best network had one hidden layer of 64 neurons (alpha = 0.0001). Two-hidden-layer networks overfit slightly and ranked lowest. It scored 0.4457 macro F1 on validation, ahead of the random forest's 0.4218.
- **Unsupervised view (PCA):** fitted PCA on the training features only. Nine components were enough to retain 90% of the variance (92.9% at nine), and the first two components explain 26.5% and 19.4%. Using PCA-reduced features **lowered** the network's cross-validated macro F1 from 0.4359 to 0.4055, so all 16 features were kept.
- **Subgroups and fairness:** scored the model separately by article length and keyword count, and measured gaps in true-positive rate for the Lifestyle channel.
- **Final evaluation:** refit the chosen network on all 16,227 training and validation rows and scored it once on the test set.

**What it found**
- **Subgroup gaps:** macro F1 rises with article length, from 0.370 for short articles to 0.507 for long ones, and from 0.378 for low keyword counts to 0.429 for high ones. For Lifestyle, the true-positive rate differs by 0.25 across length groups (lowest for short articles), so short articles are served worst.
- **Final test score:** 0.4319 macro F1 and 52.3% accuracy.

<p>
<img src="images/pca-explained-variance.png" width="48%" alt="PCA explained variance">
<img src="images/pca-first-two-components.png" width="48%" alt="Articles on the first two PCA components">
</p>

<p>
<img src="images/subgroup-f1-by-article-length.png" width="48%" alt="Macro F1 by article length">
<img src="images/subgroup-f1-by-keyword-count.png" width="48%" alt="Macro F1 by keyword count">
</p>

## Results summary

| Stage | Model | Macro F1 | Accuracy |
|---|---|---:|---:|
| Phase 1 | Majority-class baseline (validation) | 0.0675 | 25.4% |
| Phase 2 | Tuned random forest (validation) | 0.4218 | 51.1% |
| Phase 3 | Tuned neural network (validation) | 0.4457 | 51.6% |
| Phase 3 | **Tuned neural network, final test** | **0.4319** | **52.3%** |

The test score is slightly below the validation score, which is what an honest held-out estimate usually looks like after choosing the best of several models on validation data.

## Limitations

- **Modest accuracy.** About 52% accuracy and 0.43 macro F1 on six classes is a real improvement over the baseline but far from a finished product. The features are content statistics only, with no article text, which limits what any model can learn.
- **Small channels are hard.** Lifestyle and Social Media remain the weakest classes, and no resampling or class weighting was part of the final model.
- **Short articles do worse.** The subgroup results show a clear performance gap by article length.
- **One dataset, one split.** Results come from a single fixed split with a single test evaluation, so there is no estimate of how much the test score would vary.

## My contributions

The work was divided by numbered deliverable, and each notebook ends with a contribution table. Mine were:

**Phase 1**
- Set up the repository and the notebook template for the team
- Loaded and cached the dataset and wrote the project header
- Wrote the data dictionary
- Wrote the split checks that verify no article is in more than one set
- Plotted the target distribution and chose macro F1 as the metric
- Made the four exploratory figures

**Phase 2**
- Designed the 5-fold stratified cross-validation scheme
- Ran the default models and the hyperparameter searches
- Produced the KNN tuning curve and identified overfitting at small k
- Wrote the AI use report and set up the AI index

**Phase 3**
- Ran the PCA analysis and related the components to the target classes
- Compared the network with and without PCA, which showed that PCA did not help
- Wrote the AI use statement and imported the AI index

Teammates built the other parts, including the frozen split and column statistics, the missing-value and outlier analysis and preprocessing pipeline, the baseline, the model comparison and feature-importance analysis, the error analysis and leakage audit, the neural network, the subgroup and fairness analysis, and the final test evaluation.

## Team

Four students worked on this project. Teammates are listed anonymously here (Teammate 1, 2 and 3), and I am credited by name for my own sections.

## Use of AI tools

The course allowed AI tools, provided that all use was logged and explained. The team used ChatGPT and Claude for tasks such as adapting tutorial code, debugging, drafting plots and checks, and explaining methods. Each notebook ends with an AI use statement and an index table that says what each AI conversation was for and what the team changed. The full transcripts were kept in the private course repository and are not included here.

## Running the notebooks

The notebooks were run in Google Colab against a private course repository that held the frozen split files (`train.csv`, `val.csv`, `test.csv`) and helper modules. That repository is not included, so the notebooks **cannot be run end to end as published**. All code, outputs, tables and figures are saved in the notebooks, so each phase can be read as a complete record of the analysis.

The dataset is public: OpenML #46652, loadable with `sklearn.datasets.fetch_openml(data_id=46652)`. The split used a fixed random seed (3000), a stratified 80/20 split for the test set followed by a 75/25 split of the remainder, as shown in the Phase 1 notebook.

The main libraries are listed in [`requirements.txt`](requirements.txt).
