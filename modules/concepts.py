"""Educational concepts and theoretical explanations for ML algorithms."""

from typing import Dict, Any

ALGORITHM_CONCEPTS: Dict[str, Dict[str, Any]] = {
    "Linear Regression": {
        "category": "Supervised Learning · Regression",
        "definition": (
            "Linear Regression models the linear relationship between one or more input features (X) "
            "and a continuous numeric target variable (y) by fitting a straight line or hyperplane."
        ),
        "how_it_works": [
            "Assumes the target y is a weighted sum of input features plus a bias (intercept) term.",
            "Finds optimal weights (w) and bias (b) by minimizing the Residual Sum of Squares (Ordinary Least Squares).",
            "Predicts values for unseen data by plugging feature values into the learned linear equation.",
        ],
        "formula": r"\hat{y} = w_0 + \sum_{j=1}^{p} w_j x_j \quad \text{minimizing} \quad \mathcal{L} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2",
        "real_world": [
            "Predicting house prices from square footage, bedrooms, and location.",
            "Forecasting sales revenue from advertising spend.",
            "Estimating patient disease progression from clinical biomarkers.",
        ],
        "pros": [
            "Fast to train, mathematically transparent, and easy to interpret via feature weights.",
            "Low variance and works well when the underlying relationship is approximately linear.",
        ],
        "cons": [
            "Cannot capture non-linear patterns without feature engineering.",
            "Sensitive to outliers and multicollinearity among features.",
        ],
        "when_to_use": "Use as a fast, interpretable baseline for continuous numeric prediction tasks where features correlate linearly with the target.",
        "example_note": "If slope w₁ = 45.2 and intercept b = 110, an increase of 1 unit in x₁ raises predicted progression by 45.2 units.",
    },
    "Logistic Regression": {
        "category": "Supervised Learning · Classification",
        "definition": (
            "Despite its name, Logistic Regression is a classification algorithm that estimates the probability "
            "that an input belongs to a particular class using the logistic (sigmoid) function."
        ),
        "how_it_works": [
            "Computes a linear score z = wᵀx + b from the input features.",
            "Passes z through the sigmoid function σ(z) to squash the output strictly between 0 and 1.",
            "Applies a decision threshold (default 0.5) to convert the probability into a discrete class label (0 or 1).",
            "Trained by minimizing Binary Cross-Entropy (Log Loss) via gradient-based optimization.",
        ],
        "formula": r"P(y=1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-(w^T x + b)}}",
        "real_world": [
            "Medical diagnosis: predicting whether a tumor is malignant or benign.",
            "Credit risk scoring: estimating probability of loan default.",
            "Spam email detection and customer churn prediction.",
        ],
        "pros": [
            "Outputs well-calibrated probabilities, not just hard labels.",
            "Configurable decision threshold lets you trade precision for recall.",
            "Interpretable log-odds coefficients and low computational cost.",
        ],
        "cons": [
            "Assumes a linear decision boundary between classes.",
            "Struggles with complex non-linear interactions unless features are transformed.",
        ],
        "when_to_use": "Use for binary classification when calibrated probabilities, threshold tuning, and interpretability matter.",
        "example_note": "If σ(z) = 0.78 and threshold = 0.50, the sample is classified as Positive (1) with 78% confidence; raising threshold to 0.80 flips it to Negative (0).",
    },
    "K-Nearest Neighbors (KNN)": {
        "category": "Supervised Learning · Classification & Regression",
        "definition": (
            "KNN is a non-parametric, instance-based (lazy) learning algorithm that makes predictions based on "
            "the k closest training examples in feature space."
        ),
        "how_it_works": [
            "Stores the training dataset without learning explicit weights during training.",
            "For a new query point, computes distance (typically Euclidean) to all training samples.",
            "Selects the k nearest neighbors and takes a majority vote (classification) or average (regression).",
        ],
        "formula": r"d(x, x^{(i)}) = \sqrt{\sum_{j=1}^{p} (x_j - x_j^{(i)})^2}, \quad \hat{y} = \text{mode}\{y^{(i)} : i \in N_k(x)\}",
        "real_world": [
            "Recommender systems finding users or items with similar profiles.",
            "Pattern recognition and handwriting classification.",
            "Anomaly detection via distance to nearest normal neighbors.",
        ],
        "pros": [
            "Zero assumptions about data distribution; naturally learns non-linear boundaries.",
            "Simple to understand and works for both classification and regression.",
        ],
        "cons": [
            "Prediction can be slow on large datasets because distances are computed at inference time.",
            "Highly sensitive to feature scales (requires Standardization/Normalization) and noisy features.",
        ],
        "when_to_use": "Use on small-to-medium scaled datasets with smooth local structure where non-linear boundaries are needed.",
        "example_note": "With k = 5, if 4 of the 5 closest flowers are Versicolor and 1 is Virginica, KNN predicts Versicolor.",
    },
    "Decision Tree Classification": {
        "category": "Supervised Learning · Classification",
        "definition": (
            "A Decision Tree recursively splits data into purer subsets using if-else rules on feature thresholds, "
            "forming a tree of decision nodes and class leaves."
        ),
        "how_it_works": [
            "Evaluates all candidate feature splits using an impurity metric such as Gini Impurity or Entropy.",
            "Selects the split that maximizes information gain (greatest drop in impurity).",
            "Repeats recursively until a stopping criterion is reached (max depth, min samples, or pure leaf).",
        ],
        "formula": r"\text{Gini}(t) = 1 - \sum_{c=1}^{C} p_c^2, \quad \text{Entropy}(t) = -\sum_{c=1}^{C} p_c \log_2(p_c)",
        "real_world": [
            "Loan approval rules and clinical triage decision flowcharts.",
            "Customer segmentation and fraud screening rules.",
            "Building block for Random Forests and Gradient Boosted Trees.",
        ],
        "pros": [
            "Handles both numeric and encoded categorical features without requiring feature scaling.",
            "Produces human-readable decision rules and captures non-linear interactions.",
        ],
        "cons": [
            "Prone to overfitting if depth is unconstrained.",
            "Small changes in training data can produce a very different tree structure.",
        ],
        "when_to_use": "Use when you need transparent rule-based classification and non-linear feature interactions.",
        "example_note": "Rule path: petal_length <= 2.45 -> Setosa; else petal_width <= 1.75 -> Versicolor.",
    },
    "K-Means Clustering": {
        "category": "Unsupervised Learning · Clustering",
        "definition": (
            "K-Means partitions unlabeled data into k distinct, non-overlapping clusters by grouping points "
            "around the nearest cluster centroid."
        ),
        "how_it_works": [
            "Initializes k cluster centroids (typically via k-means++ for stable convergence).",
            "Assignment step: assigns each sample to its nearest centroid by Euclidean distance.",
            "Update step: recalculates each centroid as the mean of all points assigned to it.",
            "Repeats assignment and update until centroids stabilize or max iterations are reached.",
        ],
        "formula": r"\min_{\{C_1,\dots,C_k\}} \sum_{m=1}^{k} \sum_{x_i \in C_m} \|x_i - \mu_m\|^2",
        "real_world": [
            "Customer segmentation by purchasing behavior and demographics.",
            "Image color quantization and document topic grouping.",
            "Grouping geographic delivery zones or sensor regimes.",
        ],
        "pros": [
            "Fast, scalable to large datasets, and easy to evaluate with Elbow & Silhouette methods.",
            "Produces tight, globular clusters with clear centroid summaries.",
        ],
        "cons": [
            "Requires choosing k in advance.",
            "Assumes spherical, similarly sized clusters and is sensitive to outliers and unscaled features.",
        ],
        "when_to_use": "Use for exploratory grouping when features are numeric, scaled, and roughly globular clusters are expected.",
        "example_note": "On Iris measurements, the Elbow curve typically bends sharply at k = 3, aligning with the 3 natural flower clusters.",
    },
    "Hierarchical Clustering": {
        "category": "Unsupervised Learning · Clustering",
        "definition": (
            "Hierarchical (Agglomerative) Clustering builds a nested tree of clusters (a dendrogram) by "
            "successively merging the closest pairs of clusters from the bottom up."
        ),
        "how_it_works": [
            "Starts with every data point as its own singleton cluster.",
            "Computes pairwise cluster distances using a linkage criterion (Ward, Complete, Average, or Single).",
            "Merges the two closest clusters repeatedly until all points form a single hierarchy.",
            "Cutting the dendrogram at a chosen height yields k flat clusters.",
        ],
        "formula": r"d_{\text{Ward}}(A, B) = \sqrt{\frac{2|A||B|}{|A| + |B|}} \|\mu_A - \mu_B\|_2",
        "real_world": [
            "Biological taxonomy and phylogenetic tree construction.",
            "Gene expression clustering in bioinformatics.",
            "Organizing document collections into multi-level topic hierarchies.",
        ],
        "pros": [
            "Does not require fixing k before building the hierarchy—dendrogram reveals structure at multiple scales.",
            "Deterministic results (no random centroid initialization).",
        ],
        "cons": [
            "Higher time and memory complexity O(n²)–O(n³), making it slower on very large datasets.",
            "Merge decisions cannot be undone later in the process.",
        ],
        "when_to_use": "Use on small-to-medium datasets when you want to inspect cluster hierarchy via a dendrogram.",
        "example_note": "Cutting the dendrogram at linkage distance 8.0 splits the dataset into 3 well-separated clusters.",
    },
    "Principal Component Analysis (PCA)": {
        "category": "Unsupervised Learning · Dimensionality Reduction",
        "definition": (
            "PCA is a linear dimensionality reduction technique that projects high-dimensional data onto "
            "orthogonal axes (principal components) that capture the maximum possible variance."
        ),
        "how_it_works": [
            "Standardizes features so each has mean 0 and unit variance (critical when units differ).",
            "Computes the covariance matrix (or SVD) of the standardized data.",
            "Extracts eigenvectors (principal directions) ordered by eigenvalues (variance explained).",
            "Projects data onto the top m components to compress features while retaining most information.",
        ],
        "formula": r"\Sigma v_j = \lambda_j v_j, \quad \text{Explained Variance Ratio}_j = \frac{\lambda_j}{\sum_{i=1}^{p} \lambda_i}",
        "real_world": [
            "Visualizing high-dimensional datasets (e.g., 30 tumor features) in 2D or 3D.",
            "Noise filtering and data compression before downstream ML models.",
            "Removing multicollinearity in correlated sensor or financial datasets.",
        ],
        "pros": [
            "Eliminates correlated redundancy and accelerates downstream training.",
            "Enables intuitive 2D visualization of complex feature spaces.",
        ],
        "cons": [
            "Principal components are linear combinations of original features and harder to interpret.",
            "Captures only linear variance structure; sensitive to unscaled features.",
        ],
        "when_to_use": "Use when you have many correlated numeric features and want visualization, compression, or noise reduction.",
        "example_note": "In Breast Cancer (30 features), just PC1 and PC2 capture ~63% of total variance while cleanly separating tumor classes.",
    },
    "Data Preprocessing & Feature Scaling": {
        "category": "ML Engineering · Pipeline Foundation",
        "definition": (
            "Data Preprocessing transforms raw, messy data into clean, numeric, consistently scaled inputs "
            "while preventing information leakage from test samples into training."
        ),
        "how_it_works": [
            "Missing Value Imputation fills gaps using mean/median (numeric) or most-frequent mode (categorical).",
            "Encoding converts categorical text into numbers via Label Encoding (ordinal/target) or One-Hot Encoding (nominal).",
            "Standardization (z-score) centers features to mean 0 and std 1; Min-Max Normalization scales to [0, 1].",
            "Crucial rule: always split train/test FIRST, then fit imputers/scalers ONLY on training data.",
        ],
        "formula": r"x_{\text{std}} = \frac{x - \mu}{\sigma}, \qquad x_{\text{norm}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}",
        "real_world": [
            "Cleaning CRM exports with missing ages, duplicate rows, and text categories before churn modeling.",
            "Scaling income ($0–$200k) and age (18–80) before KNN or Logistic Regression.",
        ],
        "pros": [
            "Dramatically improves convergence speed and distance-based model accuracy.",
            "Leakage-free pipelines guarantee realistic test evaluation metrics.",
        ],
        "cons": [
            "One-hot encoding high-cardinality columns increases dimensionality.",
            "Fitting scalers before train-test split leaks test statistics and inflates metrics artificially.",
        ],
        "when_to_use": "Always apply before modeling—especially scaling for Linear/Logistic Regression, KNN, K-Means, and PCA.",
        "example_note": "Without scaling, a feature in thousands dominates a feature in [0, 1] inside KNN Euclidean distance.",
    },
}
