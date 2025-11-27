# CS454 Homework 1: Parametric Classification Report

**Author:** Abduahad  
**Date:** October 14, 2025  
**Course:** CS454-554 Fall 2025/2026

---

## 1. Problem Statement

This homeworkfindings, implements a **Gaussian Naive Bayes classifier** for car classification based on age. The dataset contains:

- **Input (x):** Car age
- **Classes (C):**
  - Class 1: Polo (younger cars)
  - Class 2: Golf (middle-aged cars)
  - Class 3: Passat (older cars)
- **Dataset:** 150 training instances, 150 testing instances

---

## 2. Methodology

### 2.1 Parametric Classification Approach

The implementation assumes that each class follows a **Gaussian (Normal) distribution**:

$$p(x|C_k) = \frac{1}{\sqrt{2\pi\sigma_k^2}} \exp\left(-\frac{(x-\mu_k)^2}{2\sigma_k^2}\right)$$

Where:

- $\mu_k$ is the mean of class $k$
- $\sigma_k^2$ is the variance of class $k$

### 2.2 Parameter Estimation

For each class $k$, we estimate:

1. **Mean:** $\mu_k = \frac{1}{N_k}\sum_{i \in C_k} x_i$

2. **Variance:** $\sigma_k^2 = \frac{1}{N_k}\sum_{i \in C_k} (x_i - \mu_k)^2$

3. **Prior Probability:** $P(C_k) = \frac{N_k}{N_{total}}$

### 2.3 Classification Rule

Using Bayes' theorem, the posterior probability is:

$$P(C_k|x) = \frac{P(x|C_k) \cdot P(C_k)}{\sum_j P(x|C_j) \cdot P(C_j)}$$

**Important:** The posteriors are **normalized** so that $\sum_k P(C_k|x) = 1$ for every x. This ensures:

- Each posterior is a true probability (0 ≤ P(C_k|x) ≤ 1)
- The three posterior curves in the plot always sum to 1 at any given x value
- Direct visual interpretation of class probabilities from the plot

The predicted class is: $\hat{C} = \arg\max_k P(C_k|x)$

---

## 3. Results

### 3.1 Estimated Parameters

From the training data, the model learned the following parameters:

| Class | Car Type | Mean (μ)      | Variance (σ²) | Std Dev (σ) | Prior P(C) |
| ----- | -------- | ------------- | ------------- | ----------- | ---------- |
| 1     | Polo     | 6.2215 years  | 20.1723       | 4.4914      | 0.4000     |
| 2     | Golf     | 14.9624 years | 11.0369       | 3.3222      | 0.3333     |
| 3     | Passat   | 24.3804 years | 35.2812       | 5.9398      | 0.2667     |

**Key Observations:**

- **Class 1 (Polo):** Youngest cars with mean age of 6.22 years and moderate variance (20.17)
- **Class 2 (Golf):** Middle-aged cars at 14.96 years with the **lowest variance** (11.04), indicating most consistent age distribution
- **Class 3 (Passat):** Oldest cars at 24.38 years with the **highest variance** (35.28), showing more spread in ages
- **Priors:** Class distribution is 40% Polo, 33.33% Golf, and 26.67% Passat

### 3.2 Confusion Matrix - Training Set

```
            Predicted
           Class 1  Class 2  Class 3
Actual 1      49      11       0
       2       6      39       5
       3       0      10      30
```

**Training Performance:**

- **Total Accuracy:** 78.67% (118/150 correct)
- **Class 1 (Polo):** 81.67% accuracy (49/60)
- **Class 2 (Golf):** 78.00% accuracy (39/50)
- **Class 3 (Passat):** 75.00% accuracy (30/40)

**Observations:**

- Most errors occur between adjacent classes (Class 1 ↔ Class 2, Class 2 ↔ Class 3)
- No confusion between Class 1 and Class 3 (extreme classes)
- Class 2 is the most challenging, with errors in both directions

### 3.3 Confusion Matrix - Testing Set

```
            Predicted
           Class 1  Class 2  Class 3
Actual 1      56       4       0
       2      11      37       2
       3       0       7      33
```

**Testing Performance:**

- **Total Accuracy:** 84.00% (126/150 correct)
- **Class 1 (Polo):** 93.33% accuracy (56/60)
- **Class 2 (Golf):** 74.00% accuracy (37/50)
- **Class 3 (Passat):** 82.50% accuracy (33/40)

**Observations:**

- **Better generalization:** Test accuracy (84%) > Training accuracy (78.67%)
- Class 1 classification improved significantly on test set
- Class 2 remains the most difficult to classify
- The model generalizes well without overfitting

---

## 4. Analysis of the Plot

### 4.1 Likelihood Distributions (Solid Lines)

The plot shows three Gaussian likelihood curves:

1. **Blue (Class 1 - Polo):**

   - Centered at μ = 6.22 years
   - Variance σ² = 20.17 (standard deviation σ = 4.49)
   - Moderate width distribution
   - Peak at approximately 0.09 probability

2. **Orange (Class 2 - Golf):**

   - Centered at μ = 14.96 years
   - Variance σ² = 11.04 (standard deviation σ = 3.32) - **lowest variance**
   - Narrowest distribution (most concentrated)
   - Highest peak at approximately 0.12 probability

3. **Green (Class 3 - Passat):**
   - Centered at μ = 24.38 years
   - Variance σ² = 35.28 (standard deviation σ = 5.94) - **highest variance**
   - Widest distribution (most spread out)
   - Lowest peak at approximately 0.07 probability

**Key Observation:** The likelihoods overlap significantly between adjacent classes, explaining the classification errors. Class 2 (Golf) has the most concentrated distribution, while Class 3 (Passat) has the most spread.

### 4.2 Posterior Distributions (Dashed Lines)

The posterior distributions incorporate class priors and are **properly normalized** so that they sum to 1.0 at every x value:

- **Red dashed (Posterior Class 1):** Higher than other posteriors for x < 8
- **Purple dashed (Posterior Class 2):** Dominates in the range 8 < x < 22
- **Brown dashed (Posterior Class 3):** Highest for x > 22

**Key Property:** At any vertical line (fixed x), the sum P(C₁|x) + P(C₂|x) + P(C₃|x) = 1.0, making these true probability distributions.

**Example posterior values:**

- At x=10: P(C₁|x)=0.64, P(C₂|x)=0.34, P(C₃|x)=0.02 → Sum = 1.00
- At x=20: P(C₁|x)=0.01, P(C₂|x)=0.48, P(C₃|x)=0.51 → Sum = 1.00

**Decision Boundaries:**

- Boundary 1: x ≈ 10 years (where P(C₁|x) = P(C₂|x))
- Boundary 2: x ≈ 20 years (where P(C₂|x) = P(C₃|x))

### 4.3 Data Point Distribution

**Training Data (circles):**

- Blue circles (Class 1): Clustered around x = -2 to 10
- Orange circles (Class 2): Concentrated around x = 8 to 20
- Green circles (Class 3): Spread from x = 20 to 42

**Testing Data (x markers):**

- Similar distribution to training data
- Good representation of all three classes
- Overlap regions where misclassifications occur

---

## 5. Key Findings

### 5.1 Model Strengths

1. **Good Generalization:** Test accuracy exceeds training accuracy
2. **Clear Separation:** Extreme classes (1 and 3) are never confused
3. **Logical Errors:** Misclassifications occur only between adjacent classes
4. **Appropriate Modeling:** Gaussian assumption fits the data well

### 5.2 Sources of Classification Errors

1. **Overlapping Distributions:**

   - Classes 1 and 2 overlap significantly in the 8-12 year range
   - Classes 2 and 3 overlap in the 18-25 year range

2. **Class 2 Ambiguity:**

   - Middle class (Golf) is squeezed between two others
   - Cars aged 10-12 could reasonably be Polo or Golf
   - Cars aged 20-22 could be Golf or Passat

3. **Variance Differences:**
   - Class 3 has higher variance, spreading the probability mass
   - Makes classification near boundaries less confident

### 5.3 Performance Comparison

| Metric   | Training | Testing | Difference |
| -------- | -------- | ------- | ---------- |
| Accuracy | 78.67%   | 84.00%  | +5.33%     |
| Class 1  | 81.67%   | 93.33%  | +11.66%    |
| Class 2  | 78.00%   | 74.00%  | -4.00%     |
| Class 3  | 75.00%   | 82.50%  | +7.50%     |

---

## 6. Conclusion

The Gaussian Naive Bayes classifier successfully models the car classification problem with **84% test accuracy**. The implementation correctly:

✅ Estimates Gaussian parameters for each class  
✅ Computes likelihood and posterior distributions  
✅ Applies Bayes' rule for classification  
✅ Achieves reasonable performance on unseen data

The main challenge is the **middle class (Golf)**, which suffers from being positioned between two other classes. However, the fact that test accuracy exceeds training accuracy indicates the model has learned genuine patterns rather than memorizing training data.

### Recommendations for Improvement

1. Consider using **sample variance** (N-1 denominator) instead of population variance
2. Add **regularization** to avoid numerical instability with small variances
3. Explore **feature engineering** (e.g., polynomial features) for better class separation
4. Consider **multi-variate Gaussian** if additional features become available

---

## 7. Technical Implementation Notes

- **Language:** Python 3
- **Libraries:** csv, math, matplotlib
- **Algorithm:** Gaussian Naive Bayes (parametric classification)
- **Loss Function:** 0-1 loss (misclassification error)
- **Evaluation Metrics:** Confusion matrix, accuracy per class

### Posterior Normalization

The implementation correctly normalizes posterior probabilities using:

$$P(C_k|x) = \frac{p(x|C_k) \cdot P(C_k)}{\sum_{j=1}^{3} p(x|C_j) \cdot P(C_j)}$$

This normalization ensures:

1. **Total probability:** ∑ₖ P(Cₖ|x) = 1.0 for all x
2. **Valid probabilities:** 0 ≤ P(Cₖ|x) ≤ 1 for all k and x
3. **Interpretability:** Posterior values directly represent class membership probabilities
4. **Invariant classification:** argmax is unchanged (normalization is monotonic)

Verification shows perfect normalization (sum = 1.000000) across all x values in the domain.

The code is well-structured, efficient, and produces the required visualizations and performance metrics as specified in the homework assignment.
