# Alexandria University
**Faculty of Engineering**  
**Course:** Introduction to Machine Learning  
**Assigned:** Wednesday, Sep 28, 2026  
**Due:** Saturday, Nov 7, 2026  

---

# Assignment 2: Linear Models and Support Vector Machines

## 1. Introduction
In the lecture, K-Nearest Neighbors predicted by looking at the training points closest to a query, so the training data had to be kept around forever. This assignment moves to the other big family of classical models: ones that learn a small set of weights and then no longer need the training data. Linear regression, logistic regression, the softmax classifier and support vector machines look quite different on the surface, but they share one recipe: a score function $(w \cdot x)$, a loss that measures how wrong the score is, an optimizer that reduces the loss, and a regularizer that keeps the weights small. Swap the loss and you move from one model to the next.

The twist is in how you will build them: every model is built twice. First from scratch in NumPy: you derive the gradient by hand, implement it and check it numerically. Then again with ready-made tools (scikit-learn), using the same hyperparameters, so you can see whether the two agree and, more interestingly, what happens when the hyperparameters change: the learning rate, the batch size, the regularization strength $\lambda$, the SVM parameters $C$ and $\gamma$. The goal is not a table of accuracies; it is to understand why each number moved.

Part B (linear regression) is a topic of its own: it needs only Parts A and B, and can be read and solved independently of the classification parts that follow.

---

## 2. Learning Objectives
* Derive and implement the squared, cross-entropy (binary and multiclass) and hinge losses together with their gradients, and verify each gradient numerically.
* Solve linear regression three ways: closed form, batch gradient descent, and stochastic / mini-batch gradient descent and explain when and why they differ.
* Explain, in your own words, how feature scaling and the condition number decide how fast (or whether) gradient descent converges.
* Control model capacity with L2 regularization and with the SVM parameters $C$ and $\gamma$.
* Compare every from-scratch implementation against its scikit-learn counterpart over several hyperparameter settings, and translate one library's parameters into the other's (e.g. $C = 1 / (\lambda N)$).
* Evaluate honestly: train / validation / test discipline, confusion matrices, precision and recall, ROC and AUC.

---

## 3. Background

### 3.1 One recipe, four models
Every model here computes a score from a feature vector, compares it with the target through a loss, and is trained by minimizing the average loss plus a penalty on the weights:
$$J(w) = \frac{1}{N} \sum_{i=1}^{N} l(y_i, \hat{y}_i) + \frac{\lambda}{2} \|w_{1:}\|^2$$
with
$$\hat{y}_i = w \cdot \tilde{x}_i \quad (K \text{ scores for softmax})$$

Throughout, $\tilde{x} = [1, x]$ carries a constant 1 so the bias $w_0$ is just another weight, but the bias is never regularized (hence $w_{1:}$, the weights without $w_0$). The models differ only in $l$: squared error (linear regression), cross-entropy (logistic regression and softmax) and hinge loss (SVM). Section 6, Part F asks you to derive all four side by side.

### 3.2 Linear regression: three ways to the same answer
With $\hat{y} = \tilde{X}w$ and $J(w) = \frac{1}{2N} \|\tilde{X}w - y\|^2$, the gradient is $\nabla J = \frac{1}{N} \tilde{X}^T (\tilde{X}w - y)$. Setting it to zero gives the normal equations $\tilde{X}^T \tilde{X} w / N = \tilde{X}^T y / N$ (solved directly). Batch gradient descent repeats $w \leftarrow w - \eta \nabla J$. Stochastic and mini-batch versions estimate $\nabla J$ from one sample or a small batch, so each update is cheaper but noisier. All three aim at the same $w^*$; what differs is cost and behavior. For gradient descent, the error obeys $e(t+1) = (I - \eta H) e(t)$ with $H = \tilde{X}^T \tilde{X} / N$, so it converges only if $\eta < 2 / \lambda_{\max}(H)$, and the number of steps needed grows with the condition number of $H$, which is why feature scaling matters so much.

#### Worked example
A tiny dataset you can solve on paper: $x = [1, 2, 3]^T$, $y = [2, 3, 5]^T$, so $\tilde{X} = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix}$.
* **Normal equations:** $\tilde{X}^T \tilde{X} = \begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix}$, $\tilde{X}^T y = \begin{bmatrix} 10 \\ 23 \end{bmatrix}$, $w = (1/3, 3/2)^T = (0.333, 1.5)^T$.
* **One batch GD step** from $w = 0$ with $\eta = 0.1$: $\text{gradient} = (-3.333, -7.667)^T \rightarrow w = (0.333, 0.767)^T$.
* **One SGD step** on the single sample $(x = 2, y = 3)$ from $w = 0$ with $\eta = 0.1$: $\text{gradient} = (-3, -6)^T \rightarrow w = (0.3, 0.6)^T$.
* **Ridge with $\lambda = 1$** (bias not penalized): $w = (\tilde{X}^T \tilde{X} / N + \lambda \cdot \text{diag}(0, 1))^{-1} \tilde{X}^T y / N = (2.133, 0.6)^T$ — the slope shrinks from 1.5 to 0.6 and the intercept grows to compensate.

Reproduce all four results by hand before writing any code, then check your functions against them (the same example is reused in Tasks 5, 6, 8 and 9).

### 3.3 Numerical stability: two traps
Written naively, the sigmoid and softmax overflow for large scores, and the logarithm of a probability that rounds to 0 or 1 is infinite. Both are avoided by algebra, not by hoping the numbers stay small:

#### Worked example
* **Logistic loss:** For $z = 800$, the naive $\sigma(800)$ rounds to exactly $1.0$, so the naive loss gives `nan` for $y = 1$ ($0 - \log 0$) and `inf` for $y = 0$. Rewriting $l = \log(1 + e^z) - y \cdot z$, i.e., `np.logaddexp(0, z) - y * z`, gives the exact values 0 and 800.
* **Softmax:** The naive softmax of $[1000, 1001, 1002]$ overflows to `nan`. Because $\text{softmax}(s + c \cdot \mathbf{1}) = \text{softmax}(s)$ for any constant $c$, subtract $\max(s)$ first: the result is $[0.0900, 0.2447, 0.6652]$.

### 3.4 Hinge loss and the max-margin idea
The SVM does not ask for probabilities; it asks that the correct class win by a margin. For labels $y \in \{-1, +1\}$, the hinge loss is $\max(0, 1 - y \cdot f(x))$: zero once a sample is on the correct side by at least 1, linear in the violation otherwise. The two hyperplanes $f(x) = \pm 1$ are $2 / \|w\|$ apart, so minimizing $\|w\|$ widens the margin, and the samples that touch or violate it are the support vectors. The hinge loss is not differentiable at the kink, so we use a subgradient: with $V = \{i : y_i f(x_i) < 1\}$,
$$\frac{\partial J}{\partial w} = \lambda w - \frac{1}{N} \sum_{i \in V} y_i x_i$$
$$\frac{\partial J}{\partial b} = -\frac{1}{N} \sum_{i \in V} y_i$$

The multiclass version (Weston-Watkins) uses $l_i = \sum_{j \neq y_i} \max(0, S[i, j] - S[i, y_i] + \Delta)$ with $\Delta = 1$. A kernel replaces $x \cdot x'$ by $K(x, x')$ (e.g., the RBF kernel $\exp(-\gamma \|x - x'\|^2)$), which lets a linear separator in a feature space bend into a curved boundary in the original one.

### 3.5 From scratch vs. a library: matching the parameters
scikit-learn minimizes $C \cdot \sum \text{loss} + \frac{1}{2} \|w\|^2$. Dividing by $C \cdot N$ shows this is our objective with $\lambda = 1 / (C \cdot N)$. Two library calls compared with different parameters are not a comparison, so always convert:

| Model | From-scratch Objective | scikit-learn Equivalent | Parameter Conversion |
| :--- | :--- | :--- | :--- |
| **Ridge** | $\frac{1}{2N} \|\tilde{X}w - y\|^2 + \frac{\lambda}{2} \|w_1\|^2$ | `Ridge(alpha=a)` | $a = \lambda \cdot N$ |
| **Logistic** | $\text{mean log-loss} + \frac{\lambda}{2} \|w_1\|^2$ | `LogisticRegression(C=C)` | $C = 1 / (\lambda \cdot N)$ |
| **SVM** | $\text{mean hinge} + \frac{\lambda}{2} \|w_1\|^2$ | `SVC(kernel="linear", C=C)` | $C = 1 / (\lambda \cdot N)$ |

*($N$ is the number of training rows. Large $C$ means weak regularization.)*  
Libraries also differ from your code in stopping rules, solvers and, sometimes, in whether the intercept is penalized; when numbers disagree, finding out why is part of the assignment.

---

## 4. Datasets
All four datasets are classic, public and bundled inside scikit-learn, so there is nothing to download, no account to create and no link that can break. Each also has an original public home, listed below, for citation. None needs to be submitted.

| Dataset | Task | Size | Features/target | Loader |
| :--- | :--- | :--- | :--- | :--- |
| **Diabetes** | Regression | 442 patients | 10 features: age, sex, bmi, bp, s1–s6 (blood serum). Target: disease progression after one year. | `load_diabetes(scaled=False)` |
| **Breast Cancer Wisconsin (Diagnostic)** | Binary | 569 samples (212 malignant, 357 benign) | 30 measurements of cell nuclei. Target: malignant or benign. | `load_breast_cancer()` |
| **Digits (8×8)** | 10-class | 1,797 images | 64-pixel intensities (0–16). Target: the digit 0–9. | `load_digits()` |
| **Iris** | 3-class | 150 flowers (50 each) | 4 measurements (sepal and petal length / width). | `load_iris()` |

* **Diabetes:** pass `scaled=False`. The default version is already pre-scaled, which would hide the scaling lesson of Task 7.
* **Breast cancer:** scikit-learn codes malignant as 0 and benign as 1. Flip it so that malignant $= 1 =$ positive class: `y = 1 - data.target`.
* **Digits:** divide the pixels by 16 and do not standardize them (some pixel columns are constant, so $\sigma = 0$).

Cite them in your write-up.
* *Diabetes:* B. Efron, T. Hastie, I. Johnstone, R. Tibshirani, "Least Angle Regression," Annals of Statistics 32(2), 2004.
* *Breast cancer:* W. N. Street, W. H. Wolberg, O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis," 1993, UCI Machine Learning Repository.
* *Digits:* E. Alpaydin, C. Kaynak, "Optical Recognition of Handwritten Digits," UCI Machine Learning Repository.
* *Iris:* R. A. Fisher, "The use of multiple measurements in taxonomic problems," Annals of Eugenics 7(2), 1936.

### 4.1 Data protocol (identical for every team)
```python
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_tr, X_va, y_tr, y_va = train_test_split(
    X_tr, y_tr, test_size=0.25, random_state=42, stratify=y_tr)
```
Drop `stratify` for the diabetes regression data. This gives a 60/20/20 split, and every team's numbers are directly comparable. Your Task 1 output must match:

| Dataset | Train | Validation | Test | Total |
| :--- | :--- | :--- | :--- | :--- |
| **Diabetes** | 264 | 89 | 89 | 442 |
| **Breast cancer** | 341 | 114 | 114 | 569 |
| **Digits** | 1077 | 360 | 360 | 1797 |
| **Iris** | 90 | 30 | 30 | 150 |

* **Test-set discipline:** Test rows are used only to report a final number, after every choice ($\lambda$, learning rate, $C$, $\gamma$, threshold, features) has been fixed on validation data or cross-validation. Tuning on the test set costs 50% of the task's points.
* **Preprocessing statistics** come from training rows only. Standardize with $z = (x - \mu) / \sigma$ using the training $\mu$ and $\sigma$, applied unchanged to validation and test (if $\sigma = 0$, use $\sigma = 1$).

---

## 5. Setup
* Python 3.9+ with `numpy`, `pandas` and `matplotlib`. `scikit-learn` is allowed only as described in Section 8.
* A Jupyter notebook organized by Part, which runs top to bottom (*Restart & Run All*) in under 5 minutes on a laptop CPU. A vectorized implementation of every task takes seconds: no Python loops over samples (loops over epochs and batches are fine).
* **Conventions:** $\tilde{X} = [1 | X]$; losses are means over the samples of the set they are computed on; when you plot or report "loss", report the data term only (no regularizer) so runs with different $\lambda$ are comparable. Initialize $w = 0$.
* An epoch is one pass over the training set; with mini-batches, reshuffle every epoch and keep the last partial batch. Use `np.random.default_rng(42)` for all randomness. Labels: logistic $\{0, 1\}$, softmax $\{0, \dots, K-1\}$, SVM $\{-1, +1\}$ (convert with $2y - 1$).
* **Gradient check:** Central differences with $\epsilon = 1e-5$ ($1e-6$ for hinge losses) at a random point $w \sim \mathcal{N}(0, 0.1^2)$.
$$\text{Relative error} = \frac{\|g_{\text{analytic}} - g_{\text{numeric}}\|}{\max(\|g_{\text{analytic}}\|, \|g_{\text{numeric}}\|, 1e-12)}$$
must be below $1e-6$ ($1e-5$ for hinge losses). With many parameters (softmax, multiclass SVM), check at least 100 randomly chosen entries.
* Every plot has a title, labelled axes and a legend. Every figure or table is followed by a short interpretation in a markdown cell — results without interpretation earn at most half credit.

---

## 6. Tasks
Unless a task says "off-the-shelf" or "scikit-learn", it asks for a from-scratch implementation (Section 8). "Sanity" lines give ranges a correct implementation should land in; if you are outside them, debug before moving on.

### Part A: Data and toolkit (10 points)
1. Load the four datasets (Section 4), apply the split protocol of Section 4.1, and print the size of every split and the class counts of every classification split. Sizes must match the table, and class proportions must agree across splits to within one sample (stratification worked).
2. Implement a `Standardizer` (`fit`, `transform`; $\sigma = 0 \rightarrow 1$) and `add_bias(X)`. Verify that standardized training columns have mean 0 ($|\text{mean}| < 1e-9$) and std 1, while validation and test columns generally do not. In two sentences: why must $\mu$ and $\sigma$ come from the training rows only, and how would computing them on all rows make your test result misleading?
3. Implement `mse`, `rmse`, `r2`, `accuracy`, `confusion_matrix(y, pred, K)` (rows = true class, columns = predicted class), and per-class precision, recall and F1 from the confusion matrix plus their macro averages. Define precision $= 0$ for a class that is never predicted, and say so in a comment. Check everything against `sklearn.metrics` on random labels ($K=4, N=500$) to $1e-12$.
4. `grad_check(f, grad, w)` following the protocol of Section 5; it returns the relative error, and you will call it in every later Part.

---

### Part B: Linear regression (25 points)
**Dataset:** Diabetes, features standardized with training statistics, target left in its original units. Model $\hat{y} = \tilde{X}w$, $J(w) = \frac{1}{2N} \|\tilde{X}w - y\|^2$.

5. **Closed form.** Derive the normal equations from $\nabla J = 0$ (show the steps) and implement `normal_equation(X, y)` with `np.linalg.solve` on $\tilde{X}^T \tilde{X}$ — not `np.linalg.inv`.
   * Report the weights in a table with feature names, train / validation / test RMSE, test $R^2$ and $\text{cond}(\tilde{X}^T \tilde{X})$.
   * Verify: your weights match LinearRegression (fit on the same standardized data) to within $1e-6$.
   * *Sanity:* test $R^2$ between 0.40 and 0.50; condition number in the hundreds.
   * In three sentences: compare the signs and sizes of the weights of `s1`, `s2` and `bmi`. Why is interpreting individual weights risky when features are correlated?
6. **Gradient descent.** Implement batch GD from $w = 0$ and measure progress by the relative distance $\|w - w^*\| / \|w^*\|$ where $w^*$ is your Task 5 solution.
   * (a) Run 2000 epochs for each $\eta \in \{0.001, 0.01, 0.1, 0.5, 1.0\}$. Plot $J$ against epoch (log y-axis) for all runs on one figure, and tabulate the final $J$, the final relative distance, and the first epoch at which the distance drops below $1e-3$ (or "not reached").
   * (b) Compute $\lambda_{\max}$, the largest eigenvalue of $H = \tilde{X}^T \tilde{X} / N$. Show experimentally that $\eta = 0.95 \cdot (2 / \lambda_{\max})$ converges while $\eta = 1.05 \cdot (2 / \lambda_{\max})$ diverges, and derive why $2 / \lambda_{\max}$ is the threshold from $e(t+1) = (I - \eta H)e(t)$.
   * *Sanity:* exactly one of the five learning rates diverges, and exactly one reaches $1e-3$ within 2000 epochs.
7. **Why scaling matters.** Repeat Task 6(a) on the raw, unstandardized features (still with a bias column) for $\eta \in \{1e-8, 1e-6, 1e-5, 1e-4\}$.
   * Report $\text{cond}(\tilde{X}^T \tilde{X})$ and $2 / \lambda_{\max}$ for raw and for standardized features.
   * *Sanity:* the condition number jumps from the hundreds to the tens of millions; no raw run gets close to the optimal $J$ after 2000 epochs, and $\eta = 1e-4$ blows up.
   * In four sentences, link the condition number, the largest usable learning rate, and the number of epochs needed.
8. **SGD and mini-batch.** Implement mini-batch GD with batch size $B$ ($B=1$ is SGD, $B=N$ is batch GD).
   * On standardized features with $\eta = 0.01$ and 100 epochs, compare $B \in \{1, 16, 64, N_{\text{train}}\}$. Plot $J$ against epoch and $J$ against the number of parameter updates, in two panels.
   * Which batch size is best per epoch, which is best per update, and why does $B=1$ end up noisier? Repeat $B=1$ for $\eta \in \{0.001, 0.01, 0.1\}$ and comment on how the noise level changes.
9. **Ridge (L2).** For $J_\lambda(w) = \frac{1}{2N} \|\tilde{X}w - y\|^2 + \frac{\lambda}{2} \|w_{1:}\|^2$, derive $w = (\tilde{X}^T \tilde{X} / N + \lambda I_0)^{-1} \tilde{X}^T y / N$, where $I_0$ is the identity with its first diagonal entry set to 0, and implement it (reproduce the ridge result of the Section 3.2 worked example first).
   * Run it on (i) the 10 original features and (ii) a degree-2 expansion that you build yourself: all $x_i$ and all products $x_i x_j$ with $i \le j$, standardized with training statistics. *Note:* sex is coded 1/2, so $sex^2$ is an exact linear function of sex and the bias — drop that column, leaving 64 features.
   * For $\lambda \in \{0\} \cup \text{np.logspace}(-3, 1, 9)$ plot (a) every coefficient against $\lambda$ (log x-axis) and (b) validation RMSE against $\lambda$. Choose $\lambda^*$ on validation RMSE and report the test RMSE at $\lambda^*$ next to the $\lambda = 0$ test RMSE.
   * Verify on the 10 original features: batch GD on $J_\lambda$ (add $\lambda w_{1:}$ to the gradient; $\eta = 0.4$, 3000 epochs, $\lambda = 0.1$) reaches the closed form with relative distance below $1e-6$, and the closed form matches `Ridge(alpha = \lambda * N_train)`.
   * *Sanity:* on 10 features ridge barely helps (validation $\text{RMSE} \approx 51$ for every reasonable $\lambda$); on the 64-feature expansion $\lambda = 0$ is clearly worse on validation ($\approx 59$ vs. $\approx 51$ at the best $\lambda$) and $\text{cond}(\tilde{X}^T \tilde{X})$ is around $10^9$.
   * In four sentences: why is the gain from ridge small in (i) but large in (ii) (think $N$ versus $d$), and why must the bias not be penalized?
10. **From scratch vs. frameworks.** On the standardized 10 features, build one table comparing your normal equation, your batch GD ($\eta = 0.5$, 2000 epochs), your mini-batch GD ($B=16, \eta=0.01$, 100 epochs) and your ridge ($\lambda = 0.1$) with the off-the-shelf `LinearRegression`, `Ridge(alpha = \lambda * N_train)` and `SGDRegressor(penalty=None, learning_rate="constant", eta0` $\in \{0.001, 0.01, 0.1\}$, `max_iter=1000, tol=None, random_state=42)`.
    * For each, report test RMSE, $\|w - w^*\| / \|w^*\|$ and fit time (`time.perf_counter`).
    * *Sanity:* the exact solvers agree with each other to about $1e-10$, and `SGDRegressor` with `eta0 = 0.1` is clearly worse than with 0.001.
    * In three sentences: where do library and from-scratch results agree exactly, where not, and why?

---

### Part C: Logistic regression (20 points)
**Dataset:** Breast Cancer, standardized, malignant $= 1 =$ positive class. Model $p(y=1|x) = \sigma(w \cdot \tilde{x})$; $J(w) = -\frac{1}{N} \sum [y \log p + (1-y) \log (1-p)] + \frac{\lambda}{2} \|w_{1:}\|^2$.

11. **Derivation and stable implementation.** Derive $\nabla J = \frac{1}{N} \tilde{X}^T (p - y) + \lambda [0, w_{1:}]$ using $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, and show that the per-sample loss equals $\log(1 + e^z) - y \cdot z$.
    * Implement the loss with `np.logaddexp(0, z) - y * z` and a sigmoid that does not overflow for large $|z|$. Reproduce the $z = \pm 800$ example of Section 3.3 (naive formula vs. yours).
    * Verify: `grad_check` with $\lambda = 0.1$ gives relative error $< 1e-6$.
12. **Training and regularization.** Train with batch GD ($\eta = 0.5$, 3000 epochs) for $\lambda \in \{0, 1e-3, 1e-2, 1e-1, 1\}$.
    * Tabulate train accuracy, validation accuracy, validation loss and $\|w_{1:}\|$ for each $\lambda$. Choose $\lambda^*$ by validation loss, report the test accuracy once, and for $\lambda^*$ plot train / validation loss and accuracy against epoch.
    * Also run $\eta \in \{0.01, 0.1, 1, 5, 20\}$ for 1000 epochs at $\lambda = 0.01$ and tabulate the final training loss.
    * *Sanity:* $\lambda = 1$ is clearly over-regularized (validation loss several times larger than at the best $\lambda$); $\eta = 0.01$ is still under-trained after 1000 epochs, and $\eta = 20$ fails to converge.
13. **Separability.** Train with $\lambda = 0$ for 20,000 epochs ($\eta = 0.5$) and plot $\|w_{1:}\|$ and the training loss against epoch (log x-axis). The weights keep growing while the loss keeps shrinking. Is the training set linearly separable? Argue from your curves, then explain why the minimizer does not exist in that case and how L2 regularization fixes it.
14. **Off-the-shelf comparison.** For every $\lambda$ of Task 12 fit `LogisticRegression(C = 1 / (\lambda * N_train))` (for $\lambda = 0$ use `penalty=None`).
    * Verify: for $\lambda = 0.01$ (with `tol=1e-12, max_iter=100000`) your weights, including the bias, match scikit-learn's to relative error below $1e-4$, and the test predictions agree.
    * Sweep $C \in \{0.001, 0.01, 0.1, 1, 10, 100, 1000\}$ and tabulate train / validation / test accuracy.
    * Compare the solvers `lbfgs`, `liblinear` and `saga` at one $C$ (coefficients, iterations, time). `liblinear` also penalizes the intercept — what does that change?
    * *Sanity:* $C = 0.001$ is clearly under-fit; for $C \ge 100$ training accuracy reaches 1.0 while validation accuracy falls.
15. **Evaluation beyond accuracy ($\lambda = 0.01$ model).**
    * At threshold 0.5 report the test confusion matrix (positive = malignant), precision, recall and F1.
    * Implement the ROC curve from scratch (sort samples by score, descending; sweep the threshold over the distinct scores; compute TPR and FPR) and the AUC by the trapezoidal rule. Plot the validation ROC curve with the AUC in the legend, and verify the AUC against `roc_auc_score` to within $1e-6$.
    * **Threshold selection:** on the validation set choose the largest threshold $t$ for which validation recall equals 1. Report the test confusion matrix, precision and recall at $t$ next to the 0.5 results.
    * In four sentences: what are the costs of a false negative and of a false positive in a screening setting, and how much should you trust a $t$ tuned on only 43 validation positives?
16. **The boundary in original coordinates.** Train logistic regression ($\lambda = 0, \eta = 0.5$, 5000 epochs) on the two features mean radius and mean texture only, standardized.
    * Derive that the weights in the original (unstandardized) coordinates are $w_j^{\text{orig}} = w_j / \sigma_j$ and $w_0^{\text{orig}} = w_0 - \sum_j w_j \mu_j / \sigma_j$, and draw the decision line over the raw data points.
    * Verify: scores computed with the standardized and with the converted weights agree to $1e-9$.

---

### Part D: Softmax classifier (15 points)
**Dataset:** Digits (pixels / 16, no standardization). Scores $S = \tilde{X}W$ (an $N \times K$ matrix), $P = \text{softmax}(S)$ row-wise; $L(W) = -\frac{1}{N} \sum \log P[i, y_i] + \frac{\lambda}{2} \|W_{1:}\|^2$ where $W_{1:}$ excludes the bias row.

17. **Stable softmax and gradient.** Derive $\frac{\partial L}{\partial W} = \frac{1}{N} \tilde{X}^T (P - Y) + \lambda [0; W_{1:}]$, with $Y$ the one-hot label matrix (hint: $\partial l / \partial S[i, k] = P[i, k] - Y[i, k]$).
    * Implement softmax with the max-subtraction trick and the cross-entropy through log-sum-exp (never `np.log(softmax(...))`). Prove in one line that $\text{softmax}(s + c \cdot \mathbf{1}) = \text{softmax}(s)$ and reproduce the $[1000, 1001, 1002]$ example.
    * Verify: at $W = 0$ the loss equals $\ln 10 \approx 2.3026$ (explain why), and `grad_check` on 100 random entries of $W$ ($\lambda = 0.1$) gives relative error $< 1e-6$.
18. **Training and model selection.** Mini-batch GD, $B = 64$, 100 epochs.
    * (a) With $\lambda = 0$ run $\eta \in \{0.01, 0.1, 0.5, 1.0\}$. Plot train / validation loss and accuracy against epoch, tabulate the final values and choose $\eta^*$ by the lowest final validation loss.
    * (b) With $\eta^*$ run $\lambda \in \{0, 1e-4, 1e-3, 1e-2, 1e-1\}$. Choose $\lambda^*$ by validation accuracy (ties $\rightarrow$ larger $\lambda$) and report the test accuracy once.
    * *Sanity:* best validation accuracy between 0.95 and 0.98; $\eta = 0.01$ is clearly under-trained after 100 epochs; $\lambda = 0.1$ is clearly too strong.
19. **Off-the-shelf comparison.** Fit scikit-learn's `LogisticRegression` (multinomial by default, `max_iter=10000`) with $C = 1 / (\lambda \cdot N_{\text{train}})$ for the same $\lambda$ grid, and sweep $C \in \{0.1, 1, 10, 100\}$. Tabulate validation and test accuracy next to your own. For $\lambda^*$ your test predictions should agree with scikit-learn's on at least 97% of the test images.
20. **Error analysis.**
    * Plot the $10 \times 10$ test confusion matrix as a heat map and tabulate per-class precision, recall and F1. List the three most confused (true $\rightarrow$ predicted) pairs and show six misclassified test digits as $8 \times 8$ images titled "true / predicted".
    * Reshape each class's 64 weights (without the bias) into an $8 \times 8$ image and show the ten side by side.
    * In four sentences: which digits are hardest, and why does that make sense for a linear model on raw pixels?
21. **Softmax with $K = 2$ is logistic regression.** Prove that $P(y=1|x) = \sigma((w_1 - w_0)^T \tilde{x})$ for a two-class softmax, then verify it numerically: with a random $31 \times 2$ weight matrix and the standardized breast-cancer test features, the two probabilities differ by less than $1e-12$.
22. **Seeing the boundaries.** On Iris, standardize petal length and petal width and train your softmax classifier (full batch, $\eta = 0.5$, 2000 epochs) for $\lambda \in \{0, 1\}$. Plot the three decision regions with the training points (write your own small `plot_decision_regions` using `contourf` on a mesh grid), and compare with the regions of scikit-learn's `LogisticRegression` at the matching $C$.

---

### Part E: Support vector machines (20 points)
Binary soft-margin linear SVM: $f(x) = w \cdot x + b$, $y \in \{-1, +1\}$, $J(w, b) = \frac{\lambda}{2} \|w\|^2 + \frac{1}{N} \sum \max(0, 1 - y_i f(x_i))$, with the subgradient of Section 3.4. Do not regularize $b$.

23. **Linear SVM from scratch** (Breast Cancer, standardized, labels $\pm 1, \lambda = 0.01$).
    * Implement the objective and subgradient, and pass `grad_check` at a random point ($\epsilon = 1e-6$, tolerance $1e-5$).
    * Train with full-batch subgradient descent for 3000 iterations under three step-size schedules: constant $\eta = 0.1$, constant $\eta = 1.0$, and $\eta_t = 1.0 / \sqrt{t}$. Plot the objective (log y-axis) and validation accuracy against iteration for all three.
    * In four sentences: why can a constant step not settle exactly at the minimum of a hinge objective (what happens to the subgradient near the optimum), why does $\eta_t = 1 / \sqrt{t}$ avoid this, and why can the smaller constant step still win after 3000 iterations?
24. **Against scikit-learn.** Run 20,000 iterations with $\eta_t = 1.0 / \sqrt{t}$ and compare with `SVC(kernel="linear", C = 1 / (\lambda * N_train))` on the same data:
    * The objective values (within $1e-3$ relative), the cosine similarity of the two weight vectors ($\ge 0.99$), test-prediction agreement ($\ge 98\%$), the margin width $2 / \|w\|$ and your number of points with $y_i f(x_i) \le 1$ against `n_support_.sum()` (within 5).
    * Then sweep $\lambda \in \{1e-4, 1e-3, 1e-2, 1e-1, 1\}$ ($C = 1 / (\lambda \cdot N_{\text{train}})$) and tabulate validation accuracy, margin width and number of support vectors for yours, `SVC(kernel="linear")` and `LinearSVC(loss="hinge")`. If the three disagree somewhere, find out why.
25. **Multiclass hinge vs. softmax** (Digits, pixels / 16). Use the scores $S = \tilde{X}W$ of Part D and the Weston-Watkins loss with $\Delta = 1$.
    * Define $B$ (an $N \times K$ matrix) with $B[i, j] = 1$ if $j \neq y_i$ and $S[i, j] - S[i, y_i] + \Delta > 0$, and $B[i, y_i] = -\sum_{j \neq y_i} B[i, j]$. Show that $\frac{\partial L}{\partial W} = \frac{1}{N} \tilde{X}^T B + \lambda [0; W_{1:}]$ and implement it fully vectorized.
    * Verify: the loss at $W = 0$ equals $\Delta \cdot (K - 1) = 9$ exactly, and `grad_check` on 100 random entries gives relative error $< 1e-5$.
    * Train exactly as in Task 18 ($B = 64$, 100 epochs; $\eta \in \{0.01, 0.1, 0.5\}$ chosen by validation loss, then $\lambda \in \{0, 1e-4, 1e-3, 1e-2\}$ by validation accuracy) and report validation and test accuracy next to the softmax results.
    * **Toy analysis.** For a sample of true class 0 with scores (a) $[10, -5, -5]$, (b) $[100, -50, -50]$, (c) $[3.2, 5.1, -1.7]$, compute both the multiclass SVM loss and the softmax cross-entropy. *Sanity:* SVM 0, 0, 2.9; softmax $\approx 6 \times 10^{-7}$, 0, 2.04. What does the SVM loss "stop caring about" once margins are satisfied, what does softmax keep pushing for, and what does that mean for the learned scores and for probability estimates?
26. **Kernels and $C$** (off-the-shelf, Breast Cancer, standardized).
    * Fit `SVC` with $C = 1$ and kernels `linear`, `polynomial` (`degree=3, coef0=1, gamma="scale"`) and `RBF` (`gamma="scale"`). Tabulate train / validation / test accuracy and the number of support vectors.
    * Fit a linear `SVC` for $C \in \{0.001, 0.01, 0.1, 1, 10, 100\}$ and tabulate validation accuracy, number of support vectors and margin width $2 / \|w\|$.
    * *Sanity:* as $C$ grows the margin shrinks and the number of support vectors falls (from over 150 to about 20) while training accuracy rises toward 1.0.
    * Relate $C$ to $\lambda$ via $\lambda = 1 / (C \cdot N)$: what does a large $C$ ask the SVM to do?
27. **Effect of $\gamma$** (off-the-shelf). On the two features mean radius and mean texture (standardized) fit an RBF `SVC` with $C = 1$ for $\gamma \in \{0.01, 0.1, 1, 10, 100\}$. Tabulate train accuracy, validation accuracy and number of support vectors, and plot the decision regions for three of the $\gamma$ values with the support vectors circled. *Sanity:* the largest $\gamma$ gives a very high training accuracy but a collapsing validation accuracy; the smallest $\gamma$ behaves almost like a linear model.
28. **Tuning on Digits** (off-the-shelf). Run `GridSearchCV` for an RBF `SVC` on pixels / 16 over $C \in \{0.1, 1, 10, 100\}$ and $\gamma \in \{1e-4, 1e-3, 1e-2, 1e-1, 1\}$ with `cv=StratifiedKFold(5, shuffle=True, random_state=42)`, fitted on the training rows (cross-validation replaces the validation set here).
    * Show a heat map of the mean CV accuracy, report the best parameters, and report the test accuracy once.
    * *Sanity:* best CV accuracy and test accuracy both around 0.98 or higher.
    * In three sentences: the good cells lie roughly along a diagonal — why do $C$ and $\gamma$ trade off against each other?

---

### Part F: Comparison and synthesis (10 points)
30. **One framework, four losses.** Fill in the table below in your notebook, with every entry derived (not looked up) and consistent with your code. $s$ is the raw score of one sample (a vector of $K$ scores for the multiclass models). Then answer: three of the four gradients $\partial l / \partial s$ have the form "prediction - target"; which three, and what does the exception tell you about the hinge loss?

| Model | Per-sample loss $l(s, y)$ | $\partial l / \partial s$ | Output meaning |
| :--- | :--- | :--- | :--- |
| **Linear regression** | $\frac{1}{2}(s - y)^2$ | $s - y$ | Real-valued target estimate |
| **Logistic regression** | $\log(1 + e^z) - y \cdot z \quad (z = s \text{ if } y \in \{0, 1\})$ | $\sigma(s) - y$ | Probability $P(y=1\|x)$ |
| **Softmax classifier** | $-\log \frac{e^{s_{y}}}{\sum_j e^{s_j}}$ | $P - Y$ | Probability vector over $K$ classes |
| **Binary/multiclass SVM** | $\max(0, 1 - y \cdot s)$ / Weston-Watkins | $-y \cdot \mathbf{1}(y \cdot s < 1)$ / subgradient | Uncalibrated margin / score |

31. **Conclusions** (at most 400 words, grounded in your own results).
    * (a) When would you choose ridge regression, logistic regression, softmax, a linear SVM, a kernel SVM?
    * (b) Which models give calibrated probabilities and which give only margins, and why?
    * (c) How does each loss (squared, logistic, hinge) treat a badly misclassified outlier?
    * (d) How do training and prediction cost scale with $N$ and $d$ for the linear models versus the kernel SVM?
    * (e) What surprised you most in this assignment?

---

### Bonus (up to 10 extra points)
* **Simplified SMO (5 points).** Implement the simplified SMO algorithm (Platt; see the Stanford CS229 "Simplified SMO" notes) for the soft-margin dual with an RBF kernel on the two-feature Breast Cancer training rows ($y = \pm 1, C = 1$): pick a pair $(\alpha_i, \alpha_j)$ that violates the KKT conditions (tolerance $1e-3$), solve the two-variable subproblem in closed form, clip to the box, update $b$, and stop after 20 consecutive passes without change. Check $0 \le \alpha_i \le C$ and $|\sum \alpha_i y_i| < 1e-6$, and report the test-prediction agreement and the number of support vectors against `SVC(kernel="rbf", C=1, gamma=1)`.
* **Class imbalance (5 points).** From your Breast Cancer training split keep all benign rows and a random 15% of the malignant rows (`np.random.default_rng(0).choice`, without replacement). Train logistic regression ($\lambda = 0.01, \eta = 0.1$, 3000 epochs) (i) unweighted and (ii) with class weights $w_c = N / (2 \cdot N_c)$ in a weighted mean loss. Report test precision and recall for both, implement a precision-recall curve from scratch, and explain in at most 100 words why accuracy is a misleading metric here.

---

## 7. Deliverables
1. One Jupyter notebook (`.ipynb`) containing all code, outputs, plots, derivations (typed in markdown / LaTeX cells) and your written answers as markdown, organized by Part.
2. A PDF export of that notebook with all figures visible.
3. **Do not submit any data:** the notebook loads every dataset through `scikit-learn`, as in Section 4.

---

## 8. Allowed Tools and Academic Integrity
You may use `numpy`, `pandas` and `matplotlib` freely. In every from-scratch task you may not use scikit-learn estimators, PyTorch, TensorFlow, JAX, or any automatic differentiation: the point is to derive and build these mechanisms yourself, and importing them defeats the purpose; it will be treated as not completing the task, not as a shortcut. scikit-learn is allowed in exactly three places:
1. Loading the datasets and `train_test_split`;
2. The reference checks that a task explicitly asks for (for example `sklearn.metrics`, `LinearRegression`, `roc_auc_score`);
3. The tasks marked off-the-shelf or scikit-learn (`Ridge`, `SGDRegressor`, `LogisticRegression`, `SVC`, `LinearSVC`, `GridSearchCV`).

If in doubt, ask first.

All use of Artificial Intelligence (AI) must be explicitly disclosed. You must clearly mark the exact beginning and end of any AI-generated sections using comments or citations. AI-generated content must remain completely separate and cannot be seamlessly interwoven with your original work. Any violation of this policy will result in the immediate rejection of your project.

**Our Philosophy:** The goal of this policy is not to ban AI, but to maintain academic transparency and ensure you are achieving the required learning outcomes. AI is a valuable tool for accelerating your workflow once foundational skills are mastered, but it should not be used as a substitute for developing those skills in the first place.

---

## 9. Grading Rubric

| Section | Points | What earns full credit |
| :--- | :--- | :--- |
| **A — Data & toolkit** | 10 | Protocol followed, split sizes match, metrics and gradient checker verified |
| **B — Linear regression** | 25 | Correct derivations; GD behaviour explained through conditioning and step size; mini-batch and ridge analysis; scratch vs. library compared fairly |
| **C — Logistic regression** | 20 | Stable implementation, gradient and scikit-learn verification, regularization and separability explained, evaluation beyond accuracy |
| **D — Softmax** | 15 | Stable softmax, verified gradient, model-selection discipline, error analysis, $K=2$ equivalence |
| **E — SVMs** | 20 | Hinge subgradients verified, comparison with scikit-learn over several hyperparameters, kernel / $C$ / $\gamma$ analysis, dual understanding |
| **F — Synthesis** | 10 | Unified derivations, fair experiments, conclusions grounded in the student's own results |
| **Bonus** | up to 10 | Either bonus attempted with a clear, correct comparison |

* A task whose verification ("verify", "check") is missing or fails earns at most 50% of its points.
* Results without interpretation earn at most half credit.
* Tuning on the test set costs 50% of the affected task.
* A notebook that does not run top to bottom is graded only on the parts that run.

---

### Final Notes
1. You should work in groups of exactly **FOUR**, not finding a team is **NOT** an excuse.
2. You should deliver a python notebook attached with the comments in markdown cells, you should export it as pdf.
3. We will need both the pdf and the notebook in zipped file.
4. You should deliver with a naming scheme `id_assignment2.zip`.
5. Delivery will be ignored if you didn't follow the naming scheme provided in 4, any one of the team ids can be used.
6. Any form of academic dishonesty, including but not limited to using AI tools blindly (such as ChatGPT or other code generation platforms), copying open-source code without proper attribution, or engaging in 'vibe coding' without genuine understanding, will be considered a serious violation and will be heavily penalized.

---
**Instructors & TAs:**  
* Dr. Ahmed El-Sayed  
* Eng. Youssef El-Ebiary  
* Eng. Sohail Elganagy  
* Eng. Nour Mohamed  
* Eng. Omar Abourida  