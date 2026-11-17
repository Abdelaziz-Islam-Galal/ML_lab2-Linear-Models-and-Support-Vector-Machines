# ML Assignment 2 — Team Plan
---

## 1. Steps

Only step 4 blocks the others. Everything after it runs in parallel until the merge.

1. **Lock the team and the owners.** Confirm the group of exactly four and assign Owners 1–4 (section 2).
2. **Set up one shared workspace.** Use a Git repo or a shared Drive folder with one notebook per Part: `part_A.ipynb` … `part_E.ipynb`.
3. **Agree the conventions** in section 4 before anyone writes model code.
4. **Build Part A first (Owner 1, by Nov 3).** This covers the splits, the Standardizer, `add_bias`, the metrics and `grad_check`. Everyone else imports it.
5. **Derive on paper before coding.** Each owner writes out the gradient for their model and reproduces the PDF's worked examples by hand. This needs no code, so do it while Part A is being built.
6. **For each task, work in this order:** implement → pass the **Verify** check → run the experiments → land inside the **Sanity** range → write the **interpretation** cell.
7. **Fill Part F.** Each owner writes their model's row of the Task 30 table. One person drafts the Task 31 conclusions (400 words max).
8. **Merge into one notebook.** Check that Restart & Run All finishes in under 5 minutes. Add the four dataset citations and the AI-disclosure markers.
9. **Export to PDF, zip, submit** as `<id>_assignment2.zip` (`.ipynb` + `.pdf`).

---

## 2. Who does what

Each owner keeps one dataset and one training loop, so nobody waits on anybody else after Part A.

| Owner               | Parts                          | Tasks         | Points         | Notes                                                                                                                             |
|---------------------| ------------------------------ | ------------- | -------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Owner 1: Abdelazziz | A + B (linear regression)      | 1–10          | 35             | A is about half a day of work but blocks everyone, so ship it by Nov 3. B uses only Diabetes.                                     |
| Owner 2: Gaweesh    | C (logistic) + K=2 proof       | 11–16, 21     | 20 + part of D | Breast Cancer. Task 21 reuses Owner 3's softmax. *Optional:* class-imbalance bonus.                                               |
| Owner 3: ______     | D (softmax) + multiclass hinge | 17–20, 22, 25 | 15 + part of E | Digits + Iris. Task 25 reuses the Task 18 mini-batch loop.                                                                        |
| Owner 4: ______     | E (SVMs)                       | 23, 24, 26–28 | rest of E      | Breast Cancer + Digits. Mostly sklearn after 23–24. *Optional:* SMO bonus. Also the **reviewer**: reruns everyone's Verify cells. |
| Everyone            | F                              | 30, 31        | 10             | Own row of the Task 30 table. Owner 2 drafts Task 31. Owner 1 runs the final merge.                                               |

---

## 3. Schedule

| Date       | Checkpoint                                                                               | Who               |
| ---------- | ---------------------------------------------------------------------------------------- | ----------------- |
| Sun Nov 1  | Owners assigned, repo/folder created, conventions agreed                                 | All               |
| Tue Nov 3  | Part A done and shared; everyone's derivations done on paper, worked examples reproduced | Owner 1 / All     |
| Sat Nov 7  | **Every Verify check in your tasks passes** (grad checks, sklearn matches)               | All               |
| Tue Nov 10 | All experiments + plots done, inside the Sanity ranges                                   | All               |
| Wed Nov 11 | Interpretation cells written; your Part F row filled                                     | All               |
| Thu Nov 12 | Merged notebook; Restart & Run All < 5 min; Task 31 conclusions in                       | Owner 1 + Owner 2 |
| Fri Nov 13 | PDF export, zip, **submit**                                                              | Owner 1           |
| Sat Nov 14 | Buffer (real deadline)                                                                   | —                 |

> Fill in each person's midterm dates here and move their checkpoints around them: ______

---

## 4. Shared conventions (agree before coding)

These are the PDF's Section 5 rules plus what we need so four notebooks merge cleanly.

- **Data access:** Part A exposes one dict, e.g. `data["diabetes"]["X_tr"]`, `["y_va"]` etc. Don't create bare globals like `X_tr` in your part, because they'll collide at merge time. Prefix with your part (`bc_X_tr`) or keep them inside functions.
- **Shared helpers live in Part A only:** `Standardizer`, `add_bias`, `mse`, `rmse`, `r2`, `accuracy`, `confusion_matrix`, `precision_recall_f1`, `grad_check`. Don't write your own copies.
- **While working separately:** start each `part_X.ipynb` with `%run part_A.ipynb`. At merge time the parts are just concatenated.
- **Rules from the PDF:**
  - `w = 0` init
  - `np.random.default_rng(42)` for all randomness
  - never regularize the bias
  - reported/plotted loss = data term only
  - reshuffle every epoch, keep the last partial batch
  - no Python loops over samples
- **Labels:** logistic {0,1}, softmax {0..K−1}, SVM {−1,+1} via `2y − 1`. Breast cancer: `y = 1 - target`. Digits: `/16`, no standardizing. Diabetes: `scaled=False`.
- **Parameter conversion (sklearn):** `Ridge(alpha=λ·N_train)`, `LogisticRegression(C=1/(λ·N_train))`, `SVC(C=1/(λ·N_train))`.
- **Plots:** title, axis labels, legend, every time. Every plot/table is followed by a markdown interpretation cell.
- **No sklearn in from-scratch tasks** except loading, `train_test_split`, and the explicit reference checks.
- **AI disclosure:** any AI-generated code or text must be wrapped in clearly marked begin/end comments, kept separate from your own work. Missing markers = **project rejected**.

---

## 5. Crunch rules (where the points are)

Midterm weeks mean we can't do everything perfectly. Protect the points in this order:

1. **Verify checks first.** A task whose verification is missing or fails is capped at 50%. Get the check green before tuning plots.
2. **Interpretation cells right away.** Results without interpretation are also capped at 50%. Write 2–4 sentences while the result is fresh; don't leave it all for Nov 11.
3. **Never touch the test set until choices are fixed.** Tuning on test costs 50% of that task.
4. **The notebook must run top to bottom.** If it doesn't, only the parts that run get graded. Run Restart & Run All on your own part at least once before Nov 10.
5. **Watch the runtime (5 min total).** The slow spots are Task 13 (20k epochs), Task 24 (20k iterations) and Task 28 (GridSearchCV, 100 fits). Keep them vectorized and pass `n_jobs=-1` to GridSearchCV.
6. **Bonus last.** Only start one if your part is done by Nov 12.
7. **Sanity ranges are free debugging.** If you're outside one, stop and fix it before moving on.