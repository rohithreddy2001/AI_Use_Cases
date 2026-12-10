# Deep Learning Project 1: Fashion Product Classification with Dense Neural Networks

**Complete Technical Documentation, Experimental Log & Reproducibility Guide**

---

## 1. Project Overview & Objectives
This project develops and evaluates a dense neural network (Multi-Layer Perceptron, MLP) system to automatically classify fashion products from grayscale images using the **Fashion-MNIST** dataset. Rather than optimizing blindly for a single metric, the workflow demonstrates disciplined, reproducible Deep Learning engineering:
1. **Exploratory Data Analysis & Preprocessing (Task 1)**
2. **Classical Machine Learning Reference Baselines (Task 2)**
3. **Pipeline Verification & Diagnostic Sanity Checks (Task 3)**
4. **Systematic, Hypothesis-Driven MLP Development (Task 4)**
5. **Held-Out Test Evaluation & Computational Trade-Offs (Task 5)**
6. **Confusion Matrix & Error Analysis (Task 6)**
7. **Retail Deployment & Risk Assessment (Task 7)**
8. **Final Reflection & Future Improvements**

---

## 2. Repository Structure & File Manifest

```text
fashion-mnist-mlp-classification/
├── DOCUMENTATION.md                        # Complete technical & experimental documentation (this file)
├── readme.txt                              # Quickstart guide, repository layout, and results summary
├── requirements.txt                        # Pinned minimum Python package dependencies
├── src/
│   └── fashion_mnist_pipeline.py           # End-to-end reproducible Python script (Tasks 1–6)
├── notebooks/
│   └── tasks_per_cell.ipynb                # Interactive Jupyter/Colab notebook organized by task
├── presentation/
│   ├── Fashion_MNIST_Editorial_Deck.pptx   # Final 8-slide in-class presentation deck
│   └── presentation_script.html            # 3-person spoken script and timing guide
├── figures/
│   ├── task1_sample_grid.png               # Representative 28x28 training image per category
│   ├── task1_class_distribution.png        # Stratified training class counts (5,000 per class)
│   ├── task3_tiny_overfit.png              # 16-sample micro-batch overfitting loss curve
│   ├── task4_mlp_learning_curves.png       # Validation accuracy & cross-entropy loss across MLP-1..5
│   ├── task5_confusion_matrix.png          # 10x10 test confusion matrix for final model (MLP-5)
│   └── task6_misclassified_examples.png    # Top 10 highest-confidence test set mistakes
└── results/
    └── experiment_metrics.json             # Serialized JSON of all baseline, validation, and test metrics
```

---

## 3. Environment Setup & Reproducibility

### 3.1 Reproducibility Controls
All experiments enforce deterministic execution with `SEED = 42` across Python's `random`, `PYTHONHASHSEED`, `numpy.random`, `tensorflow.random`, and scikit-learn `random_state` parameters.

### 3.2 Installation & Execution
```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the complete pipeline
python src/fashion_mnist_pipeline.py
```
*Note: Running `notebooks/tasks_per_cell.ipynb` in VS Code or Google Colab executes the exact same workflow cell-by-cell and displays all figures inline.*

---

## 4. Detailed Methodology & Experimental Results

### 4.1 Task 1 — Understanding the Data & Preprocessing
* **Dataset Source:** `tensorflow.keras.datasets.fashion_mnist` (70,000 total grayscale images of size $28 \times 28$ pixels, `uint8` intensities in $[0, 255]$ across 10 balanced clothing categories).
* **Stratified Data Partitioning:**
  * **Training Set:** `50,000` images (`5,000` per class) — used exclusively to fit models and preprocessing scalers.
  * **Validation Set:** `10,000` images (`1,000` per class) — carved from the original 60,000 training images via `train_test_split(..., stratify=y_train_full, random_state=42)` for model selection and tuning.
  * **Test Set:** `10,000` images (`1,000` per class) — the official held-out test split, touched only once during Task 5.
* **Key Exploratory Findings:**
  * **Zero Class Imbalance:** Every split maintains exact class parity.
  * **Two Visual Regimes:** Footwear and accessories (*Trouser*, *Sandal*, *Sneaker*, *Bag*, *Ankle boot*) exhibit distinct silhouettes, whereas upper-body garments (*T-shirt/top*, *Pullover*, *Coat*, *Shirt*) share nearly identical boxy outer contours.
  * **Flattening Trade-Off:** Reshaping $28 \times 28 \rightarrow 784$ converts images into 1D vectors required by dense layers, discarding 2D spatial neighborhood relationships (collars, buttons, sleeve seams).
* **Leakage-Free Preprocessing:** All pixel intensities were rescaled to $[0, 1]$ (`X / 255.0`). For linear models sensitive to feature variance, `StandardScaler` was fitted **strictly on the 50,000 training samples** (`fit_transform`) before applying `.transform()` to validation and test splits.

---

### 4.2 Task 2 — Classical Machine Learning Baselines
Four reference baselines were trained and evaluated on the identical 50k / 10k split:

| Model | Val Accuracy | Val Macro F1 | Train Time | Test Accuracy | Test Macro F1 | Test Inference (10k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy (Most Frequent)** | 10.00% | 0.0182 | 0.00s | 10.00% | 0.0182 | 0.000s |
| **Logistic Regression** | 85.91% | 0.8586 | 57.90s | 83.91% | 0.8382 | 0.024s |
| **k-NN ($k=5$, Euclidean)** | 85.95% | 0.8591 | 0.01s | 84.96% | 0.8490 | 21.341s |
| **Random Forest (200 trees)** | **88.57%** | **0.8847** | 101.18s | **87.50%** | **0.8737** | 0.570s |

*Notes:* `LogisticRegression(max_iter=300, C=0.1, solver="lbfgs")` reached its 300-iteration convergence limit on 784 correlated pixel features. `k-NN` has near-zero fit time (`0.01s`) because it memorizes training vectors, resulting in high inference latency (`21.341s` on 10,000 test images). **Random Forest** (`max_depth=25`) established a strong non-linear benchmark at **88.57% validation** and **87.50% test accuracy**.

---

### 4.3 Task 3 — Sanity Checks & Pipeline Verification
Three diagnostic checks confirmed pipeline correctness prior to architecture tuning:
1. **Expected vs. Observed Initial Loss:** For 10 balanced classes under random initialization, theoretical cross-entropy loss is $-\ln(1/10) = \mathbf{2.3026}$. Evaluating an untrained `[784 -> 128 -> 10]` network yielded **2.5469**, confirming proper softmax output scaling and `sparse_categorical_crossentropy` loss formulation.
2. **Gradient Flow Verification:** A single forward-backward step via `tf.GradientTape` produced strictly positive L2 gradient norms across all weight and bias tensors (`[95.2621, 7.2209, 37.0400, 8.2186]`), verifying healthy backpropagation with zero dead layers.
3. **16-Sample Micro-Batch Overfitting:** Disabling regularization and training a `[784 -> 128 -> 64 -> 10]` network on 16 training samples drove training loss down to **0.000029** with **100.00% accuracy** within ~20 epochs, proving optimization and representational capacity.

---

### 4.4 Task 4 — Systematic MLP Development
All neural network iterations shared **ReLU** hidden activations, **Sparse Categorical Cross-Entropy** loss, **Adam** optimization (`batch_size=128`), and **EarlyStopping** (`monitor="val_loss"`, `patience=6`, `restore_best_weights=True`):

| Iteration | Architecture & Design Change | Hypothesis / Rationale | Val Acc | Val Loss | Train Time |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **MLP-1** | `[128]` single hidden layer | Minimal neural baseline to test linear combinations | 89.35% | 0.3087 | 41.1s |
| **MLP-2** | `[256, 128]` two hidden layers | Add depth without regularization | 88.34% | 0.3246 | 25.6s |
| **MLP-3** | `[512, 256, 128]` three hidden layers | Increase representational width and depth | 89.19% | 0.3095 | 57.5s |
| **MLP-4** | `[512, 256, 128]` + `Dropout(0.3)` + `L2(1e-4)` | Curb overfitting observed in wide layers | 89.51% | 0.3700 | 120.8s |
| **MLP-5** | `[512, 256, 128]` + `BatchNorm` + `Dropout(0.25)` + `ReduceLROnPlateau` | Stabilize internal activations and refine late-epoch convergence | **90.46%** | 0.3548 | 140.4s |

---

### 4.5 Task 5 — Final Test Set Evaluation & Decision Making
Evaluating **MLP-5** on the untouched 10,000-image test set:
* **Test Accuracy:** **89.23%** (`+1.73%` over Random Forest's `87.50%`, representing `173` fewer misclassifications per 10,000 products).
* **Test Macro F1-Score:** **0.8917** (vs. `0.8737` for Random Forest, `0.8490` for k-NN, and `0.8382` for Logistic Regression).
* **Test Inference Latency:** **0.814s** across 10,000 images (`26.2×` faster than k-NN's `21.341s` and comparable to Random Forest's `0.570s`).
* **Generalization Gap:** Only `-1.23%` from validation (`90.46%`) to test (`89.23%`), confirming that Early Stopping, Dropout, L2 weight decay, and Batch Normalization prevented validation overfitting.

---

### 4.6 Task 6 — Error Analysis & Per-Class Breakdown

| Category | Precision | Recall | F1-Score | Support | Primary Error Pattern |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Trouser** | 0.9899 | 0.9780 | **0.9839** | 1,000 | 978 correct; 13 predicted as Dress |
| **Sandal** | 0.9756 | 0.9580 | **0.9667** | 1,000 | 958 correct; 29 predicted as Sneaker |
| **Bag** | 0.9485 | 0.9760 | **0.9621** | 1,000 | 976 correct; minimal cross-class error |
| **Ankle boot** | 0.9761 | 0.9380 | **0.9567** | 1,000 | 938 correct; 51 predicted as Sneaker |
| **Sneaker** | 0.9199 | 0.9760 | **0.9471** | 1,000 | 976 correct; 13 predicted as Ankle boot |
| **Dress** | 0.8833 | 0.9160 | **0.8994** | 1,000 | 916 correct; 30 as Coat, 20 as Shirt |
| **T-shirt/top** | 0.8257 | 0.8670 | **0.8459** | 1,000 | 867 correct; 82 predicted as Shirt |
| **Pullover** | 0.8379 | 0.8010 | **0.8190** | 1,000 | 801 correct; 86 as Coat, 71 as Shirt |
| **Coat** | 0.8182 | 0.8100 | **0.8141** | 1,000 | 810 correct; 75 as Pullover, 66 as Shirt |
| **Shirt** | 0.7431 | 0.7030 | **0.7225** | 1,000 | 703 correct; 141 as T-shirt, 59 Pullover, 56 Coat |

**Key Diagnostic Insights:**
* Distinct silhouettes (*Trouser*, *Sandal*, *Bag*, *Ankle boot*, *Sneaker*) achieve `>94%` F1.
* **Shirt** (`72.25%` F1) accounts for the largest share of errors, with nearly 30% misclassified as *T-shirt/top*, *Pullover*, or *Coat*.
* Even high-confidence errors (`99.9%–100.0%` softmax probability) occur on visually borderline garments because 1D flattened inputs lack 2D spatial filters to capture collar geometry, button plackets, and cuff height.

---

### 4.7 Task 7 — Retail Deployment & Risk Assessment
1. **Consequences of Misclassification:** Incorrect category tags degrade e-commerce search filters, distort product recommendations, and increase return rates.
2. **Dataset vs. Production Domain Shift:** Fashion-MNIST images are $28 \times 28$ centered grayscale cutouts on uniform backgrounds, whereas real retail photos are high-resolution RGB images with human models, studio/lifestyle backgrounds, varied lighting, and multiple garments per image.
3. **Monitoring & Drift Detection:** Monitor softmax confidence distributions over time (alerting when low-confidence predictions rise), track input pixel brightness/contrast drift, and account for seasonal catalog shifts (e.g., winter coats vs. summer tops).
4. **Human-in-the-Loop & Retraining:** Route uncertain predictions (`max(softmax) < 0.75`) or upper-body ambiguities to human catalog moderators, and schedule periodic retraining using verified moderator corrections.