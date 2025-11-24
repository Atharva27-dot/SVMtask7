# SVM Task 7 – README

This repository contains the complete solution for **Task 7: Support Vector Machines (SVM)**, including:

---

## 📌 **What This Project Includes**

### ✔ 1. SVM with Linear Kernel  
- Trains an SVM using a **linear kernel**  
- Evaluates using **test accuracy**  
- Performs **5‑fold cross-validation**

### ✔ 2. SVM with RBF Kernel + Hyperparameter Tuning  
- Uses **GridSearchCV** to tune:
  - `C = [0.1, 1, 10, 100]`
  - `gamma = [0.01, 0.1, 1, 10]`
- Selects the **best model**

### ✔ 3. Visualization  
Decision boundaries for:
- Linear SVM  
- Best RBF SVM  

Both plots are generated using only **2 selected features**.

### ✔ 4. Saving Text Results  
The script automatically generates:
- Model accuracies  
- Best hyperparameters
- Classification report  
- Confusion matrix  
- CV scores  

And saves all results into:

```
svm_results.txt
```

---

## 📌 **How to Run**

```
python svm_task7.py
```

The following will be produced:
- Decision boundary plots  
- Console output  
- `svm_results.txt`

---

## 📁 Output Files
- `svm_task7.py` → main script  
- `svm_results.txt` → generated automatically  
- Visual decision boundary plots  
- This `README.md`  

---

## 📌 Author
Generated as part of **Task 7 SVM implementation**.

