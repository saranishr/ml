# Text Classification using Support Vector Machines (SVM) - Implementation Report

## 1. Data Pre-processing and Feature Extraction

### TF-IDF (Term Frequency-Inverse Document Frequency)
- **Purpose**: Converts text to numerical features by weighing terms based on frequency and rarity
- **Formula**: TF-IDF(t,d) = TF(t,d) × IDF(t)
- **Implementation**: Used scikit-learn's TfidfVectorizer with max_features=5000, stop_words removal, and bigrams

### Bag of Words (BoW)
- **Purpose**: Represents text as frequency count of words
- **Implementation**: Used CountVectorizer with same parameters as TF-IDF for fair comparison

### Pre-processing Steps:
1. Text normalization (lowercase conversion)
2. Stop words removal
3. N-gram extraction (unigrams and bigrams)
4. Feature limitation to top 5000 features

## 2. SVM Model Implementation

### Kernel Types Implemented:
1. **Linear Kernel**: For linearly separable data
2. **RBF (Radial Basis Function)**: For non-linear classification
3. **Polynomial Kernel**: For polynomial decision boundaries

### Hyperparameter Tuning:
- **Grid Search Parameters**:
  - C: [0.1, 1, 10] (regularization parameter)
  - Kernel: ['linear', 'rbf', 'poly']
  - Gamma: ['scale', 'auto'] (for RBF and polynomial kernels)
- **Cross-validation**: 5-fold CV for robust evaluation

## 3. Model Evaluation Metrics

### Primary Metrics:
- **Accuracy**: Overall correct predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall

### Cross-validation:
- 5-fold cross-validation for each model
- Reports mean and standard deviation of CV scores

## 4. Model Comparison

The implementation compares SVM variants with Random Forest:
- SVM Linear
- SVM RBF
- SVM Polynomial
- SVM Optimized (best hyperparameters)
- Random Forest (baseline comparison)

## 5. Expected Outcomes

### Performance Expectations:
- Linear SVM typically performs well on text data due to high dimensionality
- RBF kernel may capture non-linear patterns but risk overfitting
- Optimized SVM should show best performance after hyperparameter tuning

### Deliverables Generated:
1. Complete implementation code
2. Model performance comparison table
3. Visualization of results
4. Detailed classification report
5. Cross-validation results

## 6. Usage Instructions

1. Install dependencies: `pip install -r requirements.txt`
2. Run the main script: `python text_classification_svm.py`
3. Results will be saved as CSV and PNG files
4. Console output provides detailed performance metrics

## 7. Technical Implementation Details

### Dataset:
- 20 Newsgroups dataset (4 categories)
- Real-world text classification benchmark
- Balanced classes for fair evaluation

### Feature Engineering:
- TF-IDF vectorization with 5000 features
- Bigram inclusion for context capture
- Stop word removal for noise reduction

### Model Training:
- Separate training for each kernel type
- Grid search for optimal hyperparameters
- Cross-validation for robust evaluation

This implementation provides a complete text classification system using SVM with comprehensive evaluation and comparison capabilities.