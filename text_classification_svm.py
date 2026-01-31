import pandas as pd
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class TextClassificationSVM:
    def __init__(self):
        self.tfidf_vectorizer = None
        self.bow_vectorizer = None
        self.svm_linear = None
        self.svm_rbf = None
        self.svm_poly = None
        self.rf_model = None
        self.best_svm = None
        
    def load_data(self):
        """Load 20 newsgroups dataset for text classification"""
        categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
        newsgroups_train = fetch_20newsgroups(subset='train', categories=categories, 
                                            shuffle=True, random_state=42)
        newsgroups_test = fetch_20newsgroups(subset='test', categories=categories, 
                                           shuffle=True, random_state=42)
        
        X_train = newsgroups_train.data
        y_train = newsgroups_train.target
        X_test = newsgroups_test.data
        y_test = newsgroups_test.target
        
        return X_train, X_test, y_train, y_test, newsgroups_train.target_names
    
    def preprocess_text(self, X_train, X_test):
        """Extract features using TF-IDF and Bag of Words"""
        # TF-IDF Vectorization
        self.tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', 
                                              lowercase=True, ngram_range=(1, 2))
        X_train_tfidf = self.tfidf_vectorizer.fit_transform(X_train)
        X_test_tfidf = self.tfidf_vectorizer.transform(X_test)
        
        # Bag of Words Vectorization
        self.bow_vectorizer = CountVectorizer(max_features=5000, stop_words='english', 
                                            lowercase=True, ngram_range=(1, 2))
        X_train_bow = self.bow_vectorizer.fit_transform(X_train)
        X_test_bow = self.bow_vectorizer.transform(X_test)
        
        return X_train_tfidf, X_test_tfidf, X_train_bow, X_test_bow
    
    def train_svm_models(self, X_train, y_train):
        """Train SVM models with different kernels"""
        # Linear SVM
        self.svm_linear = SVC(kernel='linear', random_state=42)
        self.svm_linear.fit(X_train, y_train)
        
        # RBF SVM
        self.svm_rbf = SVC(kernel='rbf', random_state=42)
        self.svm_rbf.fit(X_train, y_train)
        
        # Polynomial SVM
        self.svm_poly = SVC(kernel='poly', degree=3, random_state=42)
        self.svm_poly.fit(X_train, y_train)
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Perform Grid Search for hyperparameter tuning"""
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf', 'poly'],
            'gamma': ['scale', 'auto']
        }
        
        grid_search = GridSearchCV(SVC(random_state=42), param_grid, 
                                 cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        self.best_svm = grid_search.best_estimator_
        return grid_search.best_params_, grid_search.best_score_
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        return {
            'Model': model_name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        }
    
    def cross_validation(self, model, X_train, y_train):
        """Perform cross-validation"""
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        return cv_scores.mean(), cv_scores.std()
    
    def compare_models(self, X_train, X_test, y_train, y_test):
        """Compare SVM with Random Forest"""
        self.rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.rf_model.fit(X_train, y_train)
        
        results = []
        
        # Evaluate all models
        models = [
            (self.svm_linear, 'SVM Linear'),
            (self.svm_rbf, 'SVM RBF'),
            (self.svm_poly, 'SVM Polynomial'),
            (self.best_svm, 'SVM Optimized'),
            (self.rf_model, 'Random Forest')
        ]
        
        for model, name in models:
            result = self.evaluate_model(model, X_test, y_test, name)
            cv_mean, cv_std = self.cross_validation(model, X_train, y_train)
            result['CV_Mean'] = cv_mean
            result['CV_Std'] = cv_std
            results.append(result)
        
        return pd.DataFrame(results)
    
    def plot_results(self, results_df):
        """Plot comparison results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for i, metric in enumerate(metrics):
            ax = axes[i//2, i%2]
            sns.barplot(data=results_df, x='Model', y=metric, ax=ax)
            ax.set_title(f'{metric} Comparison')
            ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('d:/srk/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    # Initialize classifier
    classifier = TextClassificationSVM()
    
    print("1. Loading Data...")
    X_train, X_test, y_train, y_test, target_names = classifier.load_data()
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Categories: {target_names}")
    
    print("\n2. Preprocessing Text Data...")
    X_train_tfidf, X_test_tfidf, X_train_bow, X_test_bow = classifier.preprocess_text(X_train, X_test)
    print(f"TF-IDF features: {X_train_tfidf.shape[1]}")
    print(f"BoW features: {X_train_bow.shape[1]}")
    
    print("\n3. Training SVM Models...")
    classifier.train_svm_models(X_train_tfidf, y_train)
    
    print("\n4. Hyperparameter Tuning...")
    best_params, best_score = classifier.hyperparameter_tuning(X_train_tfidf, y_train)
    print(f"Best parameters: {best_params}")
    print(f"Best cross-validation score: {best_score:.4f}")
    
    print("\n5. Model Evaluation and Comparison...")
    results_df = classifier.compare_models(X_train_tfidf, X_test_tfidf, y_train, y_test)
    print("\nModel Performance Comparison:")
    print(results_df.round(4))
    
    print("\n6. Generating Visualization...")
    classifier.plot_results(results_df)
    
    print("\n7. Detailed Classification Report (Best SVM):")
    y_pred_best = classifier.best_svm.predict(X_test_tfidf)
    print(classification_report(y_test, y_pred_best, target_names=target_names))
    
    # Save results
    results_df.to_csv('d:/srk/model_results.csv', index=False)
    print("\nResults saved to model_results.csv")

if __name__ == "__main__":
    main()