import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

class TextClassificationSVM:
    def __init__(self):
        self.tfidf_vectorizer = None
        self.svm_linear = None
        self.svm_rbf = None
        self.best_svm = None
        self.rf_model = None
        
    def create_sample_data(self):
        """Create sample text data for classification"""
        # Sample texts for 4 categories
        texts = [
            # Technology
            "The new graphics card delivers excellent performance for gaming and machine learning applications",
            "Software development requires understanding of algorithms and data structures",
            "Cloud computing has revolutionized how we deploy and scale applications",
            "Artificial intelligence and machine learning are transforming industries",
            "The latest smartphone features advanced camera technology and processors",
            
            # Sports
            "The football team scored three goals in the final match of the season",
            "Basketball players need excellent coordination and athletic skills",
            "The tennis tournament featured some of the world's best players",
            "Olympic athletes train for years to compete at the highest level",
            "Soccer is the most popular sport worldwide with billions of fans",
            
            # Health
            "Regular exercise and balanced diet are essential for good health",
            "Medical research has led to breakthrough treatments for various diseases",
            "Doctors recommend annual checkups to prevent serious health issues",
            "Mental health awareness has increased significantly in recent years",
            "Vaccination programs have successfully eliminated many infectious diseases",
            
            # Business
            "The stock market showed significant growth in the technology sector",
            "Small businesses need effective marketing strategies to compete",
            "Economic indicators suggest a positive outlook for the next quarter",
            "Investment in renewable energy companies has increased substantially",
            "Corporate social responsibility is becoming increasingly important"
        ]
        
        labels = [0]*5 + [1]*5 + [2]*5 + [3]*5  # 0=Tech, 1=Sports, 2=Health, 3=Business
        categories = ['Technology', 'Sports', 'Health', 'Business']
        
        return texts, labels, categories
    
    def preprocess_text(self, texts):
        """Extract features using TF-IDF and Bag of Words"""
        # TF-IDF Vectorization
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english', 
                                              lowercase=True, ngram_range=(1, 2))
        X_tfidf = self.tfidf_vectorizer.fit_transform(texts)
        
        return X_tfidf
    
    def train_and_evaluate(self):
        """Complete training and evaluation pipeline"""
        print("1. Creating Sample Data...")
        texts, labels, categories = self.create_sample_data()
        print(f"Total samples: {len(texts)}")
        print(f"Categories: {categories}")
        
        print("\n2. Preprocessing Text Data...")
        X = self.preprocess_text(texts)
        print(f"Feature dimensions: {X.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.3, random_state=42, stratify=labels
        )
        
        print("\n3. Training SVM Models...")
        # Linear SVM
        self.svm_linear = SVC(kernel='linear', random_state=42)
        self.svm_linear.fit(X_train, y_train)
        
        # RBF SVM
        self.svm_rbf = SVC(kernel='rbf', random_state=42)
        self.svm_rbf.fit(X_train, y_train)
        
        print("\n4. Hyperparameter Tuning...")
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }
        
        grid_search = GridSearchCV(SVC(random_state=42), param_grid, 
                                 cv=3, scoring='accuracy')
        grid_search.fit(X_train, y_train)
        self.best_svm = grid_search.best_estimator_
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        print("\n5. Training Random Forest for Comparison...")
        self.rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
        self.rf_model.fit(X_train, y_train)
        
        print("\n6. Model Evaluation...")
        models = [
            (self.svm_linear, 'SVM Linear'),
            (self.svm_rbf, 'SVM RBF'),
            (self.best_svm, 'SVM Optimized'),
            (self.rf_model, 'Random Forest')
        ]
        
        results = []
        for model, name in models:
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy')
            
            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'CV_Mean': cv_scores.mean(),
                'CV_Std': cv_scores.std()
            })
        
        results_df = pd.DataFrame(results)
        print("\nModel Performance Comparison:")
        print(results_df.round(4))
        
        print("\n7. Detailed Classification Report (Best SVM):")
        y_pred_best = self.best_svm.predict(X_test)
        print(classification_report(y_test, y_pred_best, target_names=categories))
        
        # Save results
        results_df.to_csv('d:/srk/model_results.csv', index=False)
        
        # Create visualization
        self.plot_results(results_df)
        
        return results_df
    
    def plot_results(self, results_df):
        """Plot comparison results"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        for i, metric in enumerate(metrics):
            ax = axes[i//2, i%2]
            bars = ax.bar(results_df['Model'], results_df[metric])
            ax.set_title(f'{metric} Comparison')
            ax.set_ylim(0, 1)
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('d:/srk/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("\nVisualization saved as model_comparison.png")

def main():
    classifier = TextClassificationSVM()
    results = classifier.train_and_evaluate()
    print(f"\nProject completed successfully!")
    print(f"Results saved to: d:/srk/model_results.csv")

if __name__ == "__main__":
    main()