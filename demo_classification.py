from text_classification_svm import TextClassificationSVM
import numpy as np

def demo_classification():
    """Demo script to test the trained SVM model with custom text"""
    
    # Initialize and train the classifier
    classifier = TextClassificationSVM()
    
    # Load and preprocess data
    X_train, X_test, y_train, y_test, target_names = classifier.load_data()
    X_train_tfidf, X_test_tfidf, _, _ = classifier.preprocess_text(X_train, X_test)
    
    # Train the best model
    best_params, _ = classifier.hyperparameter_tuning(X_train_tfidf, y_train)
    
    # Test with custom text samples
    test_texts = [
        "I believe in God and follow Christian teachings",
        "The graphics card performance is excellent for gaming",
        "The patient showed symptoms of fever and headache",
        "Religion is just a myth created by humans"
    ]
    
    # Transform test texts
    test_tfidf = classifier.tfidf_vectorizer.transform(test_texts)
    
    # Make predictions
    predictions = classifier.best_svm.predict(test_tfidf)
    probabilities = classifier.best_svm.decision_function(test_tfidf)
    
    print("Custom Text Classification Results:")
    print("=" * 50)
    
    for i, text in enumerate(test_texts):
        predicted_category = target_names[predictions[i]]
        confidence = np.max(probabilities[i])
        
        print(f"\nText: {text[:50]}...")
        print(f"Predicted Category: {predicted_category}")
        print(f"Confidence Score: {confidence:.3f}")

if __name__ == "__main__":
    demo_classification()