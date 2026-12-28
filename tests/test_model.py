from sklearn.metrics import accuracy_score
from train import load_data, train_model
 
 
def test_data_shape():
    X_train, X_test, y_train, y_test = load_data()
    assert X_train.shape[1] == 30            # 30 features expected
    assert len(X_train) == len(y_train)      # features and labels match
    assert len(X_test) > 0
 
 
def test_labels_are_binary():
    _, _, y_train, _ = load_data()
    assert set(y_train) == {0, 1}
 
 
def test_model_accuracy_threshold():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    assert acc >= 0.99, f"Accuracy {acc:.3f} is below the 0.90 threshold"
