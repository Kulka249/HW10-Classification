import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# Import scikit-learn metrics module for accuracy and AUROC calculation
from sklearn import metrics

from utils import load_Dataset

def conf_matrix(y_pred, y_true, num_class):
    M = np.zeros((num_class, num_class))
    for i in range(len(y_true)):
        M[int(y_true[i]), int(y_pred[i])] += 1
    return M

def get_model(name, params):
    model = None

    if name == "KNN":
        k = params
        model = KNeighborsClassifier(n_neighbors=k)

    elif name == "SVM":
        rand_state, prob = params
        model = SVC(random_state=rand_state, probability=prob)

    elif name == "MLP":
        hl_sizes, rand_state, act_func = params
        model = MLPClassifier(hidden_layer_sizes=hl_sizes, random_state=rand_state, activation=act_func)
    
    else:
        print("ERROR: Model name not recognized/supported. Returned None")

    return model

def get_model_results(model_name, params, train_data, train_labels, test_data, test_labels, num_class):
    model = get_model(model_name, params)
    model.fit(train_data, train_labels)

    return metrics.accuracy_score(test_labels, model.predict(test_data)), conf_matrix(model.predict(test_data), test_labels, num_class), metrics.roc_auc_score(test_labels, model.predict_proba(test_data), multi_class='ovr')


if __name__ == "__main__":
    train_data, train_labels, test_data, test_labels = load_Dataset()
    num_class = 10
    
    model_name = "KNN"
    for k in range(1,6):
        print(str(k)+"-neighbors result:")
        params = k
        accuracy, confusion_matrix, auc_score = get_model_results(model_name, params, train_data, train_labels, test_data, test_labels, num_class)
        print("Accuracy:", accuracy)
        print("AUROC Score:", auc_score)
        print(confusion_matrix)
        print()
        
    model_name = "SVM"
    params = [1, True]
    accuracy, confusion_matrix, auc_score = get_model_results(model_name, params, train_data, train_labels, test_data, test_labels, num_class)
    print("SVM Result")
    print("Accuracy:", accuracy)
    print("AUROC Score:", auc_score)
    print(confusion_matrix)
    print()
    
    model_name = "MLP"
    params = [(15,10), 1, "relu"]
    accuracy, confusion_matrix, auc_score = get_model_results(model_name, params, train_data, train_labels, test_data, test_labels, num_class)
    print("MLP Result")
    print("Accuracy:", accuracy)
    print("AUROC Score:", auc_score)
    print(confusion_matrix)