import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys, time


def load_data(filepath):
    try:
        data = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        sys.exit(1)
        
    labels = data['label'].values
    features = data.drop('label', axis=1).values
    
    return features, labels


def plot_image(image_vector, title=""):
    image = image_vector.reshape(28, 28)
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')


def calculate_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def calculate_confusion_matrix(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        cm[true_label, pred_label] += 1
    return cm


def print_matrix(cm, title="Confusion Matrix"):
    print(f"\n{title}:")
    print("      ", end="")
    for i in range(cm.shape[1]):
        print(f"{i:4d}", end="")
    print("\n    " + "-" * (cm.shape[1] * 4 + 4))
    
    for i, row in enumerate(cm):
        print(f" {i:2d} | ", end="")
        for val in row:
            print(f"{val:4d}", end="")
        print()
    print()


def k_means(X, k, max_iters=100, random_seed=42):
    rng = np.random.default_rng(random_seed)
    
    indices = rng.choice(X.shape[0], k, replace=False)
    centroids = X[indices]
    
    for _ in range(max_iters):
        # distance matrix (N, k)
        distances = np.zeros((X.shape[0], k))
        for i in range(k):
            # Euclidean d for each
            distances[:, i] = np.linalg.norm(X - centroids[i], axis=1)
        
        assignments = np.argmin(distances, axis=1)
        
        new_centroids = np.zeros((k, X.shape[1]))
        for i in range(k):
            cluster_points = X[assignments == i]
            
            # new_centroids[i] = np.mean(cluster_points, axis=0) if len(cluster_points) > 0 else 

            if len(cluster_points) > 0:
                new_centroids[i] = np.mean(cluster_points, axis=0)
            else:
                new_centroids[i] = X[rng.choice(X.shape[0])]
        
        if np.allclose(centroids, new_centroids):
            break
            
        centroids = new_centroids
        
    return centroids


def predict(X, prototypes, prototype_labels):
    num_samples = X.shape[0]
    num_prototypes = prototypes.shape[0]
    y_pred = np.zeros(num_samples, dtype=int)
    
    if num_prototypes < num_samples:
        distances = np.zeros((num_samples, num_prototypes))
        for i in range(num_prototypes):
            distances[:, i] = np.linalg.norm(X - prototypes[i], axis=1)
        
        # nearest prototype for each
        nearest_indices = np.argmin(distances, axis=1)
    else:
        for i, sample in enumerate(X):
            distances = np.linalg.norm(prototypes - sample, axis=1)
            nearest_indices = np.argmin(distances)
            y_pred[i] = prototype_labels[nearest_indices]
        return y_pred

    return prototype_labels[nearest_indices]






if __name__ == "__main__":
    
    X_train, y_train = load_data('task/training.csv')
    X_test, y_test = load_data('task/testing.csv')
    
    print("fiels loaded")

    # --- Part one ---

    print("\n" + "="*50)
    print("  Part I: Nearest Mean Classifier")
    print("="*50)

    num_classes = 10
    num_features = X_train.shape[1]
    
    # 1. calculating mean of each class
    class_means = np.zeros((num_classes, num_features))
    for i in range(num_classes):
        class_samples = X_train[y_train == i]
        class_means[i] = np.mean(class_samples, axis=0)

    # 2. display
    print("Displaying class means (close plot window to continue)...")
    time.sleep(2)
    plt.figure(figsize=(12, 5))
    plt.suptitle("Part I: Class Means", fontsize=16)
    for i in range(num_classes):
        plt.subplot(2, 5, i + 1)
        plot_image(class_means[i], title=f"Mean for Class {i}")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # 3. classification
    mean_labels = np.arange(num_classes)
    
    # on training set
    y_pred_train_mean = predict(X_train, class_means, mean_labels)
    train_acc_mean = calculate_accuracy(y_train, y_pred_train_mean)
    train_cm_mean = calculate_confusion_matrix(y_train, y_pred_train_mean)
    
    print(f"Training Set Accuracy: {train_acc_mean * 100:.2f}%")
    print_matrix(train_cm_mean, "Training Set Confusion Matrix")
    
    # On test set
    y_pred_test_mean = predict(X_test, class_means, mean_labels)
    test_acc_mean = calculate_accuracy(y_test, y_pred_test_mean)
    test_cm_mean = calculate_confusion_matrix(y_test, y_pred_test_mean)
    
    print(f"Test Set Accuracy: {test_acc_mean * 100:.2f}%")
    print_matrix(test_cm_mean, "Test Set Confusion Matrix")

    input("Press Enter to continue...")
    

    # --- Part two ---

    print("\n" + "="*50)
    print("  Part II: Nearest Centroid Classifier")
    print("="*50)
    
    k_values = [3, 5, 10]
    
    for k in k_values:
        print(f"\n--- Processing for k = {k} ---")
        
        all_centroids = []
        all_centroid_labels = []
        
        # 1. running k-means for each class
        for i in range(num_classes):
            class_samples = X_train[y_train == i]
            
            # k centroids for this class
            class_centroids = k_means(class_samples, k, random_seed=42)
            
            all_centroids.append(class_centroids)
            all_centroid_labels.append(np.full(k, i))

        prototypes_k = np.concatenate(all_centroids, axis=0)
        prototype_labels_k = np.concatenate(all_centroid_labels)

        # 2. display centroids
        print(f"Displaying {k*10} centroids for k={k} (close plot window to continue)...")
        time.sleep(2)
        fig, axes = plt.subplots(num_classes, k, figsize=(k * 1.5, num_classes * 1.5))
        plt.suptitle(f"Part II: Centroids for k = {k}", fontsize=16)
        for i in range(num_classes):
            for j in range(k):
                centroid_index = i * k + j
                image_vector = prototypes_k[centroid_index]
                axes[i, j].imshow(image_vector.reshape(28, 28), cmap='gray')
                axes[i, j].axis('off')
                if j == 0:
                    axes[i, j].set_title(f"Class {i}", fontsize=8, loc='left')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()

        # 3. Classification
        
        # on training set
        y_pred_train_k = predict(X_train, prototypes_k, prototype_labels_k)
        train_acc_k = calculate_accuracy(y_train, y_pred_train_k)
        train_cm_k = calculate_confusion_matrix(y_train, y_pred_train_k)
        
        print(f"k={k} | Training Set Accuracy: {train_acc_k * 100:.2f}%")
        print_matrix(train_cm_k, f"k={k} Training Set Confusion Matrix")
        
        # on test set
        y_pred_test_k = predict(X_test, prototypes_k, prototype_labels_k)
        test_acc_k = calculate_accuracy(y_test, y_pred_test_k)
        test_cm_k = calculate_confusion_matrix(y_test, y_pred_test_k)
        
        print(f"k={k} | Test Set Accuracy: {test_acc_k * 100:.2f}%")
        print_matrix(test_cm_k, f"k={k} Test Set Confusion Matrix")

        input("Press Enter to continue...")


    # --- Part three ---

    print("\n" + "="*50)
    print("  Part III: Nearest Neighbor (1-NN) Classifier")
    print("="*50)
    
    
    # X_train as the prototypes and y_train as their labels
    print("Running 1-NN classifier...")
    y_pred_test_nn = predict(X_test, X_train, y_train)
    print("1-NN classification complete.")

    test_acc_nn = calculate_accuracy(y_test, y_pred_test_nn)
    test_cm_nn = calculate_confusion_matrix(y_test, y_pred_test_nn)
    
    print(f"Test Set Accuracy: {test_acc_nn * 100:.2f}%")
    print_matrix(test_cm_nn, "Test Set Confusion Matrix")

