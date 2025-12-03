import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_data():
    train_df = pd.read_csv('training.csv')
    test_df = pd.read_csv('testing.csv')
    
    X_train = train_df.drop('label', axis=1).values
    y_train_labels = train_df['label'].values
    X_test = test_df.drop('label', axis=1).values
    y_test_labels = test_df['label'].values
    
    # (0-255 -> 0-1) normalization of pixel values
    if X_train.max() > 1.5:
        X_train = X_train / 255.0
        X_test = X_test / 255.0
        
    return X_train, y_train_labels, X_test, y_test_labels

def one_hot(y, num_classes=10):
    return np.eye(num_classes)[y]


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.lr = learning_rate
        self.is_mlp = hidden_size > 0
        # later to switch with flag is_mlp
        
        np.random.seed(42)
        if self.is_mlp:
            # hidden layer weights and bias
            self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2/input_size)
            self.b1 = np.zeros((1, hidden_size))
            # output layer weights and bias
            self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2/hidden_size)
            self.b2 = np.zeros((1, output_size))
        else:
            # single layer weights and bias
            self.W = np.random.randn(input_size, output_size) * np.sqrt(2/input_size)
            self.b = np.zeros((1, output_size))
            
    def tanh(self, x):
        return np.tanh(x)
    
    def tanh_deriv(self, x):
        # d of tanh(x) is 1 - tanh(x)^2
        return 1 - np.tanh(x)**2
    
    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True)) 
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X):
        if self.is_mlp:
            # input -> hidden -> output
            self.z1 = np.dot(X, self.W1) + self.b1
            self.a1 = self.tanh(self.z1)
            self.z2 = np.dot(self.a1, self.W2) + self.b2
            self.a2 = self.softmax(self.z2)
            return self.a2
        else:
            # input -> output
            self.z = np.dot(X, self.W) + self.b
            self.a = self.softmax(self.z)
            return self.a
    
    def backward(self, X, y, output):
        m = X.shape[0]
        
        if self.is_mlp:
            # Output Layer Gradients
            delta2 = output - y #(for Cross Entropy + Softmax)
            
            dW2 = np.dot(self.a1.T, delta2) / m
            db2 = np.sum(delta2, axis=0, keepdims=True) / m
            
            # Hidden Layer Gradients
            # dL/dz1 = (dL/dz2 * W2.T) * tanh'(z1)
            delta1 = np.dot(delta2, self.W2.T) * self.tanh_deriv(self.z1) # propogation of error back through W2 and tanh derivative
            
            dW1 = np.dot(X.T, delta1) / m
            db1 = np.sum(delta1, axis=0, keepdims=True) / m
            
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
            
        else:
            # Single Layer Gradients
            delta = output - y
            dW = np.dot(X.T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            self.W -= self.lr * dW
            self.b -= self.lr * db
            
    def compute_loss(self, y_true_onehot, y_pred):
        m = y_true_onehot.shape[0]
        # Cross entropy loss: -sum(y_true * log(y_pred))
        log_likelihood = -np.log(y_pred[range(m), y_true_onehot.argmax(axis=1)] + 1e-9) # (1e-9 to avoid log(0))
        loss = np.sum(log_likelihood) / m
        return loss
    
    def train(self, X, y, epochs, batch_size=32):
        loss_history = []
        m = X.shape[0]
        
        for epoch in range(epochs):
            indices = np.arange(m)
            np.random.shuffle(indices)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            epoch_loss = 0
            # mini-batch training
            for i in range(0, m, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                
                output = self.forward(X_batch)
                self.backward(X_batch, y_batch, output)
                
                batch_loss = self.compute_loss(y_batch, output)
                epoch_loss += batch_loss * X_batch.shape[0]
                
            loss_history.append(epoch_loss / m)
            
        return loss_history
    
    def predict(self, X):
        output = self.forward(X)
        return np.argmax(output, axis=1)


if __name__ == "__main__":
    X_train, y_train_labels, X_test, y_test_labels = load_data()
    y_train = one_hot(y_train_labels)
    y_test = one_hot(y_test_labels)
    
    input_dim = 784
    output_dim = 10
    epochs = 1000
    learning_rate = 0.1
    
    models = {
        'SLP (0 hidden)': NeuralNetwork(input_dim, 0, output_dim, learning_rate),
        'MLP (5 hidden)': NeuralNetwork(input_dim, 5, output_dim, learning_rate),
        'MLP (10 hidden)': NeuralNetwork(input_dim, 10, output_dim, learning_rate),
        'MLP (20 hidden)': NeuralNetwork(input_dim, 20, output_dim, learning_rate)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        loss_hist = model.train(X_train, y_train, epochs)
        
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        train_acc = np.mean(train_pred == y_train_labels)
        test_acc = np.mean(test_pred == y_test_labels)
        train_misc = np.sum(train_pred != y_train_labels)
        test_misc = np.sum(test_pred != y_test_labels)
        
        cm_test = pd.crosstab(y_test_labels, test_pred, 
                              rownames=['Actual'], colnames=['Predicted'])
        
        results[name] = {
            'loss': loss_hist, 'train_acc': train_acc, 'test_acc': test_acc,
            'train_misc': train_misc, 'test_misc': test_misc, 'cm_test': cm_test
        }
        

    # Plotting
    
    # 1) Learning Epochs vs Loss
    plt.figure(figsize=(10, 6))
    for name, res in results.items():
        plt.plot(res['loss'], label=name)
    plt.title('Learning Epochs vs Cross-Entropy Error')
    plt.xlabel('Epochs')
    plt.ylabel('Cross-Entropy Error')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_curve.png')
    plt.show()
    
    # 2) Complexity vs Misclassifications
    hidden_units = [0, 5, 10, 20]
    train_misclass = [results['SLP (0 hidden)']['train_misc'],
                      results['MLP (5 hidden)']['train_misc'],
                      results['MLP (10 hidden)']['train_misc'],
                      results['MLP (20 hidden)']['train_misc']]
    test_misclass = [results['SLP (0 hidden)']['test_misc'],
                     results['MLP (5 hidden)']['test_misc'],
                     results['MLP (10 hidden)']['test_misc'],
                     results['MLP (20 hidden)']['test_misc']]
    
    plt.figure(figsize=(8, 5))
    plt.plot(hidden_units, train_misclass, marker='o', label='Train Misclassifications')
    plt.plot(hidden_units, test_misclass, marker='o', label='Test Misclassifications')
    plt.title('Network Complexity vs Number of Misclassifications')
    plt.xlabel('Number of Hidden Units')
    plt.ylabel('Number of Misclassifications')
    plt.xticks(hidden_units)
    plt.legend()
    plt.grid(True)
    plt.savefig('complexity_misclass.png')
    plt.show()
    
    for name, res in results.items():
        print(f"\n--- {name} ---")
        print(f"Final Train Acc: {res['train_acc']:.4f}")
        print(f"Final Test Acc: {res['test_acc']:.4f}")
        print("Confusion Matrix (Test):")
        print(res['cm_test'])