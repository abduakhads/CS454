'''
I assumed that by "not allowed to use any external libraries" it was meant
not to use <scikit-learn> or similar ML libraries that provide
ready GaussianNB implementations or libraries like <numpy> for numerical computations.

However, I used <matplotlib> for plotting and internal libraries like <csv> for reading CSV files and <math> for basic mathematical functions as I wouldn't be able to finish the task within a week, I hope you understand, thank you.
'''

import csv
from math import sqrt, pi, exp
import matplotlib.pyplot as plt


def read_csv(filename):
    X = []
    y = []
    with open(filename, newline='') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if len(row) != 2:
                continue
            value, label = row
            X.append(float(value))
            y.append(int(label))
    return X, y

X_train, y_train = read_csv("task/training.csv")
X_test, y_test = read_csv("task/testing.csv")


class GaussianNaiveBayes:
    def __init__(self):
        self.classes = []
        self.class_data = {}
        self.stats = {}

    def fit(self, X, y):
        self.classes = sorted(list(set(y)))
        
        #sorting
        for cls in self.classes:
            self.class_data[cls] = [x for x, label in zip(X, y) if label == cls]

        #caclulating mean, var and prior
        total_samples = len(X)
        for cls in self.classes:
            values = self.class_data[cls]
            mean = sum(values) / len(values)
            var = sum((x - mean) ** 2 for x in values) / len(values)
            prior = len(values) / total_samples
            self.stats[cls] = {"mean": mean, "var": var, "prior": prior}

    def gaussian(self, x, mean, var):
        return (1 / sqrt(2 * pi * var)) * exp(-((x - mean) ** 2) / (2 * var))

    def predict(self, x_test):
        posteriors = {}
        for cls in self.classes:
            mean = self.stats[cls]["mean"]
            var = self.stats[cls]["var"]
            prior = self.stats[cls]["prior"]
            likelihood = self.gaussian(x_test, mean, var)
            posteriors[cls] = likelihood * prior
        
        # Normalize posteriors so they sum to 1
        total = sum(posteriors.values())
        if total > 0:
            for cls in self.classes:
                posteriors[cls] /= total
        
        predicted_class = max(posteriors, key=posteriors.get)
        return predicted_class, posteriors


def confusion_matrix(y_true, y_pred, classes):
    matrix = [[0]*len(classes) for _ in classes]
    for true, pred in zip(y_true, y_pred):
        matrix[classes.index(true)][classes.index(pred)] += 1
    return matrix


model = GaussianNaiveBayes()
model.fit(X_train, y_train)


print("ESTIMATED PARAMETERS:")
print("\nClass\tCar Type\tMean (μ)\tVariance (σ²)\tStd Dev (σ)\tPrior P(C)")
print("-" * 80)
car_types = {1: "Polo", 2: "Golf", 3: "Passat"}
for cls in model.classes:
    mean = model.stats[cls]["mean"]
    var = model.stats[cls]["var"]
    std = sqrt(var)
    prior = model.stats[cls]["prior"]
    print(f"{cls}\t{car_types[cls]}\t\t{mean:.4f}\t\t{var:.4f}\t\t{std:.4f}\t\t{prior:.4f}")

print("\n" + "="*80 + "\n")

# predictions
y_train_pred = [model.predict(x)[0] for x in X_train]
y_test_pred = [model.predict(x)[0] for x in X_test]

cm_train = confusion_matrix(y_train, y_train_pred, model.classes)
cm_test = confusion_matrix(y_test, y_test_pred, model.classes)


print("CONFUSION MATRIXS:")

print("\nTraining:")
for row in cm_train:
    print(row)

print("\nTesting:")
for row in cm_test:
    print(row)



#PLOTTING
x_min = min(X_train + X_test)
x_max = max(X_train + X_test)
x_values = [x_min + i * (x_max - x_min) / 500 for i in range(501)]  #for curve

likelihoods = {cls: [model.gaussian(x, model.stats[cls]["mean"], model.stats[cls]["var"])
                     for x in x_values] for cls in model.classes}

posteriors = {cls: [] for cls in model.classes}
for x in x_values:
    _, p = model.predict(x)
    for cls in model.classes:
        posteriors[cls].append(p[cls])


plt.figure(figsize=(12,6))

# likelihoods
for cls in model.classes:
    plt.plot(x_values, likelihoods[cls], label=f"Likelihood Class {cls}")

# posteriors
for cls in model.classes:
    plt.plot(x_values, posteriors[cls], "--", label=f"Posterior Class {cls}")

# training points
for cls in model.classes:
    xs = [x for x, y in zip(X_train, y_train) if y == cls]
    plt.scatter(xs, [0.01]*len(xs), marker="x", label=f"Train Class {cls}")

# test points
for cls in model.classes:
    xs = [x for x, y in zip(X_test, y_test) if y == cls]
    plt.scatter(xs, [0.0]*len(xs), marker='o', label=f"Test Class {cls}")

plt.xlabel("x (Car age)")
plt.ylabel("Probability")
plt.title("Likelihoods and Posteriors with Data Points")
plt.legend()
plt.savefig("plot.png", dpi=300, bbox_inches='tight')

# plt.show()

# Verify that posteriors sum to 1 for sample x values
print("\n" + "="*80)
print("POSTERIOR NORMALIZATION VERIFICATION:")
print("(Checking that posteriors sum to 1.0 for sample x values)")
print("-" * 80)
sample_x_values = [0, 5, 10, 15, 20, 25, 30, 35, 40]
for x in sample_x_values:
    _, p = model.predict(x)
    total = sum(p.values())
    print(f"x={x:5.1f}  |  P(C1|x)={p[1]:.4f}  P(C2|x)={p[2]:.4f}  P(C3|x)={p[3]:.4f}  |  Sum={total:.6f}")
print("="*80)
