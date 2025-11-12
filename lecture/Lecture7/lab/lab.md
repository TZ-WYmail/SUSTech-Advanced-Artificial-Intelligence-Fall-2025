### **硬核实战：从零开始，用5种算法“解剖”鸢尾花！**
---
### **准备工作：数据加载与分割**
这个部分对所有算法都是通用的。我们需要加载鸢尾花数据集，并将其划分为训练集和测试集。
```python
import numpy as np
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
# 加载数据
iris = load_iris()
X = iris.data
y = iris.target
# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
---
### **算法一：逻辑回归**
逻辑回归通过Sigmoid函数将线性组合的输入映射到(0, 1)的概率空间，是解决二分类问题的利器。这里我们按照PPT的设置，将其用于**区分山鸢尾和非山鸢尾**。
#### **从零实现**
```python
class LogisticRegressionScratch:
    def __init__(self, lr=0.01, num_iter=1000):
        self.lr = lr
        self.num_iter = num_iter
        self.weights = None
        self.bias = None
    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    def fit(self, X, y):
        n_samples, n_features = X.shape
        # 初始化参数
        self.weights = np.zeros(n_features)
        self.bias = 0
        # 梯度下降
        for _ in range(self.num_iter):
            # 线性组合 + Sigmoid
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)
            # 计算梯度
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            # 更新参数
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self._sigmoid(linear_model)
        y_predicted_cls = [1 if i > 0.5 else 0 for i in y_predicted]
        return np.array(y_predicted_cls)
```
#### **代码解释与实战**
1.  **`_sigmoid`**：Sigmoid函数，将任何实数压缩到(0,1)区间。
2.  **`fit`**：核心是梯度下降循环。
    *   计算当前参数下的预测值`y_predicted`。
    *   计算损失函数对权重`dw`和偏置`db`的梯度。
    *   沿着梯度的反方向，用学习率`lr`更新参数。
3.  **`predict`**：用训练好的模型进行预测，并将概率值大于0.5的判为类别1，否则为类别0。
```python
# --- 逻辑回归实战 ---
# 转换为二分类问题：0类保持为0，1和2类合并为1
y_train_bin = (y_train != 0) * 1
y_test_bin = (y_test != 0) * 1
# 训练与评估
log_reg_model = LogisticRegressionScratch(lr=0.1, num_iter=1000)
log_reg_model.fit(X_train, y_train_bin)
predictions = log_reg_model.predict(X_test)
print(f"逻辑回归准确率: {accuracy_score(y_test_bin, predictions):.4f}")
```
---
### **算法二：决策树**
决策树通过一系列“是/否”问题来划分数据，最终达到分类目的。其核心在于如何选择最优的划分特征，我们使用**信息增益**作为准则。
#### **从零实现**
```python
class Node:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index  # 用于划分的特征索引
        self.threshold = threshold          # 划分的阈值
        self.left = left                    # 左子树
        self.right = right                  # 右子树
        self.value = value                  # 叶节点的类别值
class DecisionTreeScratch:
    def __init__(self, min_samples_split=2, max_depth=2):
        self.root = None
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
    def _entropy(self, y):
        class_labels = np.unique(y)
        entropy = 0
        for cls in class_labels:
            p_cls = len(y[y == cls]) / len(y)
            entropy += -p_cls * np.log2(p_cls)
        return entropy
    def _information_gain(self, parent, l_child, r_child):
        weight_l = len(l_child) / len(parent)
        weight_r = len(r_child) / len(parent)
        gain = self._entropy(parent) - (weight_l * self._entropy(l_child) + weight_r * self._entropy(r_child))
        return gain
    def _best_split(self, X, y):
        best_gain = -1
        best_feature, best_threshold = None, None
        n_samples, n_features = X.shape
        
        for feature_index in range(n_features):
            X_column = X[:, feature_index]
            thresholds = np.unique(X_column)
            
            for threshold in thresholds:
                # 划分数据集
                left_idxs, right_idxs = np.where(X_column <= threshold)[0], np.where(X_column > threshold)[0]
                if len(left_idxs) == 0 or len(right_idxs) == 0:
                    continue
                
                gain = self._information_gain(y, y[left_idxs], y[right_idxs])
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_index
                    best_threshold = threshold
                    
        return best_feature, best_threshold
    def _build_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))
        # 停止条件
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = Counter(y).most_common(1)[0][0]
            return Node(value=leaf_value)
        best_feat, best_thresh = self._best_split(X, y)
        left_idxs, right_idxs = np.where(X[:, best_feat] <= best_thresh)[0], np.where(X[:, best_feat] > best_thresh)[0]
        left = self._build_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._build_tree(X[right_idxs, :], y[right_idxs], depth + 1)
        return Node(best_feat, best_thresh, left, right)
    def fit(self, X, y):
        self.root = self._build_tree(X, y)
    def _traverse_tree(self, x, node):
        if node.value is not None:
            return node.value
        
        if x[node.feature_index] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)
    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])
```
#### **代码解释与实战**
1.  **`Node`类**：用于构建树结构，存储节点信息。
2.  **`_entropy`**：计算给定标签集合的熵。
3.  **`_information_gain`**：计算父节点熵与子节点加权熵之差。
4.  **`_best_split`**：遍历所有特征和所有可能的切分点，找到信息增益最大的那个。
5.  **`_build_tree`**：递归函数，根据最佳分割点创建节点，并构建左右子树。
6.  **`fit`**：启动树的构建过程。
7.  **`predict`**：对每个样本，从根节点开始递归地进行判断，直到到达叶节点。
```python
# --- 决策树实战 ---
tree_model = DecisionTreeScratch(max_depth=3)
tree_model.fit(X_train, y_train)
predictions = tree_model.predict(X_test)
print(f"决策树准确率: {accuracy_score(y_test, predictions):.4f}")
```
---
### **算法三：神经网络**
神经网络通过多层神经元的连接和非线性激活函数，可以学习非常复杂的模式。这里我们实现一个简单的多层感知机（MLP）。
#### **从零实现**
```python
class NeuralNetworkScratch:
    def __init__(self, input_size, hidden_size, output_size):
        # 初始化权重和偏置
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))
    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def _sigmoid_derivative(self, z):
        return self._sigmoid(z) * (1 - self._sigmoid(z))
    def _forward(self, X):
        # 前向传播
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self._sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self._sigmoid(self.z2)
        return self.a2
    def _backward(self, X, y, output):
        # 反向传播
        m = X.shape[0]
        d_loss_output = (output - y) / m
        d_W2 = np.dot(self.a1.T, d_loss_output)
        d_b2 = np.sum(d_loss_output, axis=0, keepdims=True)
        d_loss_hidden = np.dot(d_loss_output, self.W2.T) * self._sigmoid_derivative(self.z1)
        d_W1 = np.dot(X.T, d_loss_hidden)
        d_b1 = np.sum(d_loss_hidden, axis=0, keepdims=True)
        return d_W1, d_b1, d_W2, d_b2
    def fit(self, X, y, epochs=1000, lr=0.01):
        # 将标签转换为one-hot编码
        y_onehot = np.zeros((y.size, y.max() + 1))
        y_onehot[np.arange(y.size), y] = 1
        
        for epoch in range(epochs):
            output = self._forward(X)
            d_W1, d_b1, d_W2, d_b2 = self._backward(X, y_onehot, output)
            
            # 更新参数
            self.W1 -= lr * d_W1
            self.b1 -= lr * d_b1
            self.W2 -= lr * d_W2
            self.b2 -= lr * d_b2
    def predict(self, X):
        output = self._forward(X)
        return np.argmax(output, axis=1)
```
#### **代码解释与实战**
1.  **`__init__`**：初始化两层网络的权重（`W1`, `W2`）和偏置（`b1`, `b2`）。
2.  **`_forward`**：数据从输入层流向隐藏层再到输出层，每层都经过线性变换和Sigmoid激活。
3.  **`_backward`**：核心是链式法则。从输出层的误差开始，逐层向后计算梯度。
4.  **`fit`**：循环指定轮次，在每轮中执行前向传播、反向传播和参数更新。
5.  **`predict`**：前向传播后，取输出层概率最大的那个类别作为预测结果。
```python
# --- 神经网络实战 ---
nn_model = NeuralNetworkScratch(input_size=4, hidden_size=10, output_size=3)
nn_model.fit(X_train, y_train, epochs=2000, lr=0.1)
predictions = nn_model.predict(X_test)
print(f"神经网络准确率: {accuracy_score(y_test, predictions):.4f}")
```
---
### **算法四：k-近邻**
k-NN是一种“懒惰学习”算法，它没有显式的训练过程。预测时，一个新样本的类别由它最近的k个邻居的“投票”决定。
#### **从零实现**
```python
class KNNScratch:
    def __init__(self, k=3):
        self.k = k
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
    def predict(self, X):
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)
    def _predict(self, x):
        # 计算欧式距离
        distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        
        # 获取最近的k个邻居的索引
        k_indices = np.argsort(distances)[:self.k]
        
        # 获取这k个邻居的标签
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        
        # 投票决定类别
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]
```
#### **代码解释与实战**
1.  **`fit`**：非常简单，只是将训练数据存储起来。
2.  **`_predict`**：对单个样本进行预测。
    *   计算该样本与所有训练样本的欧式距离。
    *   使用`np.argsort`对距离排序，并取前`k`个最小距离的索引。
    *   使用`collections.Counter`统计这`k`个索引对应的标签出现的次数。
    *   用`most_common(1)`找到出现次数最多的标签。
```python
# --- k-NN实战 ---
knn_model = KNNScratch(k=3)
knn_model.fit(X_train, y_train)
predictions = knn_model.predict(X_test)
print(f"k-NN准确率: {accuracy_score(y_test, predictions):.4f}")
```
---
### **算法五：支持向量机**
SVM的目标是找到一个决策边界，使得不同类别的样本中，离边界最近的那些点（支持向量）到边界的距离（间隔）最大化。
#### **从零实现**
```python
class SVMScratch:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0
        # 梯度下降
        for _ in range(self.n_iters):
            for i in range(n_samples):
                condition = y[i] * (np.dot(X[i], self.w) - self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.lr * (2 * self.lambda_param * self.w - np.dot(X[i], y[i]))
                    self.b -= self.lr * y[i]
    def predict(self, X):
        approx = np.dot(X, self.w) - self.b
        return np.sign(approx)
```
#### **代码解释与实战**
1.  **`fit`**：使用梯度下降来优化权重`w`和偏置`b`。
    *   **核心逻辑**：遍历每个样本，检查它是否被正确分类且在边界之外。
    *   **如果满足条件** (`y_i * (w·x_i - b) >= 1`)：样本分类正确，我们只对权重进行正则化，使其趋向于更小。
    *   **如果不满足条件**：样本分类错误或在边界内，我们需要更新权重和偏置，让决策边界向正确分类该样本的方向移动。
2.  **`predict`**：计算`w·x - b`的值，通过`np.sign`函数，大于0的为1，小于0的为-1。
```python
# --- SVM实战 ---
# 转换为SVM常用的 {1, -1} 标签
y_train_svm = np.where(y_train == 0, 1, -1)
y_test_svm = np.where(y_test == 0, 1, -1)
svm_model = SVMScratch(learning_rate=0.001, lambda_param=0.01, n_iters=1000)
svm_model.fit(X_train, y_train_svm)
predictions = svm_model.predict(X_test)
print(f"SVM准确率: {accuracy_score(y_test_svm, predictions):.4f}")
```
---
