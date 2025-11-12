好的，没问题！这份实验课的PPT非常适合整理成一篇面向期末考试的复习博客。我会把重点放在**提炼考点**和**提供可操作的练习**上，并用最通俗易懂的语言帮你把知识点吃透。
---
### **AI期末复习：监督学习实验课核心考点与代码实战**
> 哈喽，各位正在备战AI期末考试的同学们！
>
> 实验课的内容往往是期末大题的出处，也是理解理论知识的最佳途径。今天，我们就来彻底搞懂Lab 06的核心内容，把分数稳稳拿到手！本文将围绕三大核心考点展开：**线性回归实战**、**交叉验证**和**梯度下降**。
---
### **考点一：线性回归实战**
这是监督学习中最基础的回归模型，期末考试很可能让你手写代码或解释流程。
#### **【核心概念】**
*   **目标**：预测一个连续的值，比如房价、气温、血糖水平。
*   **思想**：找到一条直线，让它尽可能地“拟合”所有的数据点。
#### **【考点提炼】**
1.  **`sklearn`库的使用**：必须熟悉`scikit-learn`这个机器学习“神器”。
2.  **标准流程**：这是送分题，必须背下来！
    *   **加载数据集**：`sklearn.datasets`里有大量经典数据集，比如`load_diabetes()`。
    *   **数据分割**：使用`train_test_split`将数据分为训练集和测试集。这是评估模型泛化能力的关键一步！
    *   **模型训练**：创建模型实例（`LinearRegression()`），然后用`.fit(X_train, y_train)`进行训练。
    *   **模型预测**：用训练好的模型`.predict(X_test)`来预测新数据。
    *   **结果可视化**：对于一维特征，用`matplotlib`把数据点和拟合的直线画出来，一目了然。
#### **【代码实战】**
下面是PPT中的核心代码，我加了详细的注释，期末考到直接默写！
```python
# 1. 导入必要的库
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
# 2. 加载糖尿病数据集
# X是特征，y是目标值（一年后的疾病进展指标）
X, y = datasets.load_diabetes(return_X_y=True)
# 只使用第3个特征（索引为2），方便进行2D可视化
X = X[:, np.newaxis, 2] 
# 3. 分割数据集 (80%训练, 20%测试)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 4. 创建并训练模型
model = LinearRegression()
model.fit(X_train, y_train) # 在训练集上学习规律
# 5. 在测试集上进行预测
y_pred = model.predict(X_test)
# 6. 可视化结果（加分项！）
plt.scatter(X_test, y_test, color='black', label='真实数据')
plt.plot(X_test, y_pred, color='blue', linewidth=3, label='预测直线')
plt.xlabel('Age')
plt.ylabel('Disease Progression')
plt.title('Linear Regression on Diabetes Dataset')
plt.legend()
plt.show()
```
---
### **考点二：交叉验证**
模型训练好了，怎么知道它到底好不好？万一这次测试集分得“太好”或“太差”怎么办？交叉验证就是解决这个问题的“标准答案”。
#### **【核心概念】**
*   **目标**：更稳定、更可靠地评估模型的性能，并用于选择最佳的超参数。
*   **思想**：不要只分一次训练集和测试集，而是进行多次“分组-训练-验证”的过程，最后取平均成绩。
#### **【考点提炼】**
1.  **为什么需要交叉验证？**
    *   单次的`train_test_split`具有偶然性，结果可能不稳定。
    *   当数据量不大时，单独分出一个验证集会大大减少训练数据量。
2.  **K折交叉验证**：
    *   **流程**：把数据分成K份（比如K=5）。轮流用其中4份做训练，剩下的1份做验证，重复K次。最后得到K个分数，取平均值作为最终性能。
    *   **优点**：每个数据都参与了验证，结果更稳健。
3.  **留一法**：
    *   **流程**：是K折交叉验证的极端情况，此时K等于数据样本总数N。每次只留一个样本做验证。
    *   **优缺点**：计算量巨大，但评估结果非常准确（几乎无偏）。适合小数据集。
#### **【代码实战】**
```python
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
from sklearn.datasets import load_iris
# 1. 加载鸢尾花数据集
iris = load_iris()
X, y = iris.data, iris.target
# 2. 创建模型
svm_model = SVC(gamma='auto')
# 3. 执行5折交叉验证
# cv=5 表示分成5份
# scoring='accuracy' 表示评估指标是准确率
scores = cross_val_score(svm_model, X, y, cv=5, scoring='accuracy')
# 4. 查看结果
print(f"每次验证的准确率: {scores}")
print(f"平均准确率: {scores.mean():.2f}")
print(f"准确率标准差: {scores.std():.2f}") # 标准差越小，说明模型越稳定
```
---
### **考点三：梯度下降**
模型（比如线性回归）是如何通过数据“学习”到最佳参数的？背后的大功臣就是梯度下降。
#### **【核心概念】**
*   **目标**：找到一个函数的最小值。在机器学习中，这个函数通常是**损失函数**（比如均方误差），我们希望误差越小越好。
*   **思想**：想象你站在一座山上，想在最短时间内走到山谷（最低点）。你会怎么做？环顾四周，找到最陡峭的下坡方向，然后朝那个方向走一小步。重复这个过程，你最终就能到达山谷。
#### **【考点提炼】**
1.  **梯度**：在函数上某一点，梯度是一个**向量**，它指向函数值增长最快的方向。
2.  **梯度下降**：为了找到最小值，我们只需要朝着梯度的**相反方向**迈步即可。
3.  **步长**：每次迈步的大小。步子太大，可能会“跨过”最低点；步子太小，下山速度太慢。
4.  **核心公式**：`新参数 = 旧参数 - 学习率 * 梯度`
#### **【直观理解】**
PPT中的例子 `f(x) = x²` 是理解梯度下降的最佳案例。
*   函数的导数（梯度）是 `f'(x) = 2x`。
*   假设我们现在在 `x = 2` 的位置，梯度是 `4`（指向右边，是上山方向）。
*   我们想下山，所以往相反方向走：`新x = 2 - 0.1 * 4 = 1.6`。
*   假设我们现在在 `x = -2` 的位置，梯度是 `-4`（指向左边，也是上山方向）。
*   我们想下山，还是往相反方向走：`新x = -2 - 0.1 * (-4) = -1.6`。
*   你看，无论从哪开始，我们都在向 `x=0` 这个最低点靠近！

### **梯度下降的直观理解**
![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)
![alt text](image-3.png)
---
### **期末必做练习题**
为了让你彻底掌握，这里有两道和PPT配套的练习题，一道基础，一道进阶。
#### **练习1：模型对比（基础题）**
**题目**：使用`sklearn`加载波士顿房价数据集（或`load_diabetes`），分别用**线性回归**和**支持向量机（回归器）**进行建模。使用**5折交叉验证**比较哪个模型的平均性能更好。
**提示**：
*   `from sklearn.svm import SVR`
*   `cross_val_score`函数可以接受任何模型，只需要换一下模型实例即可。
#### **练习2：手撕线性回归（挑战题）**
**题目**：不使用`sklearn.linear_model.LinearRegression`，仅用`NumPy`库，实现一个**一元线性回归**模型。
**要求**：
1.  定义模型：`y_pred = w * x + b`
2.  定义损失函数：均方误差 `MSE = (1/N) * Σ(y_true - y_pred)²`
3.  计算`MSE`对参数`w`和`b`的**梯度**（偏导数）。
4.  使用**梯度下降**循环更新`w`和`b`。
5.  最后将你学到的`w`和`b`与`sklearn`的结果进行对比。
**提示**：
*   这是理解梯度下降工作原理的最好方式！
*   `w`的梯度：`∂MSE/∂w = (2/N) * Σ(x * (y_pred - y_true))`
*   `b`的梯度：`∂MSE/∂b = (2/N) * Σ(y_pred - y_true)`