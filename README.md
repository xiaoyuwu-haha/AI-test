# 线性回归预测算法（Simple Linear Regression）

这是一个使用**一元线性回归**进行预测的最小示例项目，包含：

- 线性回归算法实现（闭式解，最小二乘法）
- 测试用例（`unittest`）
- 使用说明

## 1. 算法说明

模型形式：

\[
y = b_0 + b_1 x
\]

其中：

- `b1`（斜率）
- `b0`（截距）

通过最小二乘法闭式解计算：

\[
b_1 = \frac{\sum (x_i-\bar{x})(y_i-\bar{y})}{\sum (x_i-\bar{x})^2}
\]

\[
b_0 = \bar{y} - b_1\bar{x}
\]

## 2. 文件结构

```text
.
├── linear_regression.py
├── test_linear_regression.py
└── README.md
```

## 3. 运行示例

```bash
python linear_regression.py
```

你将看到类似输出：

```text
Predictions: [13.0, 15.0, 17.0]
```

## 4. 运行测试

```bash
python -m unittest -v
```

预期：所有测试通过。

## 5. Test 案例说明

`test_linear_regression.py` 中提供了三个测试：

1. **精确线性关系测试**：训练数据满足 `y = 2x + 1`，验证参数和预测值。
2. **R² 指标测试**：在轻微噪声数据上验证 `R² > 0.98`。
3. **异常输入测试**：验证样本过少、`x` 全相等、未训练即预测等错误场景。

## 6. 可扩展方向

- 支持多特征（多元线性回归）
- 增加标准化、正则化（Ridge/Lasso）
- 接入 `numpy`/`pandas` 提升性能
