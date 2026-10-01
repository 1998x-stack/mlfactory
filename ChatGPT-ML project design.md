# ML project design

**User:** Anonymous (harbertparker90526@outlook.com)  
**Created:** 9/16/2025 23:12:15  
**Updated:** 9/17/2025 0:00:18  
**Exported:** 9/17/2025 0:12:05  
**Link:** [https://chatgpt.com/g/g-p-68c390f088dc81918596271e1836757f-deepsearch/c/68c97e4e-5124-832e-a783-34c56f32fd49](https://chatgpt.com/g/g-p-68c390f088dc81918596271e1836757f-deepsearch/c/68c97e4e-5124-832e-a783-34c56f32fd49)  

## Prompt:
2025-09-16 23:12:13

BUILD Machine learning project from scratch using scipy, numpy pandas
the project is pluggable and use factory mode please 

first add modules: Linear classification linear regression, svm classificcation and svm regression please

plan and design  code category
and code file by file:

已思考 1m 8s

正在读取文档

用户希望创建一个基于SciPy、NumPy和Pandas的机器学习项目，采用可插拔工厂模式，缺少scikit-learn。需要实现线性分类、线性回归、SVM分类与回归模块，同时设计代码结构。用户偏好工业级代码，PEP-257文档，使用Google风格文档和中文注释，并要求包括测试、配置文件、CLI功能（使用argparse）和日志记录模块。

为了实现SVM的软间隔线性分类，我们可以使用梯度下降或Pegasos算法，也可以尝试cvxopt。按用户要求使用SciPy，我们可以利用scipy.optimize例如L-BFGS-B来求解带L2正则化的铰链损失。对于SVM回归(支持向量回归)，我们实现ε-不敏感损失并使用梯度(或子梯度)，同时考虑平滑处理。工厂模式需要注册模型，通过文件组织代码。

为用户设计一个可插拔的SVM项目结构，包括基本文件配置：

*   `mlfactory/`：包含核心实现如训练器、模型注册、数据集处理，以及具体模型的代码（线性回归、分类器、SVM等）。
*   `tests/`：包含基本的pytest测试。
*   `requirements.txt`：列出依赖库。
*   配置文件和命令行接口提供训练支持。

为了符合用户的需求，我需要实现以下内容：

*   `BaseModel` 抽象类，包含 `fit(X, y)`，`predict(X)`，`decision_function` 和 `predict_proba` 方法（针对逻辑回归）。
*   使用 `StandardScaler` 进行数据标准化，数据集加载器能够读取 CSV 文件路径及目标列。
*   训练器 `Trainer` 类：通用模型，支持分类和回归，使用合适的评测指标（如准确率、F1 分数、MSE，MAE，R2）。

对于优化：

*   `LinearRegression` 提供两种选择：闭式解法（法方程+L2正则）或梯度下降法。
*   `LinearClassifier` 实现二分类和多分类逻辑回归，使用 L-BFGS-B 进行优化。

完成

## Response:
2025-09-16 23:13:24

Awesome — let’s spin up a clean, pluggable “factory-mode” ML project that depends only on NumPy, SciPy, and pandas. It ships four first-class model modules you asked for:

*   Linear Regression
*   Linear Classification (Logistic Regression, OvR multi-class)
*   SVM Classification (linear, hinge loss; OvR multi-class)
*   SVM Regression (linear ε-SVR in the primal)

Design highlights:

*   A tiny but robust core with a `BaseModel` protocol, a `ModelRegistry` factory, dataset helpers, metrics, and training utilities.
*   Models are independent plug-ins registered via a decorator; adding a new model = dropping in a file.
*   Reproducible training with Loguru logging, YAML configs, and a single CLI entrypoint.
*   Only NumPy/SciPy/pandas/PyYAML/Loguru. No scikit-learn.

Below is the full project laid out **file by file**.

* * *

1) Project tree
===============

```
mlfactory/
├─ requirements.txt
├─ setup.cfg
├─ README.md
├─ configs/
│  ├─ regression.yaml
│  └─ classification.yaml
├─ scripts/
│  ├─ train_regression.sh
│  └─ train_classification.sh
├─ mlfactory/
│  ├─ __init__.py
│  ├─ cli.py
│  ├─ core/
│  │  ├─ base.py
│  │  ├─ registry.py
│  │  ├─ metrics.py
│  │  ├─ datasets.py
│  │  └─ trainers.py
│  ├─ models/
│  │  ├─ linear_regression.py
│  │  ├─ linear_classifier.py
│  │  ├─ svm_classifier.py
│  │  └─ svm_regressor.py
│  └─ utils/
│     ├─ data.py
│     └─ optim.py
└─ tests/
   ├─ test_factory.py
   ├─ test_linear_models.py
   └─ test_svm_models.py
```

* * *

2) Files
========

### requirements.txt

```txt
numpy>=1.24
scipy>=1.11
pandas>=2.0
PyYAML>=6.0
loguru>=0.7
```

### setup.cfg

```ini
[flake8]
max-line-length = 100
extend-ignore = E203,E266,E501,W503
exclude = .git,__pycache__,build,dist

[tool:pytest]
testpaths = tests
addopts = -q

[isort]
profile = black
```

### README.md

````markdown
# mlfactory

A lightweight, **pluggable** machine-learning project built from scratch on NumPy, SciPy, and pandas.
It provides a factory-based registry to assemble models and trainers via YAML/CLI.

## Models
- `linear_regression`
- `linear_classifier` (logistic, OvR)
- `svm_classifier` (linear hinge loss, OvR)
- `svm_regressor` (linear epsilon-SVR in primal)

## Quickstart
```bash
pip install -r requirements.txt

# Train regression
python -m mlfactory.cli --cfg configs/regression.yaml

# Train classification
python -m mlfactory.cli --cfg configs/classification.yaml
````

````

### configs/regression.yaml
```yaml
SEED: 42
TASK: regression
DATA:
  csv_path: "./examples/regression.csv"    # or generate synthetic if missing
  target: "y"
  standardize: true
  test_size: 0.2
MODEL:
  name: "linear_regression"                # or "svm_regressor"
  params:
    fit_intercept: true
    l2: 0.0                                # ridge strength; 0 for OLS closed-form
    solver: "auto"                         # "auto" -> normal eq if l2=0 else L-BFGS
TRAIN:
  max_iter: 2000
  batch_size: 256
  lr: 0.1
  tol: 1.0e-6
LOG:
  level: "INFO"
````

### configs/classification.yaml

```yaml
SEED: 42
TASK: classification
DATA:
  csv_path: "./examples/classification.csv"
  target: "label"
  standardize: true
  test_size: 0.2
MODEL:
  name: "linear_classifier"                # or "svm_classifier"
  params:
    fit_intercept: true
    l2: 1.0
    multi_class: "ovr"                     # one-vs-rest
    solver: "lbfgs"                        # logistic uses L-BFGS-B
TRAIN:
  max_iter: 1000
  batch_size: 256
  lr: 0.1
  tol: 1.0e-6
LOG:
  level: "INFO"
```

### scripts/train\_regression.sh

```bash
#!/usr/bin/env bash
set -e
python -m mlfactory.cli --cfg configs/regression.yaml
```

### scripts/train\_classification.sh

```bash
#!/usr/bin/env bash
set -e
python -m mlfactory.cli --cfg configs/classification.yaml
```

* * *

Package source
--------------

### mlfactory/**init**.py

```python
"""mlfactory package init."""
__all__ = ["core", "models", "utils"]
__version__ = "0.1.0"
```

### mlfactory/cli.py

```python
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml
from loguru import logger

from mlfactory.core.datasets import load_dataframe, train_test_split_df, extract_xy
from mlfactory.core.metrics import (accuracy_score, f1_macro, mae, mse, r2_score)
from mlfactory.core.registry import ModelRegistry
from mlfactory.core.trainers import set_seed
from mlfactory.utils.data import StandardScaler

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mlfactory: pluggable ML from scratch.")
    parser.add_argument("--cfg", type=str, required=True, help="YAML config path.")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    # Logging
    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level=cfg.get("LOG", {}).get("level", "INFO"))

    # Seed
    seed = int(cfg.get("SEED", 42))
    set_seed(seed)

    # Data
    data_cfg = cfg["DATA"]
    csv_path = Path(data_cfg["csv_path"])
    if not csv_path.exists():
        logger.warning(f"CSV not found at {csv_path}. Generating a synthetic dataset for demo.")
        if cfg["TASK"] == "regression":
            # synthetic regression
            rng = np.random.default_rng(seed)
            X = rng.normal(size=(1000, 8))
            w = rng.normal(size=(8,))
            y = X @ w + rng.normal(scale=0.5, size=(1000,))
            df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
            df[data_cfg["target"]] = y
        else:
            # synthetic classification (3 classes)
            rng = np.random.default_rng(seed)
            X = rng.normal(size=(1200, 8))
            W = rng.normal(size=(8, 3))
            logits = X @ W
            y = logits.argmax(axis=1)
            df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
            df[data_cfg["target"]] = y
    else:
        df = load_dataframe(csv_path)

    # Split
    df_tr, df_te = train_test_split_df(df, test_size=float(data_cfg.get("test_size", 0.2)), seed=seed)

    X_tr, y_tr, feature_cols = extract_xy(df_tr, data_cfg["target"])
    X_te, y_te, _ = extract_xy(df_te, data_cfg["target"], feature_cols=feature_cols)

    # Standardize (train stats only)
    scaler = None
    if bool(data_cfg.get("standardize", True)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

    # Model
    model_name = cfg["MODEL"]["name"]
    params = cfg["MODEL"].get("params", {})
    ModelCls = ModelRegistry.get(model_name)
    model = ModelCls(**params)

    # Fit
    model.fit(X_tr, y_tr)

    # Evaluate
    task = cfg["TASK"]
    if task == "regression":
        preds = model.predict(X_te)
        _mse = mse(y_te, preds)
        _mae = mae(y_te, preds)
        _r2 = r2_score(y_te, preds)
        logger.info(f"\n[Eval Regression] MSE={_mse:.6f}  MAE={_mae:.6f}  R2={_r2:.6f}\n")
    else:
        preds = model.predict(X_te)
        _acc = accuracy_score(y_te, preds)
        _f1 = f1_macro(y_te, preds)
        logger.info(f"\n[Eval Classification] ACC={_acc:.6f}  F1-macro={_f1:.6f}\n")

if __name__ == "__main__":
    main()
```

* * *

### mlfactory/core/base.py

```python
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol

import numpy as np

class BaseModel(ABC):
    """Base interface for all models.

    All models must implement fit() and predict().

    中文说明：
    - 所有模型需实现 `fit` 与 `predict` 方法；
    - 可选实现 `decision_function` / `predict_proba` 以便分类可视化或阈值化。
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseModel":
        """Train model on features X and targets y.

        Args:
            X: (n_samples, n_features)
            y: (n_samples,)

        Returns:
            self
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict outputs for features X."""
        raise NotImplementedError

    # Optional classification helpers
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return raw scores; override in linear models if applicable."""
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probabilities; override for logistic regression."""
        raise NotImplementedError
```

### mlfactory/core/registry.py

```python
from __future__ import annotations

from typing import Callable, Dict, Type

from loguru import logger

from mlfactory.core.base import BaseModel

class ModelRegistry:
    """Simple name → class registry for plug-and-play models."""

    _REG: Dict[str, Type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type[BaseModel]], Type[BaseModel]]:
        """Decorator to register a model class under a string name.

        中文说明：使用装饰器 `@ModelRegistry.register("name")` 即可将模型注入工厂。
        """
        def _decorator(model_cls: Type[BaseModel]) -> Type[BaseModel]:
            if name in cls._REG:
                logger.warning(f"[ModelRegistry] Overwriting model name: {name}")
            cls._REG[name] = model_cls
            return model_cls

        return _decorator

    @classmethod
    def get(cls, name: str) -> Type[BaseModel]:
        if name not in cls._REG:
            raise KeyError(f"Model '{name}' not found. Registered: {list(cls._REG)}")
        return cls._REG[name]
```

### mlfactory/core/metrics.py

```python
from __future__ import annotations

import numpy as np

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))

def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))

def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Classification accuracy."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return float(np.mean(y_true == y_pred))

def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-averaged F1 for multi-class."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    labels = np.unique(y_true)
    f1s = []
    for c in labels:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        f1s.append(f1)
    return float(np.mean(f1s))
```

### mlfactory/core/datasets.py

```python
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

def load_dataframe(path: Path) -> pd.DataFrame:
    """Load CSV into DataFrame with dtype inference."""
    return pd.read_csv(path)

def train_test_split_df(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic split by permutation.

    中文说明：简易的可复现实验划分，不依赖外部库。
    """
    n = len(df)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    cut = int(n * (1.0 - test_size))
    tr = df.iloc[idx[:cut]].reset_index(drop=True)
    te = df.iloc[idx[cut:]].reset_index(drop=True)
    return tr, te

def extract_xy(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract feature matrix X and target y from a DataFrame."""
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy()
    return X, y, feature_cols
```

### mlfactory/core/trainers.py

```python
from __future__ import annotations

import os
import random

import numpy as np

def set_seed(seed: int) -> None:
    """Set global RNG seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
```

* * *

### mlfactory/utils/data.py

```python
from __future__ import annotations

import numpy as np

class StandardScaler:
    """Mean-variance standardization with train-only stats.

    中文说明：标准化器，仅使用训练集估计均值与方差；预测时复用统计量。
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-12] = 1.0  # 防止除以零
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None, "Call fit first."
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
```

### mlfactory/utils/optim.py

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
from scipy.optimize import minimize

@dataclass
class LBFGSResult:
    x: np.ndarray
    success: bool
    n_iter: int
    fun: float

def lbfgs_optimize(
    x0: np.ndarray,
    func_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    max_iter: int = 500,
    tol: float = 1e-6,
) -> LBFGSResult:
    """Convenience wrapper for SciPy's L-BFGS-B.

    Args:
        x0: Initial parameter vector.
        func_grad: Callable returning (loss, gradient).
        max_iter: Max iterations.
        tol: Convergence tolerance.

    Returns:
        LBFGSResult
    """

    def _fun(x: np.ndarray) -> float:
        f, _ = func_grad(x)
        return float(f)

    def _jac(x: np.ndarray) -> np.ndarray:
        _, g = func_grad(x)
        return g.astype(float)

    res = minimize(
        _fun,
        x0,
        method="L-BFGS-B",
        jac=_jac,
        options={"maxiter": max_iter, "ftol": tol},
    )
    return LBFGSResult(x=res.x, success=bool(res.success), n_iter=res.nit, fun=float(res.fun))
```

* * *

Models
------

### mlfactory/models/linear\_regression.py

```python
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.utils.optim import lbfgs_optimize

@ModelRegistry.register("linear_regression")
class LinearRegression(BaseModel):
    """Linear regression with optional L2 (Ridge) and two solvers.

    - If l2 == 0 and fit_intercept: uses closed-form normal equations (adds bias column).
    - If l2 > 0 or solver == 'lbfgs': optimize squared loss via L-BFGS-B.

    中文说明：
    - 纯 OLS 情况采用解析解；含 L2 或强制使用 L-BFGS 采用数值优化。
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        l2: float = 0.0,
        solver: str = "auto",
        max_iter: int = 2000,
        tol: float = 1e-6,
    ) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.l2 = float(l2)
        self.solver = solver
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.coef_: Optional[np.ndarray] = None  # (n_features,)
        self.intercept_: float = 0.0

    def _augment(self, X: np.ndarray) -> np.ndarray:
        if not self.fit_intercept:
            return X
        ones = np.ones((X.shape[0], 1), dtype=float)
        return np.hstack([X, ones])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if (self.solver == "auto" and self.l2 == 0.0) or self.solver == "normal":
            # Normal equations
            Xb = self._augment(X)
            A = Xb.T @ Xb
            b = Xb.T @ y
            # Ridge if l2>0 even in normal (fallback)
            if self.l2 > 0.0:
                A = A + self.l2 * np.eye(A.shape[0])
            w = np.linalg.pinv(A) @ b
            if self.fit_intercept:
                self.coef_ = w[:-1]
                self.intercept_ = float(w[-1])
            else:
                self.coef_ = w
                self.intercept_ = 0.0
            return self

        # L-BFGS-B on squared loss + L2
        n_features = X.shape[1]
        w0 = np.zeros(n_features + (1 if self.fit_intercept else 0), dtype=float)

        def _loss_grad(wb: np.ndarray) -> Tuple[float, np.ndarray]:
            if self.fit_intercept:
                w, b = wb[:-1], wb[-1]
            else:
                w, b = wb, 0.0
            resid = X @ w + b - y
            loss = 0.5 * np.mean(resid ** 2) + 0.5 * self.l2 * np.sum(w ** 2)
            # gradients
            gw = (X.T @ resid) / X.shape[0] + self.l2 * w
            gb = float(np.mean(resid)) if self.fit_intercept else 0.0
            if self.fit_intercept:
                g = np.concatenate([gw, np.array([gb])])
            else:
                g = gw
            return float(loss), g

        res = lbfgs_optimize(w0, _loss_grad, max_iter=self.max_iter, tol=self.tol)
        wb = res.x
        if self.fit_intercept:
            self.coef_ = wb[:-1]
            self.intercept_ = float(wb[-1])
        else:
            self.coef_ = wb
            self.intercept_ = 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return X @ self.coef_ + self.intercept_
```

### mlfactory/models/linear\_classifier.py

```python
from __future__ import annotations

from typing import Callable, Tuple

import numpy as np

from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.utils.optim import lbfgs_optimize

def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40, 40)
    return 1.0 / (1.0 + np.exp(-z))

@ModelRegistry.register("linear_classifier")
class LogisticOVR(BaseModel):
    """Logistic Regression with OvR multi-class strategy and L2.

    优化：L-BFGS-B；对每个类别训练一组二分类器（one-vs-rest）。
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        l2: float = 1.0,
        multi_class: str = "ovr",
        solver: str = "lbfgs",
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.l2 = float(l2)
        self.multi_class = str(multi_class)
        self.solver = solver
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.classes_: np.ndarray | None = None
        self.W_: np.ndarray | None = None  # (n_features, n_classes)
        self.b_: np.ndarray | None = None  # (n_classes,)

    def _fit_binary(self, X: np.ndarray, y01: np.ndarray) -> Tuple[np.ndarray, float]:
        n_features = X.shape[1]
        w0 = np.zeros(n_features + (1 if self.fit_intercept else 0), dtype=float)

        def _loss_grad(wb: np.ndarray) -> Tuple[float, np.ndarray]:
            if self.fit_intercept:
                w, b = wb[:-1], wb[-1]
            else:
                w, b = wb, 0.0
            z = X @ w + b
            p = _sigmoid(z)
            # Negative log-likelihood + L2
            eps = 1e-12
            loss = -np.mean(y01 * np.log(p + eps) + (1 - y01) * np.log(1 - p + eps)) + 0.5 * self.l2 * np.sum(w ** 2)
            # gradient
            diff = p - y01
            gw = (X.T @ diff) / X.shape[0] + self.l2 * w
            gb = float(np.mean(diff)) if self.fit_intercept else 0.0
            if self.fit_intercept:
                g = np.concatenate([gw, np.array([gb])])
            else:
                g = gw
            return float(loss), g

        res = lbfgs_optimize(w0, _loss_grad, max_iter=self.max_iter, tol=self.tol)
        if self.fit_intercept:
            return res.x[:-1], float(res.x[-1])
        return res.x, 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticOVR":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)
        classes = np.unique(y)
        self.classes_ = classes
        W = []
        b = []
        for c in classes:
            y01 = (y == c).astype(float)
            wc, bc = self._fit_binary(X, y01)
            W.append(wc)
            b.append(bc)
        self.W_ = np.stack(W, axis=1)  # (n_features, n_classes)
        self.b_ = np.array(b)          # (n_classes,)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.W_ is not None and self.b_ is not None
        return X @ self.W_ + self.b_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        # OvR probabilities via calibrated sigmoid per class then normalize
        P = _sigmoid(scores)
        row_sum = P.sum(axis=1, keepdims=True) + 1e-12
        return P / row_sum

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        idx = scores.argmax(axis=1)
        assert self.classes_ is not None
        return self.classes_[idx]
```

### mlfactory/models/svm\_classifier.py

```python
from __future__ import annotations

import numpy as np

from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

@ModelRegistry.register("svm_classifier")
class LinearSVM_OVR(BaseModel):
    """Linear SVM (hinge loss, L2) with OvR multi-class, trained by Pegasos-like SGD.

    中文说明：
    - 采用 Pegasos 随机次梯度优化器优化 L2 正则的 hinge 损失；
    - 多分类使用 OvR，每个类别一个线性分离器；
    - 仅支持线性核（工业工程易控、快速、可扩展）。
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        l2: float = 1.0,          # == 1/C in common SVM notation
        epochs: int = 15,
        batch_size: int = 128,
        seed: int = 42,
    ) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.l2 = float(l2)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.classes_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None

    def _fit_binary(self, X: np.ndarray, y_pm: np.ndarray) -> tuple[np.ndarray, float]:
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        w = np.zeros(d, dtype=float)
        b = 0.0

        def _minibatches() -> list[np.ndarray]:
            idx = np.arange(n)
            rng.shuffle(idx)
            return [idx[i:i+self.batch_size] for i in range(0, n, self.batch_size)]

        t = 0
        for _ in range(self.epochs):
            for batch in _minibatches():
                t += 1
                eta = 1.0 / (self.l2 * t)  # Pegasos schedule
                Xb, yb = X[batch], y_pm[batch]
                margin = yb * (Xb @ w + (b if self.fit_intercept else 0.0))
                mask = margin < 1.0  # hinge active
                # Subgradient step
                grad_w = self.l2 * w - np.mean((yb[mask, None] * Xb[mask]), axis=0) if np.any(mask) else self.l2 * w
                w = w - eta * grad_w
                if self.fit_intercept:
                    grad_b = -np.mean(yb[mask]) if np.any(mask) else 0.0
                    b = b - eta * grad_b
                # Optional projection for regularization stability
                norm = np.linalg.norm(w)
                bound = 1.0 / np.sqrt(self.l2)
                if norm > bound:
                    w = w * (bound / (norm + 1e-12))
        return w, b

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVM_OVR":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)
        classes = np.unique(y)
        self.classes_ = classes
        W, b = [], []
        for c in classes:
            y_pm = np.where(y == c, 1.0, -1.0).astype(float)
            wc, bc = self._fit_binary(X, y_pm)
            W.append(wc)
            b.append(bc)
        self.W_ = np.stack(W, axis=1)
        self.b_ = np.array(b)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.W_ is not None and self.b_ is not None
        return X @ self.W_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        idx = scores.argmax(axis=1)
        assert self.classes_ is not None
        return self.classes_[idx]
```

### mlfactory/models/svm\_regressor.py

```python
from __future__ import annotations

from typing import Tuple

import numpy as np

from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

@ModelRegistry.register("svm_regressor")
class LinearSVR(BaseModel):
    """Linear ε-SVR in the primal with L2 regularization, optimized by subgradient SGD.

    损失函数：
        0.5 * ||w||^2 * l2 + C * mean( max(0, |y - (w^T x + b)| - epsilon) )

    说明：
        - 仅线性核；
        - 使用次梯度，简单稳定，适合工程快速落地；
        - 参数：l2 (正则强度), C (惩罚系数), epsilon (ε 范围)。
    """

    def __init__(
        self,
        fit_intercept: bool = True,
        l2: float = 1.0,
        C: float = 1.0,
        epsilon: float = 0.1,
        epochs: int = 15,
        batch_size: int = 128,
        seed: int = 42,
    ) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.l2 = float(l2)
        self.C = float(C)
        self.epsilon = float(epsilon)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def _subgrad(self, r: np.ndarray) -> np.ndarray:
        """Subgradient of epsilon-insensitive absolute loss, elementwise."""
        # loss = max(0, |r| - epsilon)
        g = np.zeros_like(r)
        pos = r > self.epsilon
        neg = r < -self.epsilon
        g[pos] = 1.0
        g[neg] = -1.0
        return g

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVR":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        w = np.zeros(d, dtype=float)
        b = 0.0

        def _batches():
            idx = np.arange(n)
            rng.shuffle(idx)
            for i in range(0, n, self.batch_size):
                yield idx[i:i+self.batch_size]

        t = 0
        for _ in range(self.epochs):
            for batch in _batches():
                t += 1
                eta = 1.0 / (self.l2 * t)  # schedule similar to Pegasos, works well in practice
                Xb, yb = X[batch], y[batch]
                r = (Xb @ w + (b if self.fit_intercept else 0.0)) - yb  # prediction residual
                g_eps = self._subgrad(r)  # shape (m,)
                # grads
                gw = self.l2 * w + self.C * (Xb.T @ g_eps) / Xb.shape[0]
                gb = self.C * float(np.mean(g_eps)) if self.fit_intercept else 0.0
                # update
                w -= eta * gw
                if self.fit_intercept:
                    b -= eta * gb
                # projection (optional)
                norm = np.linalg.norm(w)
                bound = 1.0 / np.sqrt(self.l2)
                if norm > bound:
                    w = w * (bound / (norm + 1e-12))

        self.coef_ = w
        self.intercept_ = b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return X @ self.coef_ + (self.intercept_ if self.fit_intercept else 0.0)
```

* * *

Tests
-----

### tests/test\_factory.py

```python
import numpy as np

from mlfactory.core.registry import ModelRegistry

def test_registry_has_models():
    for name in ["linear_regression", "linear_classifier", "svm_classifier", "svm_regressor"]:
        cls = ModelRegistry.get(name)
        assert cls is not None
```

### tests/test\_linear\_models.py

```python
import numpy as np

from mlfactory.core.registry import ModelRegistry

def test_linear_regression_fit_predict():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    w_true = rng.normal(size=(5,))
    y = X @ w_true + 0.1 * rng.normal(size=(200,))
    LinReg = ModelRegistry.get("linear_regression")
    model = LinReg(fit_intercept=True, l2=0.0, solver="auto")
    model.fit(X, y)
    y_hat = model.predict(X)
    # Should be very close
    assert np.mean((y - y_hat) ** 2) < 0.05

def test_logistic_classifier_binary():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    w = rng.normal(size=(4,))
    logits = X @ w
    y = (logits > 0).astype(int)
    Logit = ModelRegistry.get("linear_classifier")
    clf = Logit(fit_intercept=True, l2=1.0)
    clf.fit(X, y)
    preds = clf.predict(X)
    acc = (preds == y).mean()
    assert acc > 0.9
```

### tests/test\_svm\_models.py

```python
import numpy as np

from mlfactory.core.registry import ModelRegistry

def test_svm_classifier_linear_separable():
    rng = np.random.default_rng(0)
    n = 400
    Xp = rng.normal(loc=1.0, scale=0.5, size=(n//2, 2))
    Xn = rng.normal(loc=-1.0, scale=0.5, size=(n//2, 2))
    X = np.vstack([Xp, Xn])
    y = np.array([1] * (n//2) + [0] * (n//2))
    SVM = ModelRegistry.get("svm_classifier")
    clf = SVM(l2=1.0, epochs=10, batch_size=64)
    clf.fit(X, y)
    preds = clf.predict(X)
    assert (preds == y).mean() > 0.95

def test_svm_regressor_basic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    w = rng.normal(size=(3,))
    y = X @ w + rng.normal(scale=0.1, size=(300,))
    SVR = ModelRegistry.get("svm_regressor")
    reg = SVR(l2=1.0, C=1.0, epsilon=0.05, epochs=12, batch_size=64)
    reg.fit(X, y)
    mse = np.mean((reg.predict(X) - y) ** 2)
    assert mse < 0.1
```

* * *

Notes on design & extensibility
-------------------------------

*   **Factory mode**: adding a new model is pure drop-in. Create `mlfactory/models/your_model.py`, implement `BaseModel`, and annotate with `@ModelRegistry.register("your_name")`. The CLI and YAML will automatically discover it.
*   **Optimization**:
    *   Logistic regression uses **L-BFGS-B** via SciPy for strong, stable convergence and analytic gradients.
    *   Linear regression prefers the normal equation for plain OLS; flips to L-BFGS if `l2>0`.
    *   SVMs (classifier & regressor) are **linear-kernel primal** with subgradient/Pegasos-style updates, which keeps the implementation compact, dependency-light, and production-friendly. You can later swap in quadratic programming if you want exact dual solutions.
*   **Multi-class**: both logistic and SVM classifier use **OvR** to stay simple and predictable.
*   **Data standardization**: train-only stats via a tiny `StandardScaler`. Toggle with `DATA.standardize`.

* * *

How to run quickly
------------------

1.  Install deps:

```bash
pip install -r requirements.txt
```

2.  Try synthetic demos (auto-generated if CSV missing):

```bash
python -m mlfactory.cli --cfg configs/regression.yaml
python -m mlfactory.cli --cfg configs/classification.yaml
```

* * *

If you’d like, I can add:

*   CSV examples in `examples/`, richer metrics, k-fold CV, early stopping, or QP-based SVM dual solvers.
*   A tiny plotting module using matplotlib for learning curves.
*   A registry for data transforms (pipelines) similar to the model registry.

## Prompt:
2025-09-16 23:26:37

1. add modules for fake/bubble data generate for classification and regression
2. add modules for preprocess please

## Response:
2025-09-16 23:27:52

已思考 1m 11s

我需要扩展项目，加入用于分类和回归的合成数据生成模块（例如“假数据”或“泡沫数据”生成），并增加预处理模块。此前项目只用到了numpy/scipy/pandas，并有utils.data.StandardScaler，现在需要更多的预处理器和合成数据生成器。根据用户的要求，我会提供逐步更新的代码，并在项目树中标出新增或修改的文件。我还会在代码中加入简短的中文注释。

我需要开发新的数据生成模块，可以放在 `mlfactory/generators/` 中，用于生成不同类型的合成数据，比如分类用的“泡沫”数据（可能是同心圆或 blobs）以及回归用的多项式数据和噪声。同时，也需要加入新的预处理模块，如 `MinMaxScaler`、`RobustScaler` 等，利用 `numpy/pandas` 生成预处理流水线。预计更新 `pipeline.py` 并修改 `cli.py` 配置。

我们需要对数据流进行变换和拟合/变换处理，保持数据流水线的步骤，并确保在训练和测试中使用拟合的统计信息。同时，配置文件将支持选择数据生成器类型（如“blobs”或“bubbles”）并设定参数。

新模块将加入生成数据的功能，并将预处理模块放入合适的目录，移除并推荐使用预处理流水线。

用户要求添加新模块，而不是移除，因此需要更新数据生成器和预处理流水线的测试。同时，README要更新，解释如何使用生成器和预处理功能。此外，cli要支持CSV路径和生成器选项，若生成器存在则忽略缺少CSV的警告。我还将执行项目结构的更新，并提供代码补丁和新的配置文件。

完成

Perfect—let’s extend the project with (1) **pluggable synthetic “fake/bubble” data generators** for both classification and regression, and (2) a **preprocess subsystem** (factory-mode) with a composable Pipeline (scalers, PCA, PolynomialFeatures, etc.). I’ll show the **updated tree** and then give you the **new/changed files, file by file**.

* * *

Updated project tree (new/changed)
==================================

```
mlfactory/
├─ requirements.txt
├─ setup.cfg
├─ README.md                        # (updated) usage of generator & preprocess
├─ configs/
│  ├─ regression.yaml               # (updated) add generator + PREPROCESS examples
│  └─ classification.yaml           # (updated) add generator + PREPROCESS examples
├─ scripts/
│  ├─ train_regression.sh
│  └─ train_classification.sh
├─ mlfactory/
│  ├─ __init__.py
│  ├─ cli.py                        # (updated) generator + preprocess pipeline
│  ├─ core/
│  │  ├─ base.py
│  │  ├─ registry.py
│  │  ├─ metrics.py
│  │  ├─ datasets.py                # (updated) generator entry
│  │  └─ trainers.py
│  ├─ generators/                   # (new)
│  │  ├─ __init__.py
│  │  └─ synthetic.py               # (new) blobs / bubbles / linear / poly
│  ├─ models/
│  │  ├─ linear_regression.py
│  │  ├─ linear_classifier.py
│  │  ├─ svm_classifier.py
│  │  └─ svm_regressor.py
│  └─ preprocess/                   # (new) factory-style preprocessors
│     ├─ __init__.py
│     ├─ base.py
│     ├─ registry.py
│     ├─ pipeline.py
│     ├─ scalers.py
│     ├─ pca.py
│     └─ poly.py
└─ tests/
   ├─ test_factory.py
   ├─ test_linear_models.py
   ├─ test_svm_models.py
   ├─ test_generators.py            # (new)
   └─ test_preprocess.py            # (new)
```

* * *

1) README.md (updated)
----------------------

````markdown
# mlfactory

A lightweight, **pluggable** machine-learning project built from scratch on NumPy, SciPy, and pandas.
It provides a factory-based registry to assemble **models**, **data generators**, and **preprocess pipelines**
via YAML/CLI.

## Models
- `linear_regression`
- `linear_classifier` (logistic, OvR)
- `svm_classifier` (linear hinge loss, OvR)
- `svm_regressor` (linear epsilon-SVR in primal)

## Synthetic Generators (plug-ins)
- `blobs` (multi-class Gaussian blobs)
- `bubbles` (concentric-ring classification, “bubble” classes)
- `linear_regression` (y = Xw + noise)
- `poly_regression` (polynomial target + noise)

## Preprocess Pipeline (plug-ins)
- `standard_scaler`, `minmax_scaler`, `robust_scaler`
- `pca` (SVD)
- `poly_features` (PolynomialFeatures)

## Quickstart
```bash
pip install -r requirements.txt

# Train regression (uses a generator + preprocess)
python -m mlfactory.cli --cfg configs/regression.yaml

# Train classification (uses a generator + preprocess)
python -m mlfactory.cli --cfg configs/classification.yaml
````

YAML snippets
-------------

```yaml
DATA:
  # Use generator instead of CSV
  source: "generator"
  target: "y"
  generator:
    name: "bubbles"              # blobs | bubbles | linear_regression | poly_regression
    params:
      n_samples: 1500
      n_features: 2
      n_classes: 3               # (for classification generators)
      radii: [0.8, 1.6, 2.5]     # (bubbles)
      noise: 0.08

PREPROCESS:
  steps:
    - { name: "standard_scaler" }
    - { name: "pca", params: { n_components: 0.95 } }   # variance ratio
    - { name: "poly_features", params: { degree: 2, include_bias: false } }
```

````

---

## 2) configs/regression.yaml (updated)
```yaml
SEED: 42
TASK: regression
DATA:
  source: "generator"                 # "csv" or "generator"
  csv_path: "./examples/regression.csv"
  target: "y"
  generator:
    name: "linear_regression"         # "linear_regression" | "poly_regression"
    params:
      n_samples: 1200
      n_features: 8
      noise: 0.5
      poly_degree: 3                  # used only for poly_regression
PREPROCESS:
  steps:
    - { name: "standard_scaler" }
    - { name: "pca", params: { n_components: 0.95 } }
MODEL:
  name: "linear_regression"           # or "svm_regressor"
  params:
    fit_intercept: true
    l2: 0.0
    solver: "auto"
TRAIN:
  max_iter: 2000
  batch_size: 256
  lr: 0.1
  tol: 1.0e-6
LOG:
  level: "INFO"
````

3) configs/classification.yaml (updated)
----------------------------------------

```yaml
SEED: 42
TASK: classification
DATA:
  source: "generator"
  csv_path: "./examples/classification.csv"
  target: "label"
  generator:
    name: "bubbles"                   # "blobs" | "bubbles"
    params:
      n_samples: 1500
      n_features: 2
      n_classes: 3
      radii: [0.8, 1.6, 2.5]          # for bubbles
      cluster_std: 1.0                # for blobs
      noise: 0.08
PREPROCESS:
  steps:
    - { name: "standard_scaler" }
MODEL:
  name: "svm_classifier"              # or "linear_classifier"
  params:
    fit_intercept: true
    l2: 0.5
    epochs: 15
    batch_size: 128
TRAIN:
  max_iter: 1000
  batch_size: 256
  lr: 0.1
  tol: 1.0e-6
LOG:
  level: "INFO"
```

* * *

4) mlfactory/generators/**init**.py (new)
-----------------------------------------

```python
"""Synthetic data generators (pluggable)."""
from .synthetic import GeneratorRegistry, build_dataframe_from_generator

__all__ = ["GeneratorRegistry", "build_dataframe_from_generator"]
```

5) mlfactory/generators/synthetic.py (new)
------------------------------------------

```python
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

class GeneratorRegistry:
    """Registry for pluggable synthetic dataset generators."""
    _REG: Dict[str, Callable[..., Tuple[np.ndarray, np.ndarray]]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Callable[..., Tuple[np.ndarray, np.ndarray]]], Callable[..., Tuple[np.ndarray, np.ndarray]]]:
        def _decorator(fn: Callable[..., Tuple[np.ndarray, np.ndarray]]):
            cls._REG[name] = fn
            return fn
        return _decorator

    @classmethod
    def get(cls, name: str) -> Callable[..., Tuple[np.ndarray, np.ndarray]]:
        if name not in cls._REG:
            raise KeyError(f"Generator '{name}' not found. Registered: {list(cls._REG)}")
        return cls._REG[name]

# ---------- Generators ----------

@GeneratorRegistry.register("blobs")
def gen_blobs(
    n_samples: int = 1000,
    n_features: int = 2,
    n_classes: int = 3,
    cluster_std: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Multiclass Gaussian blobs (classification)."""
    rng = np.random.default_rng(seed)
    X = np.empty((n_samples, n_features), dtype=float)
    y = np.empty((n_samples,), dtype=int)
    centers = rng.uniform(-3.0, 3.0, size=(n_classes, n_features))
    counts = np.full(n_classes, n_samples // n_classes, dtype=int)
    counts[: n_samples % n_classes] += 1
    start = 0
    for c, cnt in enumerate(counts):
        cov = (cluster_std ** 2) * np.eye(n_features)
        Xi = rng.multivariate_normal(centers[c], cov, size=cnt)
        X[start:start+cnt] = Xi
        y[start:start+cnt] = c
        start += cnt
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]

@GeneratorRegistry.register("bubbles")
def gen_bubbles(
    n_samples: int = 1500,
    n_features: int = 2,
    n_classes: int = 3,
    radii: list[float] | None = None,
    noise: float = 0.08,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Concentric rings (“bubbles”) classification in 2D or projected to n_features.

    - If n_features > 2, remaining dims are Gaussian noise.
    """
    if n_features < 2:
        raise ValueError("bubbles requires n_features >= 2.")
    rng = np.random.default_rng(seed)
    if radii is None:
        radii = [0.8, 1.6, 2.5][:n_classes]
    radii = list(radii)[:n_classes]
    counts = np.full(n_classes, n_samples // n_classes, dtype=int)
    counts[: n_samples % n_classes] += 1
    X = np.empty((n_samples, n_features), dtype=float)
    y = np.empty((n_samples,), dtype=int)
    start = 0
    for c, (r, cnt) in enumerate(zip(radii, counts)):
        angles = rng.uniform(0, 2*np.pi, size=cnt)
        rr = r + rng.normal(scale=noise, size=cnt)
        x1 = rr * np.cos(angles)
        x2 = rr * np.sin(angles)
        Xi = np.stack([x1, x2], axis=1)
        if n_features > 2:
            extra = rng.normal(scale=noise, size=(cnt, n_features - 2))
            Xi = np.hstack([Xi, extra])
        X[start:start+cnt] = Xi
        y[start:start+cnt] = c
        start += cnt
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]

@GeneratorRegistry.register("linear_regression")
def gen_linear_regression(
    n_samples: int = 1000,
    n_features: int = 8,
    noise: float = 0.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Linear regression: y = Xw + ε."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    w = rng.normal(size=(n_features,))
    y = X @ w + rng.normal(scale=noise, size=(n_samples,))
    return X, y

@GeneratorRegistry.register("poly_regression")
def gen_poly_regression(
    n_samples: int = 1000,
    n_features: int = 4,
    poly_degree: int = 3,
    noise: float = 0.5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Polynomial regression in first few dims; remaining dims are linear/noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    # Simple polynomial of x0 and x1
    x0 = X[:, 0]
    x1 = X[:, 1] if n_features > 1 else 0.0
    y = 0.0
    coef = 1.0
    for d in range(1, poly_degree + 1):
        y += coef * (x0 ** d)
        coef *= 0.5
    y += 0.8 * x1 - 0.3 * (x1 ** 2 if poly_degree >= 2 else x1)
    y += rng.normal(scale=noise, size=n_samples)
    return X, y

# ---------- Helper to build DataFrame ----------

def build_dataframe_from_generator(
    name: str,
    params: dict,
    target_col: str,
    seed: int,
) -> pd.DataFrame:
    """Create a DataFrame with features x0..x{d-1} and target column."""
    gen = GeneratorRegistry.get(name)
    X, y = gen(seed=seed, **(params or {}))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    df[target_col] = y
    return df
```

* * *

6) mlfactory/preprocess/**init**.py (new)
-----------------------------------------

```python
"""Pluggable preprocessing pipeline (factory-mode)."""
from .pipeline import Pipeline
from .registry import PreprocessRegistry

__all__ = ["Pipeline", "PreprocessRegistry"]
```

7) mlfactory/preprocess/base.py (new)
-------------------------------------

```python
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

class BaseTransformer(ABC):
    """Base interface for preprocess transformers.

    中文：预处理组件基类，必须实现 fit/transform 接口。
    """

    @abstractmethod
    def fit(self, X: np.ndarray) -> "BaseTransformer":
        ...

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        ...

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
```

8) mlfactory/preprocess/registry.py (new)
-----------------------------------------

```python
from __future__ import annotations

from typing import Dict, Type

from mlfactory.preprocess.base import BaseTransformer

class PreprocessRegistry:
    """Registry for preprocess transformers."""
    _REG: Dict[str, Type[BaseTransformer]] = {}

    @classmethod
    def register(cls, name: str):
        def _decorator(tcls: Type[BaseTransformer]):
            cls._REG[name] = tcls
            return tcls
        return _decorator

    @classmethod
    def get(cls, name: str) -> Type[BaseTransformer]:
        if name not in cls._REG:
            raise KeyError(f"Transformer '{name}' not found. Registered: {list(cls._REG)}")
        return cls._REG[name]
```

9) mlfactory/preprocess/pipeline.py (new)
-----------------------------------------

```python
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from mlfactory.preprocess.registry import PreprocessRegistry
from mlfactory.preprocess.base import BaseTransformer

class Pipeline:
    """Composable preprocess pipeline.

    Args:
        steps: list of (name, params) dicts from config.
    """

    def __init__(self, steps: List[dict] | None = None) -> None:
        self.steps_cfg: List[dict] = steps or []
        self.steps_: List[Tuple[str, BaseTransformer]] = []

    def _instantiate(self) -> None:
        self.steps_.clear()
        for item in self.steps_cfg:
            name = item["name"]
            params = item.get("params", {}) or {}
            T = PreprocessRegistry.get(name)
            self.steps_.append((name, T(**params)))

    def fit(self, X: np.ndarray) -> "Pipeline":
        self._instantiate()
        Z = X
        for _, tr in self.steps_:
            Z = tr.fit_transform(Z)
        self._Zshape = Z.shape  # for debug
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = X
        for _, tr in self.steps_:
            Z = tr.transform(Z)
        return Z

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self._instantiate()
        Z = X
        for _, tr in self.steps_:
            Z = tr.fit_transform(Z)
        self._Zshape = Z.shape
        return Z
```

10) mlfactory/preprocess/scalers.py (new)
-----------------------------------------

```python
from __future__ import annotations

import numpy as np

from mlfactory.preprocess.base import BaseTransformer
from mlfactory.preprocess.registry import PreprocessRegistry

@PreprocessRegistry.register("standard_scaler")
class StandardScalerT(BaseTransformer):
    """Mean-variance scaling."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalerT":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-12] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.std_

@PreprocessRegistry.register("minmax_scaler")
class MinMaxScalerT(BaseTransformer):
    """MinMax scaling to [0, 1]."""

    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MinMaxScalerT":
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.min_ is not None and self.max_ is not None
        X = np.asarray(X, dtype=float)
        data_range = self.max_ - self.min_
        data_range[data_range < 1e-12] = 1.0
        a, b = self.feature_range
        Z = (X - self.min_) / data_range
        return a + Z * (b - a)

@PreprocessRegistry.register("robust_scaler")
class RobustScalerT(BaseTransformer):
    """Robust scaling using median and IQR (quantile range)."""

    def __init__(self, q_min: float = 25.0, q_max: float = 75.0) -> None:
        self.q_min = q_min
        self.q_max = q_max
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "RobustScalerT":
        X = np.asarray(X, dtype=float)
        self.median_ = np.median(X, axis=0)
        q1 = np.percentile(X, self.q_min, axis=0)
        q3 = np.percentile(X, self.q_max, axis=0)
        self.iqr_ = q3 - q1
        self.iqr_[self.iqr_ < 1e-12] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.median_ is not None and self.iqr_ is not None
        X = np.asarray(X, dtype=float)
        return (X - self.median_) / self.iqr_
```

11) mlfactory/preprocess/pca.py (new)
-------------------------------------

```python
from __future__ import annotations

import numpy as np

from mlfactory.preprocess.base import BaseTransformer
from mlfactory.preprocess.registry import PreprocessRegistry

@PreprocessRegistry.register("pca")
class PCAT(BaseTransformer):
    """PCA via SVD.

    Args:
        n_components: int for number of comps, or float in (0,1] for variance ratio.
        whiten: if True, scale components by 1/sqrt(eigenvalues).
    """

    def __init__(self, n_components: int | float = 0.99, whiten: bool = False) -> None:
        self.n_components = n_components
        self.whiten = bool(whiten)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "PCAT":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        var = (S ** 2) / (X.shape[0] - 1)
        ratio = var / (var.sum() + 1e-12)

        if isinstance(self.n_components, float):
            cum = np.cumsum(ratio)
            k = int(np.searchsorted(cum, self.n_components) + 1)
        else:
            k = int(self.n_components)
        k = max(1, min(k, Vt.shape[0]))

        self.components_ = Vt[:k]
        self.singular_values_ = S[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        Xc = np.asarray(X, dtype=float) - self.mean_
        Z = Xc @ self.components_.T
        if self.whiten:
            # divide by std (sqrt eigenvalues)
            std = np.sqrt(self.explained_variance_ + 1e-12)
            Z = Z / std
        return Z
```

12) mlfactory/preprocess/poly.py (new)
--------------------------------------

```python
from __future__ import annotations

import itertools
import numpy as np

from mlfactory.preprocess.base import BaseTransformer
from mlfactory.preprocess.registry import PreprocessRegistry

@PreprocessRegistry.register("poly_features")
class PolynomialFeaturesT(BaseTransformer):
    """Polynomial feature expansion up to degree d.

    Args:
        degree: max polynomial degree (>=1).
        include_bias: whether to include 1 as a feature.
        interaction_only: if True, no power > 1 on any single feature.
    """

    def __init__(self, degree: int = 2, include_bias: bool = True, interaction_only: bool = False) -> None:
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.degree = int(degree)
        self.include_bias = bool(include_bias)
        self.interaction_only = bool(interaction_only)
        self._combinations: list[tuple[int, ...]] | None = None
        self.n_input_features_: int | None = None

    def fit(self, X: np.ndarray) -> "PolynomialFeaturesT":
        X = np.asarray(X, dtype=float)
        n_features = X.shape[1]
        self.n_input_features_ = n_features
        combs: list[tuple[int, ...]] = []
        # Build combinations of feature indices with repetitions allowed up to degree
        # If interaction_only, use combinations without replacement.
        for d in range(0 if self.include_bias else 1, self.degree + 1):
            if d == 0:
                combs.append(())
                continue
            if self.interaction_only:
                for c in itertools.combinations(range(n_features), d):
                    combs.append(c)
            else:
                for c in itertools.combinations_with_replacement(range(n_features), d):
                    combs.append(c)
        self._combinations = combs
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self._combinations is not None and self.n_input_features_ is not None
        X = np.asarray(X, dtype=float)
        feats = []
        for comb in self._combinations:
            if len(comb) == 0:
                feats.append(np.ones((X.shape[0], 1), dtype=float))
            else:
                z = np.ones(X.shape[0], dtype=float)
                for idx in comb:
                    z *= X[:, idx]
                feats.append(z.reshape(-1, 1))
        return np.hstack(feats)
```

* * *

13) mlfactory/core/datasets.py (updated)
----------------------------------------

```python
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd

from mlfactory.generators import build_dataframe_from_generator

def load_dataframe(path: Path) -> pd.DataFrame:
    """Load CSV into DataFrame with dtype inference."""
    return pd.read_csv(path)

def train_test_split_df(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic split by permutation."""
    n = len(df)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    cut = int(n * (1.0 - test_size))
    tr = df.iloc[idx[:cut]].reset_index(drop=True)
    te = df.iloc[idx[cut:]].reset_index(drop=True)
    return tr, te

def extract_xy(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract feature matrix X and target y from a DataFrame."""
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy()
    return X, y, feature_cols

def maybe_build_dataframe(
    data_cfg: Dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Return a DataFrame from CSV or a configured generator.

    DATA:
      source: "csv" | "generator"
      csv_path: "path.csv"
      target: "y"
      generator:
        name: "blobs" | "bubbles" | "linear_regression" | "poly_regression"
        params: {...}
    """
    source = data_cfg.get("source", "csv")
    target_col = data_cfg["target"]
    if source == "generator":
        gen_cfg = data_cfg.get("generator", {})
        name = gen_cfg.get("name", "blobs")
        params = gen_cfg.get("params", {}) or {}
        return build_dataframe_from_generator(name=name, params=params, target_col=target_col, seed=seed)
    else:
        csv_path = Path(data_cfg["csv_path"])
        return load_dataframe(csv_path)
```

* * *

14) mlfactory/cli.py (updated)
------------------------------

```python
from __future__ import annotations

import argparse
from typing import Any, Dict

import numpy as np
import yaml
from loguru import logger

from mlfactory.core.datasets import train_test_split_df, extract_xy, maybe_build_dataframe
from mlfactory.core.metrics import (accuracy_score, f1_macro, mae, mse, r2_score)
from mlfactory.core.registry import ModelRegistry
from mlfactory.core.trainers import set_seed
from mlfactory.preprocess.pipeline import Pipeline

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mlfactory: pluggable ML from scratch.")
    parser.add_argument("--cfg", type=str, required=True, help="YAML config path.")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    # Logging
    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level=cfg.get("LOG", {}).get("level", "INFO"))

    # Seed
    seed = int(cfg.get("SEED", 42))
    set_seed(seed)

    # Data (CSV or Generator)
    data_cfg = cfg["DATA"]
    df = maybe_build_dataframe(data_cfg, seed)

    # Split
    df_tr, df_te = train_test_split_df(df, test_size=float(data_cfg.get("test_size", 0.2)), seed=seed)

    X_tr, y_tr, feature_cols = extract_xy(df_tr, data_cfg["target"])
    X_te, y_te, _ = extract_xy(df_te, data_cfg["target"], feature_cols=feature_cols)

    # Preprocess Pipeline (if provided)
    pipe_cfg = cfg.get("PREPROCESS", {}).get("steps", [])
    if pipe_cfg:
        pipe = Pipeline(steps=pipe_cfg)
        X_tr = pipe.fit_transform(X_tr)
        X_te = pipe.transform(X_te)
        logger.info(f"[Preprocess] Applied pipeline, train shape -> {X_tr.shape}")
    else:
        logger.info("[Preprocess] No pipeline specified; using raw features.")

    # Model
    model_name = cfg["MODEL"]["name"]
    params = cfg["MODEL"].get("params", {})
    ModelCls = ModelRegistry.get(model_name)
    model = ModelCls(**params)

    # Fit
    model.fit(X_tr, y_tr)

    # Evaluate
    task = cfg["TASK"]
    if task == "regression":
        preds = model.predict(X_te)
        _mse = mse(y_te, preds)
        _mae = mae(y_te, preds)
        _r2 = r2_score(y_te, preds)
        logger.info(f"\n[Eval Regression] MSE={_mse:.6f}  MAE={_mae:.6f}  R2={_r2:.6f}\n")
    else:
        preds = model.predict(X_te)
        _acc = accuracy_score(y_te, preds)
        _f1 = f1_macro(y_te, preds)
        logger.info(f"\n[Eval Classification] ACC={_acc:.6f}  F1-macro={_f1:.6f}\n")

if __name__ == "__main__":
    main()
```

* * *

15) tests/test\_generators.py (new)
-----------------------------------

```python
import numpy as np

from mlfactory.generators import build_dataframe_from_generator

def test_blobs_dataframe():
    df = build_dataframe_from_generator(
        name="blobs",
        params=dict(n_samples=300, n_features=3, n_classes=4, cluster_std=0.7),
        target_col="label",
        seed=0,
    )
    assert "label" in df.columns
    assert df.shape == (300, 4)  # 3 features + 1 target
    assert df["label"].nunique() == 4

def test_bubbles_dataframe():
    df = build_dataframe_from_generator(
        name="bubbles",
        params=dict(n_samples=300, n_features=2, n_classes=3, radii=[0.8, 1.5, 2.2], noise=0.05),
        target_col="label",
        seed=0,
    )
    assert df.shape[1] == 3
    assert set(df["label"].unique()) <= {0, 1, 2}

def test_poly_regression_dataframe():
    df = build_dataframe_from_generator(
        name="poly_regression",
        params=dict(n_samples=200, n_features=4, poly_degree=3, noise=0.2),
        target_col="y",
        seed=0,
    )
    assert df.shape == (200, 5)
```

16) tests/test\_preprocess.py (new)
-----------------------------------

```python
import numpy as np

from mlfactory.preprocess.pipeline import Pipeline

def test_pipeline_scalers_and_pca():
    X = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    pipe = Pipeline(steps=[
        {"name": "standard_scaler"},
        {"name": "pca", "params": {"n_components": 1}}
    ])
    Z = pipe.fit_transform(X)
    assert Z.shape == (3, 1)
    Z2 = pipe.transform(X)
    assert np.allclose(Z, Z2, atol=1e-6)

def test_poly_features_shape():
    X = np.random.randn(5, 3)
    pipe = Pipeline(steps=[
        {"name": "poly_features", "params": {"degree": 2, "include_bias": False}}
    ])
    Z = pipe.fit_transform(X)
    # features: degree 1 -> 3, degree 2 (with replacement) -> 6; total 9
    assert Z.shape == (5, 9)
```

* * *

### Notes

*   “Bubble” generator = **concentric rings** (2D by nature; we allow extra noisy dims if `n_features>2`).
*   Generators/Preprocess are both **factory-registered**; adding new ones is drop-in.
*   Pipeline applies **fit on train** and **transform on test**, preserving train-only statistics.

If you want, I can also add:

*   `OneHotEncoder` for categorical features, `QuantileTransformer`, `StandardizeTargets` for regression, or a `DatasetRegistry` for CSV readers.

## Prompt:
2025-09-16 23:35:26

add modules for more ML algorithm such as KNN, kmeans, decision tree bag, forest (classification and regression) and so on
(pipeline logic)
PLAN and design give me code file by file

## Response:
2025-09-16 23:36:35

已思考 1m 5s

我们需要在之前设计的ML工厂基础上，添加KNN、K-means、决策树包和随机森林等算法。我会根据用户的要求，引入更多模块并创建新的代码文件。具体来说，涉及分类和回归的模型选择或交叉验证逻辑，同时保持结构一致，逐步实现这些新算法和管道。

KNN会使用基于距离的算法，并允许KD树作为可选项。分类时通过多数投票决定，回归使用k个邻居的平均值。KMeans将使用Lloyd算法和k-means++初始化，并支持max\_iter和tol参数。还需更新管道逻辑和CLI，支持聚类任务的评估与配置。

我们将为模型添加新的代码文件，包括KNN分类器和回归器，KMeans模型，决策树基础和集成方法（如Bagging和随机森林）。此外，新增测试、评估指标（如inertia）、配置和CLI支持聚类任务。代码将使用numpy、scipy和pandas库，并保持注释风格一致。

我们的目标是逐步添加KNN、KMeans、决策树、Bagging和随机森林算法，为每个模型提供基础类和树节点结构。我们将添加支持随机特征子采样、Bootstrap抽样等功能，同时在管道逻辑中支持模型和预处理链。提供更新后的项目树和逐步代码实现。

完成

Awesome—let’s extend the pluggable **factory-mode** project with:

*   **KNN** (classifier & regressor)
*   **K-Means** (clustering)
*   **Decision Tree** (CART; classifier & regressor)
*   **Bagging of Trees** (classifier & regressor)
*   **Random Forest** (classifier & regressor)
*   Minor updates to the **pipeline logic & CLI** to support a **clustering task** (for K-Means) while keeping the existing preprocess pipeline intact.

Below you’ll find a compact plan, the updated tree, and all **new/changed files, file-by-file**.

* * *

Plan (concise)
==============

*   Keep the **registry/factory** approach: every algorithm is a drop-in under `mlfactory/models/…` and registers itself via `@ModelRegistry.register("<name>")`.
*   **KNN**: brute-force Euclidean distances; `weights="uniform"|"distance"`, `k>=1`. Classification uses majority voting (tie → smallest label); regression uses mean (or distance-weighted).
*   **K-Means**: k-means++ init; Lloyd iterations; `n_init`, `max_iter`, `tol`; exposes `labels_`, `cluster_centers_`, `inertia_`, `predict`.
*   **Decision Trees (CART)**: binary splits on numeric features; Gini for classification, variance for regression; parameters `max_depth`, `min_samples_split`, `max_features`; handles feature subsampling for RF.
*   **Bagging & Random Forests**: bootstrap sampling; RF = bagging + per-split feature subsampling; both support classification/regression with tree base learners.
*   **Pipeline logic**: unchanged for preprocess; **CLI** gains `TASK: clustering` path for K-Means (reports inertia, sizes).

* * *

Updated project tree (new/changed)
==================================

```
mlfactory/
├─ README.md                       # (updated)
├─ configs/
│  ├─ regression.yaml              # (updated: examples for forest)
│  ├─ classification.yaml          # (updated: examples for knn/rf)
│  └─ clustering.yaml              # (new: for kmeans)
├─ mlfactory/
│  ├─ cli.py                       # (updated: TASK=clustering)
│  ├─ core/
│  │  └─ metrics.py                # (updated: add inertia helper)
│  ├─ models/
│  │  ├─ knn_classifier.py         # (new)
│  │  ├─ knn_regressor.py          # (new)
│  │  ├─ kmeans.py                 # (new)
│  │  ├─ decision_tree.py          # (new)
│  │  ├─ bagging.py                # (new)
│  │  └─ random_forest.py          # (new)
│  └─ utils/
│     └─ sampling.py               # (new: bootstrap)
└─ tests/
   ├─ test_knn.py                  # (new)
   ├─ test_kmeans.py               # (new)
   └─ test_trees.py                # (new)
```

* * *

Files (new/changed)
-------------------

### README.md (updated)

````markdown
# mlfactory

Pluggable, from-scratch ML (NumPy/SciPy/pandas). Factory registry for **models**, **generators**, and **preprocess**.

## New algorithms
- `knn_classifier`, `knn_regressor`
- `kmeans`
- `decision_tree_classifier`, `decision_tree_regressor`
- `bagging_classifier`, `bagging_regressor`
- `random_forest_classifier`, `random_forest_regressor`

## New TASK
- `TASK: clustering` (for `kmeans`), reports inertia & cluster sizes.

## Examples
```bash
# KNN classification
python -m mlfactory.cli --cfg configs/classification.yaml

# Random Forest regression
python -m mlfactory.cli --cfg configs/regression.yaml

# K-Means clustering
python -m mlfactory.cli --cfg configs/clustering.yaml
````

````

---

### configs/classification.yaml (updated — choose a model in MODEL.name)
```yaml
SEED: 42
TASK: classification
DATA:
  source: "generator"
  target: "label"
  generator:
    name: "blobs"
    params:
      n_samples: 1200
      n_features: 6
      n_classes: 4
      cluster_std: 1.2
  test_size: 0.25
PREPROCESS:
  steps:
    - { name: "standard_scaler" }
MODEL:
  # name: "linear_classifier"
  # name: "svm_classifier"
  # name: "decision_tree_classifier"
  # name: "bagging_classifier"
  name: "random_forest_classifier"
  params:
    # For trees/forests
    n_estimators: 100
    max_depth: 12
    min_samples_split: 4
    max_features: "sqrt"   # "sqrt"|"log2"|int|float(0,1]
TRAIN:
  max_iter: 1000
  tol: 1.0e-6
LOG:
  level: "INFO"
````

### configs/regression.yaml (updated — RF/SVR/Linear)

```yaml
SEED: 42
TASK: regression
DATA:
  source: "generator"
  target: "y"
  generator:
    name: "poly_regression"
    params:
      n_samples: 2000
      n_features: 8
      poly_degree: 3
      noise: 0.4
  test_size: 0.2
PREPROCESS:
  steps:
    - { name: "standard_scaler" }
MODEL:
  # name: "linear_regression"
  # name: "svm_regressor"
  # name: "decision_tree_regressor"
  # name: "bagging_regressor"
  name: "random_forest_regressor"
  params:
    n_estimators: 200
    max_depth: 16
    min_samples_split: 4
    max_features: 0.7
TRAIN:
  max_iter: 2000
  tol: 1.0e-6
LOG:
  level: "INFO"
```

### configs/clustering.yaml (new)

```yaml
SEED: 42
TASK: clustering
DATA:
  source: "generator"
  # No target is needed for clustering; if present, it will be ignored
  generator:
    name: "blobs"
    params:
      n_samples: 1500
      n_features: 4
      n_classes: 5
      cluster_std: 1.1
PREPROCESS:
  steps:
    - { name: "standard_scaler" }
MODEL:
  name: "kmeans"
  params:
    n_clusters: 5
    n_init: 5
    max_iter: 300
    tol: 1.0e-4
LOG:
  level: "INFO"
```

* * *

### mlfactory/cli.py (updated — add TASK=clustering)

```python
from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np
import yaml
from loguru import logger

from mlfactory.core.datasets import train_test_split_df, extract_xy, maybe_build_dataframe
from mlfactory.core.metrics import (accuracy_score, f1_macro, mae, mse, r2_score, inertia_from_labels)
from mlfactory.core.registry import ModelRegistry
from mlfactory.core.trainers import set_seed
from mlfactory.preprocess.pipeline import Pipeline

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mlfactory: pluggable ML from scratch.")
    parser.add_argument("--cfg", type=str, required=True, help="YAML config path.")
    return parser.parse_args()

def _features_only(df, target_key: str | None) -> tuple[np.ndarray, List[str]]:
    # If no target or target not in df, use all numeric columns as X
    if not target_key or target_key not in df.columns:
        feats = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
        X = df[feats].to_numpy(dtype=float)
        return X, feats
    # else drop given target
    feats = [c for c in df.columns if c != target_key]
    X = df[feats].to_numpy(dtype=float)
    return X, feats

def main() -> None:
    args = parse_args()
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level=cfg.get("LOG", {}).get("level", "INFO"))

    seed = int(cfg.get("SEED", 42))
    set_seed(seed)

    task = cfg["TASK"]
    data_cfg = cfg["DATA"]
    df = maybe_build_dataframe(data_cfg, seed)

    if task == "clustering":
        # No y; ignore "target" if present
        X, feat_cols = _features_only(df, data_cfg.get("target"))
        pipe_cfg = cfg.get("PREPROCESS", {}).get("steps", [])
        if pipe_cfg:
            pipe = Pipeline(steps=pipe_cfg)
            X = pipe.fit_transform(X)
            logger.info(f"[Preprocess] Applied pipeline, shape -> {X.shape}")
        model_name = cfg["MODEL"]["name"]
        params = cfg["MODEL"].get("params", {})
        KMeans = ModelRegistry.get(model_name)
        km = KMeans(**params)
        km.fit(X)
        logger.info(f"[Clustering] inertia={km.inertia_:.6f}, centers={km.cluster_centers_.shape}, "
                    f"counts={np.bincount(km.labels_)}")
        return

    # Supervised path
    df_tr, df_te = train_test_split_df(df, test_size=float(data_cfg.get("test_size", 0.2)), seed=seed)
    X_tr, y_tr, feature_cols = extract_xy(df_tr, data_cfg["target"])
    X_te, y_te, _ = extract_xy(df_te, data_cfg["target"], feature_cols=feature_cols)

    pipe_cfg = cfg.get("PREPROCESS", {}).get("steps", [])
    if pipe_cfg:
        pipe = Pipeline(steps=pipe_cfg)
        X_tr = pipe.fit_transform(X_tr)
        X_te = pipe.transform(X_te)
        logger.info(f"[Preprocess] Applied pipeline, train shape -> {X_tr.shape}")
    else:
        logger.info("[Preprocess] No pipeline specified; using raw features.")

    model_name = cfg["MODEL"]["name"]
    params = cfg["MODEL"].get("params", {})
    ModelCls = ModelRegistry.get(model_name)
    model = ModelCls(**params)
    model.fit(X_tr, y_tr)

    if task == "regression":
        preds = model.predict(X_te)
        _mse = mse(y_te, preds)
        _mae = mae(y_te, preds)
        _r2 = r2_score(y_te, preds)
        logger.info(f"\n[Eval Regression] MSE={_mse:.6f}  MAE={_mae:.6f}  R2={_r2:.6f}\n")
    else:
        preds = model.predict(X_te)
        _acc = accuracy_score(y_te, preds)
        _f1 = f1_macro(y_te, preds)
        logger.info(f"\n[Eval Classification] ACC={_acc:.6f}  F1-macro={_f1:.6f}\n")

if __name__ == "__main__":
    main()
```

* * *

### mlfactory/core/metrics.py (updated)

```python
from __future__ import annotations
import numpy as np

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))

def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))

def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int); y_pred = np.asarray(y_pred).astype(int)
    return float(np.mean(y_true == y_pred))

def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int); y_pred = np.asarray(y_pred).astype(int)
    labels = np.unique(y_true)
    f1s = []
    for c in labels:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1s.append(2 * precision * recall / (precision + recall + 1e-12))
    return float(np.mean(f1s))

# --- Clustering helper ---
def inertia_from_labels(X: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    """Compute inertia given labels & centers (sum of squared distances)."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels, dtype=int)
    ss = 0.0
    for k in range(centers.shape[0]):
        mask = labels == k
        if not np.any(mask):
            continue
        dif = X[mask] - centers[k]
        ss += float((dif * dif).sum())
    return ss
```

* * *

### mlfactory/utils/sampling.py (new)

```python
from __future__ import annotations
import numpy as np

def bootstrap_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return bootstrap sample indices [0..n-1] with replacement."""
    return rng.integers(0, n, size=n, dtype=int)
```

* * *

### mlfactory/models/knn\_classifier.py (new)

```python
from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

@ModelRegistry.register("knn_classifier")
class KNNClassifier(BaseModel):
    """K-Nearest Neighbors (classification).

    Args:
        n_neighbors: k
        weights: 'uniform' or 'distance' (1 / (d + eps))
    """
    def __init__(self, n_neighbors: int = 5, weights: str = "uniform", eps: float = 1e-8):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.eps = float(eps)
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        self._X = np.asarray(X, dtype=float)
        self._y = np.asarray(y).astype(int).reshape(-1)
        self.classes_ = np.unique(self._y)
        return self

    def _vote(self, idx: np.ndarray, dists: np.ndarray) -> int:
        neigh_y = self._y[idx]
        if self.weights == "uniform":
            # majority vote
            counts = np.bincount(neigh_y, minlength=int(self.classes_.max()) + 1)
            return int(np.argmax(counts))
        # distance weights
        w = 1.0 / (dists + self.eps)
        # aggregate weight per label
        max_label = int(self.classes_.max())
        agg = np.zeros(max_label + 1, dtype=float)
        for lab, ww in zip(neigh_y, w):
            agg[int(lab)] += ww
        return int(np.argmax(agg))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._X is not None and self._y is not None
        Xq = np.asarray(X, dtype=float)
        # Compute pairwise distances in batches to save memory if needed
        n, m = Xq.shape[0], self._X.shape[0]
        # Simple full distance for clarity
        d2 = ((Xq[:, None, :] - self._X[None, :, :]) ** 2).sum(axis=2)
        d = np.sqrt(d2)
        idx = np.argpartition(d, self.n_neighbors, axis=1)[:, : self.n_neighbors]
        # gather distances for weighting
        row_idx = np.arange(n)[:, None]
        neigh_d = d[row_idx, idx]
        preds = np.empty(n, dtype=int)
        for i in range(n):
            preds[i] = self._vote(idx[i], neigh_d[i])
        return preds
```

### mlfactory/models/knn\_regressor.py (new)

```python
from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

@ModelRegistry.register("knn_regressor")
class KNNRegressor(BaseModel):
    """K-Nearest Neighbors (regression)."""

    def __init__(self, n_neighbors: int = 5, weights: str = "uniform", eps: float = 1e-8):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.eps = float(eps)
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNRegressor":
        self._X = np.asarray(X, dtype=float)
        self._y = np.asarray(y, dtype=float).reshape(-1)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._X is not None and self._y is not None
        Xq = np.asarray(X, dtype=float)
        d2 = ((Xq[:, None, :] - self._X[None, :, :]) ** 2).sum(axis=2)
        d = np.sqrt(d2)
        idx = np.argpartition(d, self.n_neighbors, axis=1)[:, : self.n_neighbors]
        row_idx = np.arange(Xq.shape[0])[:, None]
        neigh_d = d[row_idx, idx]
        neigh_y = self._y[idx]
        if self.weights == "uniform":
            return neigh_y.mean(axis=1)
        w = 1.0 / (neigh_d + self.eps)
        w_sum = w.sum(axis=1, keepdims=True) + 1e-12
        return (w * neigh_y).sum(axis=1) / w_sum.reshape(-1)
```

* * *

### mlfactory/models/kmeans.py (new)

```python
from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

def _euclid2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # squared distances between all pairs rows of a and centers b
    # a: (n, d), b: (k, d) -> (n, k)
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)

def _kmeans_plus_plus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=float)
    # choose first center uniformly
    idx0 = rng.integers(0, n)
    centers[0] = X[idx0]
    # choose remaining
    d2 = _euclid2(X, centers[:1]).reshape(-1)
    for i in range(1, k):
        probs = d2 / (d2.sum() + 1e-12)
        idx = rng.choice(n, p=probs)
        centers[i] = X[idx]
        d2 = np.minimum(d2, _euclid2(X, centers[i:i+1]).reshape(-1))
    return centers

@ModelRegistry.register("kmeans")
class KMeans(BaseModel):
    """K-Means clustering with k-means++ init and multiple restarts."""

    def __init__(self, n_clusters: int = 8, n_init: int = 10, max_iter: int = 300, tol: float = 1e-4, seed: int = 42):
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = int(seed)
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "KMeans":
        X = np.asarray(X, dtype=float)
        best_inertia = np.inf
        best_centers = None
        best_labels = None
        rng_master = np.random.default_rng(self.seed)
        for r in range(self.n_init):
            centers = _kmeans_plus_plus_init(X, self.n_clusters, rng_master)
            last_inertia = np.inf
            for it in range(self.max_iter):
                d2 = _euclid2(X, centers)
                labels = np.argmin(d2, axis=1)
                inertia = float(np.sum(d2[np.arange(X.shape[0]), labels]))
                # update centers
                new_centers = np.copy(centers)
                for k in range(self.n_clusters):
                    mk = labels == k
                    if np.any(mk):
                        new_centers[k] = X[mk].mean(axis=0)
                    else:
                        # re-seed an empty cluster
                        new_centers[k] = X[rng_master.integers(0, X.shape[0])]
                if abs(last_inertia - inertia) <= self.tol * (1.0 + last_inertia):
                    centers = new_centers
                    last_inertia = inertia
                    break
                centers = new_centers
                last_inertia = inertia
            if last_inertia < best_inertia:
                best_inertia = last_inertia
                best_centers = centers
                best_labels = labels
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = float(best_inertia)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.cluster_centers_ is not None
        d2 = _euclid2(np.asarray(X, dtype=float), self.cluster_centers_)
        return np.argmin(d2, axis=1)
```

* * *

### mlfactory/models/decision\_tree.py (new)

```python
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

@dataclass
class _Node:
    feature: int = -1
    threshold: float = 0.0
    left: int = -1
    right: int = -1
    # leaves
    is_leaf: bool = False
    value: float | None = None          # for regression
    class_label: int | None = None      # for classification
    class_counts: np.ndarray | None = None

def _gini(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    labels, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(1.0 - np.sum(p * p))

def _variance(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    return float(np.var(y))

def _best_split_classification(X: np.ndarray, y: np.ndarray, features: np.ndarray, min_samples_split: int) -> tuple[int, float, float]:
    """Return (feat, thr, gain)."""
    parent_imp = _gini(y)
    best_gain, best_feat, best_thr = 0.0, -1, 0.0
    n = X.shape[0]
    for f in features:
        vals = X[:, f]
        uniq = np.unique(vals)
        if uniq.size <= 1:
            continue
        thr_candidates = (uniq[:-1] + uniq[1:]) * 0.5
        for thr in thr_candidates:
            left = y[vals <= thr]
            right = y[vals > thr]
            if left.size < min_samples_split or right.size < min_samples_split:
                continue
            gain = parent_imp - (left.size / n) * _gini(left) - (right.size / n) * _gini(right)
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, int(f), float(thr)
    return best_feat, best_thr, best_gain

def _best_split_regression(X: np.ndarray, y: np.ndarray, features: np.ndarray, min_samples_split: int) -> tuple[int, float, float]:
    parent_imp = _variance(y)
    best_gain, best_feat, best_thr = 0.0, -1, 0.0
    n = X.shape[0]
    for f in features:
        vals = X[:, f]
        uniq = np.unique(vals)
        if uniq.size <= 1:
            continue
        thr_candidates = (uniq[:-1] + uniq[1:]) * 0.5
        for thr in thr_candidates:
            left = y[vals <= thr]
            right = y[vals > thr]
            if left.size < min_samples_split or right.size < min_samples_split:
                continue
            gain = parent_imp - (left.size / n) * _variance(left) - (right.size / n) * _variance(right)
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, int(f), float(thr)
    return best_feat, best_thr, best_gain

def _max_features_choice(d: int, max_features) -> int:
    if max_features is None:
        return d
    if isinstance(max_features, str):
        if max_features == "sqrt":
            return max(1, int(np.sqrt(d)))
        if max_features == "log2":
            return max(1, int(np.log2(d)))
        raise ValueError("max_features string must be 'sqrt' or 'log2'")
    if isinstance(max_features, float):
        if max_features <= 0.0 or max_features > 1.0:
            raise ValueError("float max_features must be in (0,1]")
        return max(1, int(np.ceil(d * max_features)))
    if isinstance(max_features, int):
        return max(1, min(d, max_features))
    raise ValueError("Invalid max_features")

class _BaseCART(BaseModel):
    """Shared CART implementation scaffold."""

    def __init__(self, task: str, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.task = task
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.nodes: list[_Node] = []
        self._is_classifier = (task == "classification")
        self.n_features_: int | None = None
        self.classes_: np.ndarray | None = None

    def _append_node(self, node: _Node) -> int:
        self.nodes.append(node)
        return len(self.nodes) - 1

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator) -> int:
        # stopping conditions
        if self._is_classifier:
            # pure?
            if np.unique(y).size == 1:
                counts = np.bincount(y.astype(int))
                leaf = _Node(is_leaf=True, class_label=int(np.argmax(counts)), class_counts=counts)
                return self._append_node(leaf)
        else:
            if y.size <= self.min_samples_split or (self.max_depth is not None and depth >= self.max_depth):
                leaf = _Node(is_leaf=True, value=float(np.mean(y)))
                return self._append_node(leaf)
        if self.max_depth is not None and depth >= self.max_depth:
            if self._is_classifier:
                counts = np.bincount(y.astype(int))
                leaf = _Node(is_leaf=True, class_label=int(np.argmax(counts)), class_counts=counts)
            else:
                leaf = _Node(is_leaf=True, value=float(np.mean(y)))
            return self._append_node(leaf)
        if X.shape[0] < 2 * self.min_samples_split:
            if self._is_classifier:
                counts = np.bincount(y.astype(int))
                leaf = _Node(is_leaf=True, class_label=int(np.argmax(counts)), class_counts=counts)
            else:
                leaf = _Node(is_leaf=True, value=float(np.mean(y)))
            return self._append_node(leaf)

        d = X.shape[1]
        m = _max_features_choice(d, self.max_features)
        feat_idx = rng.choice(d, size=m, replace=False)

        if self._is_classifier:
            f, thr, gain = _best_split_classification(X, y, feat_idx, self.min_samples_split)
        else:
            f, thr, gain = _best_split_regression(X, y, feat_idx, self.min_samples_split)

        if f < 0 or gain <= 0.0:
            # no good split
            if self._is_classifier:
                counts = np.bincount(y.astype(int))
                leaf = _Node(is_leaf=True, class_label=int(np.argmax(counts)), class_counts=counts)
            else:
                leaf = _Node(is_leaf=True, value=float(np.mean(y)))
            return self._append_node(leaf)

        left_mask = X[:, f] <= thr
        right_mask = ~left_mask
        node_id = self._append_node(_Node(feature=f, threshold=thr))
        left_id = self._build(X[left_mask], y[left_mask], depth + 1, rng)
        right_id = self._build(X[right_mask], y[right_mask], depth + 1, rng)
        self.nodes[node_id].left = left_id
        self.nodes[node_id].right = right_id
        return node_id

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BaseCART":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.n_features_ = X.shape[1]
        if self._is_classifier:
            y = y.astype(int)
            self.classes_ = np.unique(y)
        self.nodes.clear()
        rng = np.random.default_rng(self.seed)
        self._build(X, y, depth=0, rng=rng)
        return self

    def _predict_row(self, x: np.ndarray) -> float | int:
        idx = 0
        while True:
            node = self.nodes[idx]
            if node.is_leaf:
                return node.class_label if self._is_classifier else node.value
            idx = node.left if x[node.feature] <= node.threshold else node.right

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = [self._predict_row(row) for row in X]
        return np.array(out, dtype=int if self._is_classifier else float)

@ModelRegistry.register("decision_tree_classifier")
class DecisionTreeClassifier(_BaseCART):
    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        super().__init__(task="classification", max_depth=max_depth, min_samples_split=min_samples_split, max_features=max_features, seed=seed)

@ModelRegistry.register("decision_tree_regressor")
class DecisionTreeRegressor(_BaseCART):
    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        super().__init__(task="regression", max_depth=max_depth, min_samples_split=min_samples_split, max_features=max_features, seed=seed)
```

* * *

### mlfactory/models/bagging.py (new)

```python
from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.core.metrics import f1_macro
from mlfactory.utils.sampling import bootstrap_indices
from mlfactory.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor

@ModelRegistry.register("bagging_classifier")
class BaggingClassifier(BaseModel):
    """Bagging of decision trees (classification)."""

    def __init__(self, n_estimators: int = 100, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.estimators_: list[DecisionTreeClassifier] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingClassifier":
        X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()
        for i in range(self.n_estimators):
            idx = bootstrap_indices(n, rng)
            tree = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_split=self.min_samples_split, max_features=self.max_features, seed=rng.integers(0, 1<<31))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)  # (n, T)
        # majority vote per row
        out = np.apply_along_axis(lambda row: np.bincount(row.astype(int)).argmax(), axis=1, arr=preds)
        return out.astype(int)

@ModelRegistry.register("bagging_regressor")
class BaggingRegressor(BaseModel):
    """Bagging of decision trees (regression)."""

    def __init__(self, n_estimators: int = 100, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.estimators_: list[DecisionTreeRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingRegressor":
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()
        for _ in range(self.n_estimators):
            idx = bootstrap_indices(n, rng)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=self.min_samples_split, max_features=self.max_features, seed=rng.integers(0, 1<<31))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)  # (n, T)
        return np.mean(preds, axis=1)
```

* * *

### mlfactory/models/random\_forest.py (new)

```python
from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlfactory.utils.sampling import bootstrap_indices

def _rf_max_features_default(task: str, d: int, max_features):
    if max_features is not None:
        return max_features
    # defaults: sqrt(d) for classification, d for regression (common practice)
    return "sqrt" if task == "classification" else d

@ModelRegistry.register("random_forest_classifier")
class RandomForestClassifier(BaseModel):
    """Random Forest (classification): bagging + feature subsampling at each split."""
    def __init__(self, n_estimators: int = 100, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.estimators_: list[DecisionTreeClassifier] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int)
        d = X.shape[1]
        maxf = _rf_max_features_default("classification", d, self.max_features)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()
        for _ in range(self.n_estimators):
            idx = bootstrap_indices(n, rng)
            tree = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_split=self.min_samples_split, max_features=maxf, seed=rng.integers(0, 1<<31))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)
        out = np.apply_along_axis(lambda row: np.bincount(row.astype(int)).argmax(), axis=1, arr=preds)
        return out.astype(int)

@ModelRegistry.register("random_forest_regressor")
class RandomForestRegressor(BaseModel):
    """Random Forest (regression)."""
    def __init__(self, n_estimators: int = 100, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.estimators_: list[DecisionTreeRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressor":
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1)
        d = X.shape[1]
        maxf = _rf_max_features_default("regression", d, self.max_features)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()
        for _ in range(self.n_estimators):
            idx = bootstrap_indices(n, rng)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=self.min_samples_split, max_features=maxf, seed=rng.integers(0, 1<<31))
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)
        return np.mean(preds, axis=1)
```

* * *

Tests (new)
-----------

### tests/test\_knn.py

```python
import numpy as np
from mlfactory.core.registry import ModelRegistry

def test_knn_classifier_simple():
    X = np.array([[0,0],[0,1],[1,0],[5,5],[5,6],[6,5]], dtype=float)
    y = np.array([0,0,0,1,1,1], dtype=int)
    KNNc = ModelRegistry.get("knn_classifier")
    clf = KNNc(n_neighbors=3).fit(X, y)
    preds = clf.predict(np.array([[0.1,0.2],[5.5,5.2]]))
    assert (preds == np.array([0,1])).all()

def test_knn_regressor_simple():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    w = np.array([1.0, -2.0, 0.5])
    y = X @ w + rng.normal(0, 0.05, size=100)
    KNNr = ModelRegistry.get("knn_regressor")
    reg = KNNr(n_neighbors=5).fit(X, y)
    mse = np.mean((reg.predict(X) - y) ** 2)
    assert mse < 0.2
```

### tests/test\_kmeans.py

```python
import numpy as np
from mlfactory.core.registry import ModelRegistry

def test_kmeans_basic():
    rng = np.random.default_rng(0)
    X1 = rng.normal(loc=-2.0, scale=0.3, size=(100, 2))
    X2 = rng.normal(loc=+2.0, scale=0.3, size=(100, 2))
    X = np.vstack([X1, X2])
    KMeans = ModelRegistry.get("kmeans")
    km = KMeans(n_clusters=2, n_init=3, max_iter=100).fit(X)
    assert km.cluster_centers_.shape == (2, 2)
    assert km.labels_.shape == (200,)
    assert km.inertia_ > 0
```

### tests/test\_trees.py

```python
import numpy as np
from mlfactory.core.registry import ModelRegistry

def test_decision_tree_classifier():
    rng = np.random.default_rng(0)
    Xp = rng.normal(1.0, 0.2, size=(120, 2))
    Xn = rng.normal(-1.0, 0.2, size=(120, 2))
    X = np.vstack([Xp, Xn])
    y = np.array([1]*120 + [0]*120)
    DTc = ModelRegistry.get("decision_tree_classifier")
    clf = DTc(max_depth=5).fit(X, y)
    acc = (clf.predict(X) == y).mean()
    assert acc > 0.95

def test_random_forest_regressor():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    w = rng.normal(size=(5,))
    y = X @ w + 0.2*rng.normal(size=400)
    RFr = ModelRegistry.get("random_forest_regressor")
    reg = RFr(n_estimators=50, max_depth=8).fit(X, y)
    mse = np.mean((reg.predict(X) - y) ** 2)
    assert mse < 0.5
```

* * *

Notes
-----

*   All algorithms are **pluggable** and discoverable via the same `ModelRegistry`.
*   **Preprocess pipeline** remains unchanged and works identically with the new models (KNN benefits from scaling).
*   **K-Means** introduces `TASK: clustering` in the CLI; supervised paths are unaffected.
*   Trees are purely numeric-feature CART; you can add categorical handling later by target encoding or one-hot in the preprocess pipeline.
*   Defaults mirror common practice (`max_features="sqrt"` for RF classification, `d` for regression via our helper).

If you want, I can add:

*   `StratifiedKFold` CV utilities,
*   Feature importances for RF (mean impurity decrease),
*   Early stopping on OOB error for bagging/forests,
*   Silhouette / NMI metrics for clustering.

## Prompt:
2025-09-16 23:45:03

give me scripts for random generate data for classification and regression
and test for every algorithms

## Response:
2025-09-16 23:46:28

已思考 1m 22s

用户需要随机数据生成脚本，用于分类与回归，同时还需要测试各类算法。之前我们已经提供了许多生成器与测试。为了满足需求，可能需要创建新的 Python 脚本，例如 `gen_data_classification.py` 和 `gen_data_regression.py`。同时，确保为每个算法编写测试，包括线性模型、SVM、KNN、KMeans、决策树等。

需要为“bagging”分类器/回归器和随机森林分类器创建测试，确保覆盖所有算法，包括逻辑回归、SVM、KNN、决策树、bagging、随机森林等。此外，生成数据脚本应使用生成器生成CSV文件，并提供Bash脚本包装器以调用Python脚本。

为了符合用户需求，我需要提供一个脚本来运行所有算法的测试。可以创建一个名为 `test_all_algorithms.py` 的文件，另外提供 `scripts/run_tests.sh` 脚本来执行所有测试。测试数据将利用生成器模块，确保数据集格式符合算法测试需求。

我们可以创建以下文件：

*   `scripts/gen_data.py` 用于生成 CSV 文件，且支持不同任务（分类、回归等）。
*   `scripts/gen_classification_data.sh` 和 `scripts/gen_regression_data.sh` 作为 Bash 脚本调用 Python 脚本。

在测试文件方面，需要提供针对分类器、回归器、聚类算法（如 KMeans）等的测试，并特别注意 bagging 分类器/回归器和随机森林分类器的测试存在缺失。

完成

Great—here are the **new scripts** to randomly generate CSV data for classification & regression, plus **complete tests** that cover every algorithm in the project.

* * *

Updated tree (new/changed only)
===============================

```
mlfactory/
├─ scripts/
│  ├─ gen_data.py                    # NEW: generic CLI generator (classification/regression)
│  ├─ gen_classification_data.sh     # NEW: convenience wrapper
│  ├─ gen_regression_data.sh         # NEW: convenience wrapper
│  └─ run_tests.sh                   # NEW: run pytest
└─ tests/
   ├─ test_all_classifiers.py        # NEW: linear/logistic, SVM, KNN, DT, Bagging, RF
   ├─ test_all_regressors.py         # NEW: linear, SVR, KNN, DT, Bagging, RF
   └─ test_kmeans.py                 # (keep or replace existing) KMeans sanity
```

* * *

scripts/gen\_data.py
--------------------

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from loguru import logger

from mlfactory.generators import build_dataframe_from_generator

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate random CSV data via pluggable generators."
    )
    p.add_argument("--task", required=True, choices=["classification", "regression"],
                   help="Choose which label name to write (classification: 'label', regression: 'y').")
    p.add_argument("--generator", required=True,
                   help="Generator name: blobs | bubbles | linear_regression | poly_regression")
    p.add_argument("--params", default="{}",
                   help='JSON string of generator params, e.g. \'{"n_samples":1500,"n_features":4}\'')
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True, help="Output CSV path, e.g. ./examples/classification.csv")
    return p.parse_args()

def main() -> None:
    args = parse_args()
    try:
        params: Dict[str, Any] = json.loads(args.params) if args.params else {}
    except json.JSONDecodeError as e:
        raise SystemExit(f"Invalid --params JSON: {e}")

    target_col = "label" if args.task == "classification" else "y"
    df: pd.DataFrame = build_dataframe_from_generator(
        name=args.generator,
        params=params,
        target_col=target_col,
        seed=int(args.seed),
    )

    # Ensure directory
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"[gen_data] Wrote {df.shape} to {out_path}")

if __name__ == "__main__":
    main()
```

scripts/gen\_classification\_data.sh
------------------------------------

```bash
#!/usr/bin/env bash
set -euo pipefail
# Example: generate multi-class "blobs" dataset
python -m scripts.gen_data \
  --task classification \
  --generator blobs \
  --params '{"n_samples":1500,"n_features":6,"n_classes":4,"cluster_std":1.0}' \
  --seed 42 \
  --output ./examples/classification.csv
```

scripts/gen\_regression\_data.sh
--------------------------------

```bash
#!/usr/bin/env bash
set -euo pipefail
# Example: generate polynomial regression dataset
python -m scripts.gen_data \
  --task regression \
  --generator poly_regression \
  --params '{"n_samples":2000,"n_features":8,"poly_degree":3,"noise":0.4}' \
  --seed 42 \
  --output ./examples/regression.csv
```

scripts/run\_tests.sh
---------------------

```bash
#!/usr/bin/env bash
set -euo pipefail
pytest -q
```

* * *

tests/test\_all\_classifiers.py
-------------------------------

```python
import numpy as np
from mlfactory.core.registry import ModelRegistry

def _standardize(X):
    X = X.astype(float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd

def _make_classification_data(seed=0, n_samples=1200, n_features=6, n_classes=3, cluster_std=0.7):
    rng = np.random.default_rng(seed)
    # Build well-separated blobs (linearly friendly)
    centers = rng.uniform(-3.5, 3.5, size=(n_classes, n_features))
    counts = np.full(n_classes, n_samples // n_classes, dtype=int)
    counts[: n_samples % n_classes] += 1
    X = []
    y = []
    for c, cnt in enumerate(counts):
        Xc = rng.normal(loc=centers[c], scale=cluster_std, size=(cnt, n_features))
        X.append(Xc)
        y.append(np.full(cnt, c))
    X = np.vstack(X); y = np.concatenate(y)
    X = _standardize(X)
    # shuffle
    idx = rng.permutation(X.shape[0])
    return X[idx], y[idx]

def _split(X, y, test_ratio=0.25, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    cut = int(n * (1 - test_ratio))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]

def _acc(model_name, **params):
    X, y = _make_classification_data()
    Xtr, Xte, ytr, yte = _split(X, y)
    Cls = ModelRegistry.get(model_name)
    clf = Cls(**params).fit(Xtr, ytr)
    preds = clf.predict(Xte)
    return (preds == yte).mean()

def test_logistic_ovr():
    assert _acc("linear_classifier", l2=1.0, max_iter=500) > 0.88

def test_svm_classifier():
    assert _acc("svm_classifier", l2=0.8, epochs=12, batch_size=64) > 0.9

def test_knn_classifier():
    assert _acc("knn_classifier", n_neighbors=5, weights="distance") > 0.9

def test_decision_tree_classifier():
    assert _acc("decision_tree_classifier", max_depth=10, min_samples_split=2) > 0.95

def test_bagging_classifier():
    assert _acc("bagging_classifier", n_estimators=60, max_depth=8, min_samples_split=2) > 0.96

def test_random_forest_classifier():
    assert _acc("random_forest_classifier", n_estimators=80, max_depth=10, min_samples_split=2, max_features="sqrt") > 0.97
```

tests/test\_all\_regressors.py
------------------------------

```python
import numpy as np
from mlfactory.core.registry import ModelRegistry

def _standardize(X):
    X = X.astype(float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd

def _make_regression_data(seed=0, n_samples=1500, n_features=8, noise=0.1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    w = rng.normal(size=(n_features,))
    y = X @ w + rng.normal(scale=noise, size=n_samples)
    X = _standardize(X)
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]

def _split(X, y, test_ratio=0.25, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    cut = int(n * (1 - test_ratio))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]

def _mse(model_name, **params):
    X, y = _make_regression_data()
    Xtr, Xte, ytr, yte = _split(X, y)
    Reg = ModelRegistry.get(model_name)
    reg = Reg(**params).fit(Xtr, ytr)
    preds = reg.predict(Xte)
    return float(np.mean((preds - yte) ** 2))

def test_linear_regression():
    assert _mse("linear_regression", l2=0.0, solver="auto") < 0.05

def test_svm_regressor():
    assert _mse("svm_regressor", l2=1.0, C=1.0, epsilon=0.05, epochs=15, batch_size=64) < 0.3

def test_knn_regressor():
    assert _mse("knn_regressor", n_neighbors=7, weights="distance") < 0.2

def test_decision_tree_regressor():
    assert _mse("decision_tree_regressor", max_depth=10, min_samples_split=2) < 0.2

def test_bagging_regressor():
    assert _mse("bagging_regressor", n_estimators=60, max_depth=8, min_samples_split=2) < 0.15

def test_random_forest_regressor():
    assert _mse("random_forest_regressor", n_estimators=100, max_depth=12, min_samples_split=2, max_features=0.7) < 0.12
```

tests/test\_kmeans.py
---------------------

```python
import numpy as np
from mlfactory.core.registry import ModelRegistry

def test_kmeans_basic_convergence():
    rng = np.random.default_rng(0)
    X1 = rng.normal(loc=-2.0, scale=0.3, size=(150, 3))
    X2 = rng.normal(loc=+2.0, scale=0.3, size=(150, 3))
    X3 = rng.normal(loc=+2.0, scale=0.3, size=(150, 3))
    X3[:, 0] -= 3.5  # separate third cluster
    X = np.vstack([X1, X2, X3])
    KMeans = ModelRegistry.get("kmeans")
    km = KMeans(n_clusters=3, n_init=4, max_iter=200, tol=1e-4, seed=0).fit(X)
    assert km.cluster_centers_.shape == (3, 3)
    assert km.labels_.shape == (450,)
    assert km.inertia_ > 0
    # predicting should return 3 labels
    pred_labels = km.predict(X[:10])
    assert pred_labels.shape == (10,)
```

* * *

### How to use

*   Generate CSVs:

```bash
bash scripts/gen_classification_data.sh
bash scripts/gen_regression_data.sh
```

*   Or custom generation:

```bash
python -m scripts.gen_data \
  --task classification \
  --generator bubbles \
  --params '{"n_samples":2000,"n_features":2,"n_classes":3,"radii":[0.8,1.6,2.4],"noise":0.08}' \
  --output ./examples/classification_bubbles.csv
```

*   Run all tests:

```bash
bash scripts/run_tests.sh
```

These tests exercise **every algorithm**: Logistic (OvR), SVM (hinge), KNN, Decision Tree, Bagging, Random Forest (both tasks), and K-Means clustering.

## Prompt:
2025-09-16 23:49:54

add and update for modules:

StratifiedKFold CV utilities,

Feature importances for RF (mean impurity decrease),

Early stopping on OOB error for bagging/forests,

Silhouette / NMI metrics for clustering.

## Response:
2025-09-16 23:52:10

已思考 2m 13s

我需要实现一个`StratifiedKFold`生成器，确保每个数据集划分时，标签分布得以保留。会在 `mlfactory/core/cv.py` 中新增该功能，并提供 `stratified_kfold_split` 函数。关于特征重要性，在 `random_forest.py` 中，我们将通过每棵树的分裂积累不纯度变化来计算。但现有决策树实现中没有存储不纯度变化，在 `decision_tree.py` 中进行必要调整。

我将扩展 `_Node` 类，加入不纯度和样本数（n\_samples），或许不纯度类型可以统一，用于分类和回归。为了计算不纯度，需要根据父节点和子节点的不纯度，结合样本数量来加权。之后，我会修改 `_build` 方法来计算每个节点的不纯度降低值。

我们的当前决策树并没有存储样本数和不纯度，我计划修改 `_build` 方法，计算每个节点的样本数和不纯度，还要存储左右子节点的ID。对于叶子节点，将存储样本数和类计数。此外，我们还需要实现OOB误差早停策略，适用于Bagging和随机森林。

我们将在每次从自助采样中训练估计器后，计算OOB样本的索引，并累积其预测结果。对于分类任务，我们将统计每类的投票数；对于回归任务，我们将累积总和和计数。每隔一定步数计算OOB得分，如果没有改善，将提前停止。

我们将实现Silhouette分数和NMI（归一化互信息）用于聚类。Silhouette分数计算的是集群内部与外部的距离差，而NMI衡量预测标签与真实标签的相似度。同时，我们会修改代码处理不同配置中的`target`标签，方便计算这些聚类指标。

我们将通过计算加权的 impurity decrease 来实现特征重要性。对于每个树，我们会做OOB预测并追踪准确度，计算类标签的投票结果，并实现早停机制。最终，我们将增加必要的属性，如 `oob_score_` 以及 `feature_importances_`，并添加测试来验证这些功能的效果。

完成

Awesome—here’s a focused upgrade adding:

*   **StratifiedKFold CV utilities** (with a simple `cross_val_score`)
*   **Random-Forest feature importances** (mean impurity decrease)
*   **OOB early-stopping** for Bagging & Random Forest (classification & regression)
*   **Clustering metrics:** Silhouette & NMI (normalized mutual information)

I’m giving you the **updated tree** and then the **new/changed files, file-by-file**.

* * *

Updated project tree (new/changed only)
=======================================

```
mlfactory/
├─ README.md                                   # (updated) docs & examples
├─ configs/
│  └─ clustering.yaml                           # (updated) optional target to report NMI
├─ mlfactory/
│  ├─ cli.py                                    # (updated) prints Silhouette/NMI for clustering
│  ├─ core/
│  │  ├─ metrics.py                             # (updated) silhouette_score, nmi_score
│  │  └─ cv.py                                  # (new) StratifiedKFold + cross_val_score
│  ├─ models/
│  │  ├─ decision_tree.py                       # (updated) stores impurities; exposes importances
│  │  ├─ bagging.py                              # (updated) OOB early stop (cls/reg)
│  │  └─ random_forest.py                        # (updated) OOB early stop + RF importances
└─ tests/
   ├─ test_cv_and_importances.py                 # (new) CV utility + RF importances
   └─ test_clustering_metrics.py                 # (new) Silhouette & NMI sanity tests
```

* * *

README.md (updated)
-------------------

````markdown
# mlfactory — updates

## What’s new
- **StratifiedKFold** utilities (`mlfactory.core.cv`) and `cross_val_score(...)`.
- **Random Forest feature importances**: `model.feature_importances_` (mean impurity decrease).
- **OOB early stopping** for `bagging_*` and `random_forest_*`:
  - Params: `oob_early_stop` (bool), `oob_eval_every`, `oob_patience`, `oob_min_delta`
  - Attributes: `n_estimators_fitted_`, `oob_score_` (cls), `oob_mse_` (reg), `oob_history_`.
- **Clustering metrics** in `mlfactory.core.metrics`:
  - `silhouette_score(X, labels)`
  - `nmi_score(y_true, labels_pred)`

## CLI (clustering)
If your dataset contains a ground-truth target column, the CLI will print **Silhouette** and **NMI**:
```yaml
TASK: clustering
DATA:
  source: generator
  target: "label"     # optional; if present, NMI is reported
  generator:
    name: blobs
    params: { n_samples: 900, n_features: 4, n_classes: 3 }
````

````

---

## configs/clustering.yaml (updated)
```yaml
SEED: 42
TASK: clustering
DATA:
  source: "generator"
  target: "label"         # <- include to enable NMI reporting
  generator:
    name: "blobs"
    params:
      n_samples: 900
      n_features: 4
      n_classes: 3
      cluster_std: 1.0
PREPROCESS:
  steps:
    - { name: "standard_scaler" }
MODEL:
  name: "kmeans"
  params:
    n_clusters: 3
    n_init: 5
    max_iter: 300
    tol: 1.0e-4
LOG:
  level: "INFO"
````

* * *

mlfactory/core/cv.py (new)
--------------------------

```python
from __future__ import annotations

from typing import Callable, Generator, Iterable, List, Tuple

import numpy as np

from mlfactory.core.registry import ModelRegistry

class StratifiedKFold:
    """Simple Stratified K-Fold splitter.

    Preserves label proportions in each fold. Labels must be 1D integers or strings.

    Args:
        n_splits: number of folds (>=2)
        shuffle: shuffle within each class before splitting
        random_state: RNG seed used when shuffle=True
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int | None = 42) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def split(self, X: np.ndarray, y: np.ndarray) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        y = np.asarray(y)
        n = y.shape[0]
        rng = np.random.default_rng(self.random_state) if self.shuffle else None

        # indices for each class
        folds: List[List[int]] = [[] for _ in range(self.n_splits)]
        for cls in np.unique(y):
            cls_idx = np.flatnonzero(y == cls)
            if self.shuffle and rng is not None:
                rng.shuffle(cls_idx)
            # round-robin distribute to keep sizes balanced
            for j, idx in enumerate(cls_idx):
                folds[j % self.n_splits].append(int(idx))

        # yield folds
        all_idx = np.arange(n)
        for j in range(self.n_splits):
            val_idx = np.array(sorted(folds[j]), dtype=int)
            train_mask = np.ones(n, dtype=bool)
            train_mask[val_idx] = False
            train_idx = all_idx[train_mask]
            yield train_idx, val_idx

def cross_val_score(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
    model_params: dict | None = None,
) -> Tuple[float, List[float]]:
    """Evaluate a registered model with StratifiedKFold and return (mean, per_fold_scores)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)
    Model = ModelRegistry.get(model_name)
    scores: List[float] = []
    for tr_idx, va_idx in skf.split(X, y):
        m = Model(**(model_params or {}))
        m.fit(X[tr_idx], y[tr_idx])
        y_hat = m.predict(X[va_idx])
        scores.append(float(metric(y[va_idx], y_hat)))
    return float(np.mean(scores)), scores
```

* * *

mlfactory/core/metrics.py (updated)
-----------------------------------

```python
from __future__ import annotations

import numpy as np

# -------- regression / classification (existing) --------

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean((y_true - y_pred) ** 2))

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))

def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-12))

def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int); y_pred = np.asarray(y_pred).astype(int)
    return float(np.mean(y_true == y_pred))

def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int); y_pred = np.asarray(y_pred).astype(int)
    labels = np.unique(y_true)
    f1s = []
    for c in labels:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1s.append(2 * precision * recall / (precision + recall + 1e-12))
    return float(np.mean(f1s))

# -------- clustering helpers --------

def inertia_from_labels(X: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels, dtype=int)
    ss = 0.0
    for k in range(centers.shape[0]):
        mask = labels == k
        if not np.any(mask):
            continue
        dif = X[mask] - centers[k]
        ss += float((dif * dif).sum())
    return ss

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute Silhouette score in [−1, 1]. Naive O(n^2) implementation (Euclidean)."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n = X.shape[0]
    if n <= 1:
        return 0.0

    # pairwise distances squared -> sqrt when needed
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    D = np.sqrt(d2 + 1e-12)

    uniq = np.unique(labels)
    a = np.zeros(n, dtype=float)
    b = np.full(n, np.inf)

    for k in uniq:
        mask_k = labels == k
        not_k = ~mask_k
        if mask_k.sum() <= 1:
            a[mask_k] = 0.0
        else:
            # mean intra-cluster distance (exclude self)
            Ak = D[np.ix_(mask_k, mask_k)]
            np.fill_diagonal(Ak, np.nan)
            a[mask_k] = np.nanmean(Ak, axis=1)

        if np.any(not_k):
            # mean distance to other clusters, take min over clusters
            for kk in uniq:
                if kk == k:
                    continue
                mask_kk = labels == kk
                Bkk = D[np.ix_(mask_k, mask_kk)]
                mean_to_kk = Bkk.mean(axis=1) if Bkk.size > 0 else np.full(mask_k.sum(), np.inf)
                b[mask_k] = np.minimum(b[mask_k], mean_to_kk)

    s = (b - a) / (np.maximum(a, b) + 1e-12)
    # filter any NaNs (isolated points)
    s = s[~np.isnan(s)]
    if s.size == 0:
        return 0.0
    return float(np.mean(s))

def nmi_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized Mutual Information (NMI) using arithmetic-mean normalization:
       NMI = 2 * I(Y; Ŷ) / (H(Y) + H(Ŷ)).

    Invariant to permutation of labels.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = y_true.shape[0]
    if n == 0:
        return 0.0

    # contingency table
    classes_true = {c: i for i, c in enumerate(np.unique(y_true))}
    classes_pred = {c: j for j, c in enumerate(np.unique(y_pred))}
    C = np.zeros((len(classes_true), len(classes_pred)), dtype=float)
    for t, p in zip(y_true, y_pred):
        C[classes_true[t], classes_pred[p]] += 1.0

    P = C / np.sum(C)
    pt = P.sum(axis=1, keepdims=True)
    pp = P.sum(axis=0, keepdims=True)

    # mutual information
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.log((P + 1e-12) / (pt @ pp) + 1e-12)
        I = np.nansum(P * log_term)

    # entropies
    Ht = -np.nansum(pt * np.log(pt + 1e-12))
    Hp = -np.nansum(pp * np.log(pp + 1e-12))

    return float((2.0 * I) / (Ht + Hp + 1e-12))
```

* * *

mlfactory/models/decision\_tree.py (updated – impurity tracking & importances)
------------------------------------------------------------------------------

```python
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry

@dataclass
class _Node:
    feature: int = -1
    threshold: float = 0.0
    left: int = -1
    right: int = -1
    # leaf flags/values
    is_leaf: bool = False
    value: float | None = None          # regression
    class_label: int | None = None      # classification
    class_counts: np.ndarray | None = None
    # impurity bookkeeping
    n_node_samples: int = 0
    impurity: float = 0.0
    impurity_decrease: float = 0.0      # n_node * impurity - sum(children)

def _gini(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    labels, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(1.0 - np.sum(p * p))

def _variance(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    return float(np.var(y))

def _best_split_classification(X: np.ndarray, y: np.ndarray, features: np.ndarray, min_samples_split: int) -> tuple[int, float, float]:
    parent_imp = _gini(y)
    best_gain, best_feat, best_thr = 0.0, -1, 0.0
    n = X.shape[0]
    for f in features:
        vals = X[:, f]
        uniq = np.unique(vals)
        if uniq.size <= 1:
            continue
        thr_candidates = (uniq[:-1] + uniq[1:]) * 0.5
        for thr in thr_candidates:
            left = y[vals <= thr]
            right = y[vals > thr]
            if left.size < min_samples_split or right.size < min_samples_split:
                continue
            gain = parent_imp - (left.size / n) * _gini(left) - (right.size / n) * _gini(right)
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, int(f), float(thr)
    return best_feat, best_thr, best_gain

def _best_split_regression(X: np.ndarray, y: np.ndarray, features: np.ndarray, min_samples_split: int) -> tuple[int, float, float]:
    parent_imp = _variance(y)
    best_gain, best_feat, best_thr = 0.0, -1, 0.0
    n = X.shape[0]
    for f in features:
        vals = X[:, f]
        uniq = np.unique(vals)
        if uniq.size <= 1:
            continue
        thr_candidates = (uniq[:-1] + uniq[1:]) * 0.5
        for thr in thr_candidates:
            left = y[vals <= thr]
            right = y[vals > thr]
            if left.size < min_samples_split or right.size < min_samples_split:
                continue
            gain = parent_imp - (left.size / n) * _variance(left) - (right.size / n) * _variance(right)
            if gain > best_gain:
                best_gain, best_feat, best_thr = gain, int(f), float(thr)
    return best_feat, best_thr, best_gain

def _max_features_choice(d: int, max_features) -> int:
    if max_features is None:
        return d
    if isinstance(max_features, str):
        if max_features == "sqrt":
            return max(1, int(np.sqrt(d)))
        if max_features == "log2":
            return max(1, int(np.log2(d)))
        raise ValueError("max_features string must be 'sqrt' or 'log2'")
    if isinstance(max_features, float):
        if max_features <= 0.0 or max_features > 1.0:
            raise ValueError("float max_features must be in (0,1]")
        return max(1, int(np.ceil(d * max_features)))
    if isinstance(max_features, int):
        return max(1, min(d, max_features))
    raise ValueError("Invalid max_features")

class _BaseCART(BaseModel):
    """CART with impurity tracking for feature importances."""

    def __init__(self, task: str, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        self.task = task
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        self.nodes: list[_Node] = []
        self._is_classifier = (task == "classification")
        self.n_features_: int | None = None
        self.classes_: np.ndarray | None = None
        # importances
        self.impurity_importances_sum_: np.ndarray | None = None
        self.feature_importances_: np.ndarray | None = None

    def _append_node(self, node: _Node) -> int:
        self.nodes.append(node)
        return len(self.nodes) - 1

    def _leaf_from_y(self, y: np.ndarray) -> _Node:
        node = _Node(is_leaf=True, n_node_samples=y.size)
        if self._is_classifier:
            counts = np.bincount(y.astype(int))
            node.class_counts = counts
            node.class_label = int(np.argmax(counts)) if counts.size > 0 else 0
            node.impurity = _gini(y)
        else:
            node.value = float(np.mean(y)) if y.size > 0 else 0.0
            node.impurity = _variance(y)
        return node

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator) -> int:
        n = X.shape[0]
        # stop if depth or size small/pure
        if self._is_classifier and np.unique(y).size == 1:
            return self._append_node(self._leaf_from_y(y))
        if self.max_depth is not None and depth >= self.max_depth:
            return self._append_node(self._leaf_from_y(y))
        if n < 2 * self.min_samples_split:
            return self._append_node(self._leaf_from_y(y))

        d = X.shape[1]
        m = _max_features_choice(d, self.max_features)
        feat_idx = rng.choice(d, size=m, replace=False)

        if self._is_classifier:
            f, thr, gain = _best_split_classification(X, y, feat_idx, self.min_samples_split)
            impurity_parent = _gini(y)
        else:
            f, thr, gain = _best_split_regression(X, y, feat_idx, self.min_samples_split)
            impurity_parent = _variance(y)

        if f < 0 or gain <= 0.0:
            return self._append_node(self._leaf_from_y(y))

        left_mask = X[:, f] <= thr
        right_mask = ~left_mask
        yL, yR = y[left_mask], y[right_mask]

        # create split node with impurity bookkeeping
        node_id = self._append_node(_Node(
            feature=int(f),
            threshold=float(thr),
            n_node_samples=n,
            impurity=float(impurity_parent),
            impurity_decrease=float(n * gain),
        ))
        left_id = self._build(X[left_mask], yL, depth + 1, rng)
        right_id = self._build(X[right_mask], yR, depth + 1, rng)
        self.nodes[node_id].left = left_id
        self.nodes[node_id].right = right_id
        return node_id

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BaseCART":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.n_features_ = X.shape[1]
        if self._is_classifier:
            y = y.astype(int)
            self.classes_ = np.unique(y)
        self.nodes.clear()
        rng = np.random.default_rng(self.seed)
        self._build(X, y, depth=0, rng=rng)

        # compute feature importances
        imp = np.zeros(self.n_features_, dtype=float)
        for nd in self.nodes:
            if not nd.is_leaf and nd.feature >= 0:
                imp[nd.feature] += nd.impurity_decrease
        self.impurity_importances_sum_ = imp
        total = float(imp.sum())
        self.feature_importances_ = (imp / total) if total > 0 else imp
        return self

    def _predict_row(self, x: np.ndarray) -> float | int:
        idx = 0
        while True:
            node = self.nodes[idx]
            if node.is_leaf:
                return node.class_label if self._is_classifier else node.value
            idx = node.left if x[node.feature] <= node.threshold else node.right

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = [self._predict_row(row) for row in X]
        return np.array(out, dtype=int if self._is_classifier else float)

@ModelRegistry.register("decision_tree_classifier")
class DecisionTreeClassifier(_BaseCART):
    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        super().__init__(task="classification", max_depth=max_depth, min_samples_split=min_samples_split, max_features=max_features, seed=seed)

@ModelRegistry.register("decision_tree_regressor")
class DecisionTreeRegressor(_BaseCART):
    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2, max_features=None, seed: int = 42):
        super().__init__(task="regression", max_depth=max_depth, min_samples_split=min_samples_split, max_features=max_features, seed=seed)
```

* * *

mlfactory/models/bagging.py (updated – OOB early stopping)
----------------------------------------------------------

```python
from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.utils.sampling import bootstrap_indices
from mlfactory.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor

@ModelRegistry.register("bagging_classifier")
class BaggingClassifier(BaseModel):
    """Bagging of decision trees (classification) with optional OOB early stopping."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        max_features=None,
        seed: int = 42,
        # OOB early stopping
        oob_early_stop: bool = False,
        oob_eval_every: int = 5,
        oob_patience: int = 10,
        oob_min_delta: float = 0.0,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        # OOB
        self.oob_early_stop = bool(oob_early_stop)
        self.oob_eval_every = int(oob_eval_every)
        self.oob_patience = int(oob_patience)
        self.oob_min_delta = float(oob_min_delta)

        self.estimators_: list[DecisionTreeClassifier] = []
        self.n_estimators_fitted_: int = 0
        self.oob_score_: float | None = None
        self.oob_history_: list[tuple[int, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingClassifier":
        X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int)
        n = X.shape[0]
        k = int(np.max(y)) + 1
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()

        # OOB accumulators
        votes = np.zeros((n, k), dtype=float)

        best = -np.inf
        bad = 0

        for t in range(1, self.n_estimators + 1):
            idx = bootstrap_indices(n, rng)
            oob_mask = np.ones(n, dtype=bool)
            oob_mask[idx] = False
            oob_idx = np.flatnonzero(oob_mask)

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                seed=rng.integers(0, 1 << 31),
            )
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)

            # OOB update
            if self.oob_early_stop and oob_idx.size > 0:
                y_hat = tree.predict(X[oob_idx]).astype(int)
                votes[oob_idx, y_hat] += 1.0

                if t % self.oob_eval_every == 0:
                    seen = votes.sum(axis=1) > 0
                    if np.any(seen):
                        preds = votes[seen].argmax(axis=1)
                        score = float(np.mean(preds == y[seen]))
                        self.oob_history_.append((t, score))
                        if score > best + self.oob_min_delta:
                            best = score
                            bad = 0
                        else:
                            bad += 1
                            if bad >= self.oob_patience:
                                break

        self.n_estimators_fitted_ = len(self.estimators_)
        if self.oob_early_stop:
            seen = votes.sum(axis=1) > 0
            if np.any(seen):
                preds = votes[seen].argmax(axis=1)
                self.oob_score_ = float(np.mean(preds == y[seen]))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)  # (n, T)
        out = np.apply_along_axis(lambda row: np.bincount(row.astype(int)).argmax(), axis=1, arr=preds)
        return out.astype(int)

@ModelRegistry.register("bagging_regressor")
class BaggingRegressor(BaseModel):
    """Bagging of decision trees (regression) with optional OOB early stopping."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        max_features=None,
        seed: int = 42,
        # OOB early stopping
        oob_early_stop: bool = False,
        oob_eval_every: int = 5,
        oob_patience: int = 10,
        oob_min_delta: float = 0.0,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        # OOB
        self.oob_early_stop = bool(oob_early_stop)
        self.oob_eval_every = int(oob_eval_every)
        self.oob_patience = int(oob_patience)
        self.oob_min_delta = float(oob_min_delta)

        self.estimators_: list[DecisionTreeRegressor] = []
        self.n_estimators_fitted_: int = 0
        self.oob_mse_: float | None = None
        self.oob_history_: list[tuple[int, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingRegressor":
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()

        # OOB accumulators
        sum_pred = np.zeros(n, dtype=float)
        count = np.zeros(n, dtype=int)

        best = np.inf
        bad = 0

        for t in range(1, self.n_estimators + 1):
            idx = bootstrap_indices(n, rng)
            oob_mask = np.ones(n, dtype=bool)
            oob_mask[idx] = False
            oob_idx = np.flatnonzero(oob_mask)

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                seed=rng.integers(0, 1 << 31),
            )
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)

            if self.oob_early_stop and oob_idx.size > 0:
                y_hat = tree.predict(X[oob_idx])
                sum_pred[oob_idx] += y_hat
                count[oob_idx] += 1

                if t % self.oob_eval_every == 0:
                    seen = count > 0
                    if np.any(seen):
                        preds = sum_pred[seen] / np.maximum(count[seen], 1)
                        mse = float(np.mean((preds - y[seen]) ** 2))
                        self.oob_history_.append((t, mse))
                        if mse < (best - self.oob_min_delta):
                            best = mse
                            bad = 0
                        else:
                            bad += 1
                            if bad >= self.oob_patience:
                                break

        self.n_estimators_fitted_ = len(self.estimators_)
        if self.oob_early_stop:
            seen = count > 0
            if np.any(seen):
                preds = sum_pred[seen] / np.maximum(count[seen], 1)
                self.oob_mse_ = float(np.mean((preds - y[seen]) ** 2))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)  # (n, T)
        return np.mean(preds, axis=1)
```

* * *

mlfactory/models/random\_forest.py (updated – OOB early stopping + RF importances)
----------------------------------------------------------------------------------

```python
from __future__ import annotations
import numpy as np
from mlfactory.core.base import BaseModel
from mlfactory.core.registry import ModelRegistry
from mlfactory.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
from mlfactory.utils.sampling import bootstrap_indices

def _rf_max_features_default(task: str, d: int, max_features):
    if max_features is not None:
        return max_features
    return "sqrt" if task == "classification" else d

@ModelRegistry.register("random_forest_classifier")
class RandomForestClassifier(BaseModel):
    """Random Forest (classification) with OOB early stopping & feature importances."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        max_features=None,
        seed: int = 42,
        # OOB early stopping
        oob_early_stop: bool = False,
        oob_eval_every: int = 5,
        oob_patience: int = 10,
        oob_min_delta: float = 0.0,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        # OOB
        self.oob_early_stop = bool(oob_early_stop)
        self.oob_eval_every = int(oob_eval_every)
        self.oob_patience = int(oob_patience)
        self.oob_min_delta = float(oob_min_delta)

        self.estimators_: list[DecisionTreeClassifier] = []
        self.n_estimators_fitted_: int = 0
        self.oob_score_: float | None = None
        self.oob_history_: list[tuple[int, float]] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        X = np.asarray(X, dtype=float); y = np.asarray(y).astype(int)
        n, d = X.shape
        k = int(np.max(y)) + 1
        maxf = _rf_max_features_default("classification", d, self.max_features)
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()

        # OOB accumulators
        votes = np.zeros((n, k), dtype=float)

        # importances accumulator (unnormalized)
        imp_sum = np.zeros(d, dtype=float)

        best = -np.inf
        bad = 0

        for t in range(1, self.n_estimators + 1):
            idx = bootstrap_indices(n, rng)
            oob_mask = np.ones(n, dtype=bool); oob_mask[idx] = False
            oob_idx = np.flatnonzero(oob_mask)

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=maxf,
                seed=rng.integers(0, 1 << 31),
            )
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            if tree.impurity_importances_sum_ is not None:
                imp_sum += tree.impurity_importances_sum_

            if self.oob_early_stop and oob_idx.size > 0:
                y_hat = tree.predict(X[oob_idx]).astype(int)
                votes[oob_idx, y_hat] += 1.0
                if t % self.oob_eval_every == 0:
                    seen = votes.sum(axis=1) > 0
                    if np.any(seen):
                        preds = votes[seen].argmax(axis=1)
                        score = float(np.mean(preds == y[seen]))
                        self.oob_history_.append((t, score))
                        if score > best + self.oob_min_delta:
                            best = score; bad = 0
                        else:
                            bad += 1
                            if bad >= self.oob_patience:
                                break

        self.n_estimators_fitted_ = len(self.estimators_)
        # finalize OOB
        if self.oob_early_stop:
            seen = votes.sum(axis=1) > 0
            if np.any(seen):
                preds = votes[seen].argmax(axis=1)
                self.oob_score_ = float(np.mean(preds == y[seen]))

        # finalize importances
        total = float(imp_sum.sum())
        self.feature_importances_ = (imp_sum / total) if total > 0 else imp_sum
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)
        out = np.apply_along_axis(lambda row: np.bincount(row.astype(int)).argmax(), axis=1, arr=preds)
        return out.astype(int)

@ModelRegistry.register("random_forest_regressor")
class RandomForestRegressor(BaseModel):
    """Random Forest (regression) with OOB early stopping & feature importances."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        max_features=None,
        seed: int = 42,
        # OOB early stopping
        oob_early_stop: bool = False,
        oob_eval_every: int = 5,
        oob_patience: int = 10,
        oob_min_delta: float = 0.0,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.seed = int(seed)
        # OOB
        self.oob_early_stop = bool(oob_early_stop)
        self.oob_eval_every = int(oob_eval_every)
        self.oob_patience = int(oob_patience)
        self.oob_min_delta = float(oob_min_delta)

        self.estimators_: list[DecisionTreeRegressor] = []
        self.n_estimators_fitted_: int = 0
        self.oob_mse_: float | None = None
        self.oob_history_: list[tuple[int, float]] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressor":
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1)
        n, d = X.shape
        maxf = _rf_max_features_default("regression", d, self.max_features)
        rng = np.random.default_rng(self.seed)
        self.estimators_.clear()

        # OOB accumulators
        sum_pred = np.zeros(n, dtype=float)
        count = np.zeros(n, dtype=int)

        # importances accumulator
        imp_sum = np.zeros(d, dtype=float)

        best = np.inf
        bad = 0

        for t in range(1, self.n_estimators + 1):
            idx = bootstrap_indices(n, rng)
            oob_mask = np.ones(n, dtype=bool); oob_mask[idx] = False
            oob_idx = np.flatnonzero(oob_mask)

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=maxf,
                seed=rng.integers(0, 1 << 31),
            )
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
            if tree.impurity_importances_sum_ is not None:
                imp_sum += tree.impurity_importances_sum_

            if self.oob_early_stop and oob_idx.size > 0:
                y_hat = tree.predict(X[oob_idx])
                sum_pred[oob_idx] += y_hat
                count[oob_idx] += 1
                if t % self.oob_eval_every == 0:
                    seen = count > 0
                    if np.any(seen):
                        preds = sum_pred[seen] / np.maximum(count[seen], 1)
                        mse = float(np.mean((preds - y[seen]) ** 2))
                        self.oob_history_.append((t, mse))
                        if mse < (best - self.oob_min_delta):
                            best = mse; bad = 0
                        else:
                            bad += 1
                            if bad >= self.oob_patience:
                                break

        self.n_estimators_fitted_ = len(self.estimators_)
        if self.oob_early_stop:
            seen = count > 0
            if np.any(seen):
                preds = sum_pred[seen] / np.maximum(count[seen], 1)
                self.oob_mse_ = float(np.mean((preds - y[seen]) ** 2))

        total = float(imp_sum.sum())
        self.feature_importances_ = (imp_sum / total) if total > 0 else imp_sum
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.stack([est.predict(X) for est in self.estimators_], axis=1)
        return np.mean(preds, axis=1)
```

* * *

mlfactory/cli.py (updated – clustering metrics)
-----------------------------------------------

```python
from __future__ import annotations

import argparse
from typing import Any, Dict, List

import numpy as np
import yaml
from loguru import logger

from mlfactory.core.datasets import train_test_split_df, extract_xy, maybe_build_dataframe
from mlfactory.core.metrics import (accuracy_score, f1_macro, mae, mse, r2_score, inertia_from_labels, silhouette_score, nmi_score)
from mlfactory.core.registry import ModelRegistry
from mlfactory.core.trainers import set_seed
from mlfactory.preprocess.pipeline import Pipeline

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mlfactory: pluggable ML from scratch.")
    parser.add_argument("--cfg", type=str, required=True, help="YAML config path.")
    return parser.parse_args()

def _features_only(df, target_key: str | None) -> tuple[np.ndarray, List[str], np.ndarray | None]:
    # Return (X, features, y_true_or_None)
    y_true = None
    if target_key and target_key in df.columns:
        y_true = df[target_key].to_numpy()
        feats = [c for c in df.columns if c != target_key]
    else:
        feats = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
    X = df[feats].to_numpy(dtype=float)
    return X, feats, y_true

def main() -> None:
    args = parse_args()
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    logger.remove()
    logger.add(lambda msg: print(msg, end=""), level=cfg.get("LOG", {}).get("level", "INFO"))

    seed = int(cfg.get("SEED", 42))
    set_seed(seed)

    task = cfg["TASK"]
    data_cfg = cfg["DATA"]
    df = maybe_build_dataframe(data_cfg, seed)

    if task == "clustering":
        X, feat_cols, y_true = _features_only(df, data_cfg.get("target"))
        pipe_cfg = cfg.get("PREPROCESS", {}).get("steps", [])
        if pipe_cfg:
            pipe = Pipeline(steps=pipe_cfg)
            X = pipe.fit_transform(X)
            logger.info(f"[Preprocess] Applied pipeline, shape -> {X.shape}")

        model_name = cfg["MODEL"]["name"]
        params = cfg["MODEL"].get("params", {})
        KMeans = ModelRegistry.get(model_name)
        km = KMeans(**params).fit(X)

        s = None
        try:
            # avoid O(n^2) blowup for huge n
            if X.shape[0] > 5000:
                idx = np.random.default_rng(seed).choice(X.shape[0], size=5000, replace=False)
                s = silhouette_score(X[idx], km.labels_[idx])
            else:
                s = silhouette_score(X, km.labels_)
        except Exception as e:
            logger.warning(f"[Clustering] Silhouette failed: {e}")

        nmi = None
        if y_true is not None:
            try:
                nmi = nmi_score(y_true, km.labels_)
            except Exception as e:
                logger.warning(f"[Clustering] NMI failed: {e}")

        logger.info(
            f"[Clustering] inertia={km.inertia_:.6f}, centers={km.cluster_centers_.shape}, "
            f"counts={np.bincount(km.labels_)}"
        )
        if s is not None:
            logger.info(f"[Clustering] Silhouette={s:.4f}")
        if nmi is not None:
            logger.info(f"[Clustering] NMI={nmi:.4f}")
        return

    # ---- supervised path (unchanged) ----
    df_tr, df_te = train_test_split_df(df, test_size=float(data_cfg.get("test_size", 0.2)), seed=seed)
    X_tr, y_tr, feature_cols = extract_xy(df_tr, data_cfg["target"])
    X_te, y_te, _ = extract_xy(df_te, data_cfg["target"], feature_cols=feature_cols)

    pipe_cfg = cfg.get("PREPROCESS", {}).get("steps", [])
    if pipe_cfg:
        pipe = Pipeline(steps=pipe_cfg)
        X_tr = pipe.fit_transform(X_tr)
        X_te = pipe.transform(X_te)
        logger.info(f"[Preprocess] Applied pipeline, train shape -> {X_tr.shape}")
    else:
        logger.info("[Preprocess] No pipeline specified; using raw features.")

    model_name = cfg["MODEL"]["name"]
    params = cfg["MODEL"].get("params", {})
    ModelCls = ModelRegistry.get(model_name)
    model = ModelCls(**params)
    model.fit(X_tr, y_tr)

    if task == "regression":
        preds = model.predict(X_te)
        _mse = mse(y_te, preds)
        _mae = mae(y_te, preds)
        _r2 = r2_score(y_te, preds)
        logger.info(f"\n[Eval Regression] MSE={_mse:.6f}  MAE={_mae:.6f}  R2={_r2:.6f}\n")
    else:
        preds = model.predict(X_te)
        _acc = accuracy_score(y_te, preds)
        _f1 = f1_macro(y_te, preds)
        logger.info(f"\n
```

Network connection lost. Attempting to reconnect…



---
Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)