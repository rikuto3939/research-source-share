# ESN / ChESN Research Code

時系列予測を対象にしたReservoir Computingに関する研究の共有用コードです。
Reservoir ComputingとはRNN（Recurrent Neural Network）の一種で、リザバーという中間層による軽量な学習が特徴のモデルです。
研究用ソースコードから共有可能な基本実装と実行例を抜粋してまとめています。

## 何をするコードか

Reservoir ComputingのモデルであるEcho State Network (ESN) と Chaotic Echo State Network (ChESN) を使い、Lorenz系などの非線形時系列データの入力層から入力し将来の値を予測します。
中間層（リザバー）で状態を更新し、出力層だけをridge回帰で学習します。

研究全体では、ESN/ChESNを基盤として、中間層（リザバー）内部のパラメータ設計、特徴量、出力層の拡張などを実装・比較しましています。
ここでは、その内の基本実装を記載しています。

## ファイル構成

```text
source/esn/ESN.py
  標準ESNの実装。
  中間層（リザバー）生成、状態更新、readout学習、時系列データ生成、誤差評価（RMSE/NRMSE）を含みます。

source/chesn/ChESN.py
  ChESNの基本実装。
  複数の内部変数xi、eta、zeta を持つ状態更新とreadoutを含みます。

examples/quick_compare.py
  ESNとChESNをLorenz 将来予測（5-step予測）で簡易比較します。

examples/make_example_plot.py
  ChESNの予測例グラフと評価指標CSVを生成します。
```

## 使用技術

- Python
- NumPy
- Matplotlib
- dataclasses
- ridge regression
- reservoir computing / Echo State Network
- nonlinear time-series prediction

## 入力データ

入力データは、コード内で生成する非線形時系列です。代表例として以下を扱えます。
基本的にはカオス系と呼ばれる予測の難しい非線形時系列を対象にしています。

- Lorenz
- Mackey-Glass
- Rossler
- Henon
- Ikeda
- Logistic map
- Tent map
- NARMA10 / NARMA20
- sine / multi-sine

共有用の実行例では `lorenz` を使い、現在の状態から5ステップ先を予測します。

## 実行方法

```bash
pip install -r requirements.txt
python examples/quick_compare.py
```

予測グラフと評価指標を作る場合:

```bash
python examples/make_example_plot.py
```

## 出力結果

`quick_compare.py` は、ESN/ChESNそれぞれの予測誤差（RMSEとNRMSE）を表示します。

```text
ESN: RMSE=0.213662, NRMSE=0.165542
ChESN: RMSE=0.000153, NRMSE=0.000143
```

`make_example_plot.py` は、以下を生成します。

```text
results/chesn_lorenz_prediction.png
results/example_metrics.csv
```

生成されるグラフ例:

![ChESN Lorenz prediction](results/chesn_lorenz_prediction.png)

評価指標の例:

```text
model,series,steps,rmse,nrmse
ChESN,lorenz,5,0.000153...,0.000143...
```

## 生成AIの利用について

使用モデル：GPT-5.5
実装方針の整理、コードのデバッグ、関連知識の確認などに補助的に活用しています。