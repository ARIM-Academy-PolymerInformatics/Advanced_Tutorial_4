# 高分子電解質のイオン伝導度予測 ― Chemistry-Informed Machine Learning (ChemArr) 論文のXGBoostベースライン再現

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ARIM-Academy-PolymerInformatics/Advanced_Tutorial_4/blob/main/Chem_Prop_Pred_XGBoost_Baseline.ipynb)

## 概要

Bradford et al. (2023) の高分子電解質イオン伝導度予測に関する論文のXGBoostベースラインモデルを、実データで一から実装・検証するノートブック教材です。

論文の核心モデルであるChemArr（Arrhenius方程式をニューラルネットワークの出力層に組み込んだメッセージパッシングNN）はGPU環境が必須のため本環境では実行できませんが、**RDKit・scikit-learn系のみで完全に再現可能なXGBoost＋Morganフィンガープリントのベースラインモデル**を主軸として、実データで検証します。

## 対象読者

- RDKit・pandas・scikit-learnの基礎に触れたことがあり、SMILES記法や分子指紋（フィンガープリント）という言葉に馴染みがある方
- 高分子化学・電池材料の専門知識は前提としません
- 機械学習の基礎（train/test分割、交差検証、評価指標）を理解しており、決定木・勾配ブースティング（XGBoost）の概要を知っている方

## 前提知識

- Pythonの基礎文法、pandas DataFrameの操作
- RDKitでのSMILES処理・分子描画の基本
- 10分割交差検証、平均絶対誤差 (MAE)、Spearman順位相関係数の意味
- Arrhenius式 $\ln\sigma = \ln A - \frac{E_a}{RT}$ の基本的な理解（ノートブック内で解説）

## 動作環境

- Python 3.10
- RDKit
- pandas, numpy, scipy, scikit-learn, xgboost
- matplotlib, seaborn
- jupyter, nbformat, nbclient （Colab環境では自動）

### Colabでの実行

上記のColabバッジをクリックするか、以下のURLにアクセス：

```
https://colab.research.google.com/github/ARIM-Academy-PolymerInformatics/Advanced_Tutorial_4/blob/main/Chem_Prop_Pred_XGBoost_Baseline.ipynb
```

Colabで初回実行時は、セットアップセルで必要なライブラリをインストールします。

## ノートブックの構成

| 章 | タイトル | 内容 |
| --- | --- | --- |
| 0 | ヘッダー | 対象読者、前提知識、版とライセンス |
| 1 | はじめに | SPE、Arrhenius方程式、論文の概要、Table 2の比較 |
| 2 | 環境準備 | ライブラリのimport、ディレクトリ設定 |
| 3 | データセットの読み込みとEDA | `clean_train_data.csv`の統計量、イオン伝導度分布、塩の多様性 |
| 4 | SMILES前処理 | モノマー→疑似オリゴマー化（`create_long_smiles`） |
| 5 | Morganフィンガープリント特徴量化 | 高分子・塩のビットベクトル化（`add_morgan_cols`/`get_morgan_fps`） |
| 6 | train/cv/test分割 | 高分子単位でのグループ分割によるデータリーケージ防止（`make_balanced_data`） |
| 7 | XGBoostベースラインの10分割交差検証 | 10 foldでのモデル学習・評価（Table 2数値との再現） |
| 8 | Parity plot | 予測値 vs 実験値のhexbinプロット |
| 9 | おまけ：化学距離に基づく予測誤差推定 | Tanimoto距離とモデル誤差の関係 |
| 10 | ChemArr本体について | Arrhenius層の役割、メッセージパッシングNN（コード実行なし） |
| 11 | まとめ | 結果の解釈、**Spearman順位相関における論文との差異の率直な報告**、今後の課題、演習問題 |

## 本ノートブックの範囲・制限事項（重要）

### 実装済み（実行検証済み）

✅ XGBoost＋Morganフィンガープリントベースラインモデル  
✅ 高分子単位でのグループ分割による10分割交差検証  
✅ MAE・Spearman順位相関係数の計算  
✅ Parity plot・誤差vs化学距離プロット  
✅ 全36セル実データ実行、エラー0件  

### 実装されていない（または概説のみ）

❌ **ChemArr本体（Arrhenius層を組み込んだメッセージパッシングNN）**  
　　→ 著者独自の`chemarr`リポジトリ（git submodule、GPU必須、入手方法は`code/README.md`参照）に依存  
　　→ 本ノートブックでは論文の図表と結果数値のみを参照し、アーキテクチャを概説します

### 既知の差異（率直に報告）

| 項目 | 論文報告値 | 本ノートブック | 備考 |
| --- | --- | --- | --- |
| **MAE** | 1.09 ± 0.027 | 1.09 ± 0.28 | ✓ ほぼ一致 |
| **Spearman R** | 0.38 ± 0.026 | 0.60 ± 0.17 | ⚠ 明確に高い（原因未特定） |
| **Morgan FP bit数** | 256-bit（記載） | 128-bit（実装） | 実装側のハードコード値に合わせた |

Spearman相関の差異については、第11章で考えられる原因（ハイパーパラメータチューニング、bit数差、集計方法）を列挙し、演習問題として読者に投げています。

## データセット

- **メインデータ**: `code/data/clean_train_data.csv`
  - 高分子電解質イオン伝導度データ
  - 10,114件、高分子229種、塩40種
  - 出典：217件の実験論文から手動抽出（Bradford et al. 2023, SI）
  - ライセンス：CC BY 4.0（論文に準ずる）

## 使用している元コード・ライブラリ

このノートブックは、ChemPropPredリポジトリの以下を活用しています：

- `chemproppred.utils`:
  - `create_long_smiles`: モノマー→疑似オリゴマー化
  - `add_morgan_cols`/`get_morgan_fps`: Morganフィンガープリント計算
  - `calc_chem_dists`: Tanimoto距離に基づく化学距離
  - `get_error_from_dist`: 距離ベースの誤差推定（**pandas 2.x対応版をノートブック内に用意**）
  - `plot_hexbin`: hexbinプロット描画
- `chemproppred.make_balanced_train`:
  - `make_balanced_data`: 高分子単位でのtrain/cv/test分割

### バグ修正・改善

元コードの以下の課題を修正・改善しました：

1. `get_error_from_dist`内の`DataFrame.between(..., inclusive=False)`
   - → pandas 2.x非互換（`TypeError`）
   - → 修正版を`inclusive='neither'`で実装

2. 塩SMILES（`salt smiles`列）の非正準化
   - → 同じ塩が異なるSMILES表記で重複登録
   - → RDKitで正準化し直す処理を追加

3. コード中の非推奨API警告
   - → `warnings.filterwarnings('ignore')`/`RDLogger.DisableLog`で抑制（ロジック変更なし）

## 実行方法

### ローカル環境

```bash
cd /path/to/Chem-prop-pred
pip install rdkit pandas numpy scipy scikit-learn xgboost matplotlib seaborn jupyter

jupyter notebook Chem_Prop_Pred_XGBoost_Baseline.ipynb
```

### Google Colab

上記のColabバッジをクリック。セットアップセル（セル3）で依存ライブラリとこのリポジトリをgit cloneします。

## フォルダ構成

```
Chem-prop-pred/
├── README.md                                 (このファイル)
├── Chem_Prop_Pred_XGBoost_Baseline.ipynb     (教材ノートブック)
├── papers/
│   └── acscentsci.2c01123.pdf               (論文PDF)
├── code/
│   ├── chemproppred/
│   │   ├── __init__.py
│   │   ├── utils.py                         (ヘルパー関数)
│   │   ├── make_balanced_train.py           (データ分割)
│   │   ├── make_screen_data.py
│   │   └── screen_polys.py
│   ├── data/
│   │   ├── clean_train_data.csv             (学習データ)
│   │   ├── PolyInfo_8salts.csv
│   │   ├── PolymerElectrolyteData.csv
│   │   └── cross_val_data/                  (10分割CV結果)
│   ├── train_and_plot_cv_models.py          (参考：元スクリプト)
│   ├── train_pred_polyinfo.py               (参考：元スクリプト)
│   ├── README.md                            (元プロジェクトREADME)
│   └── LICENSE
└── output/
    ├── fig1_fig2_eda.png                    (図1-2：EDA)
    ├── fig3_monomer_vs_oligomer.png         (図3：SMILES前処理)
    ├── fig4_xgboost_parity_plot.png         (図4：Parity plot)
    ├── fig5_error_vs_distance.png           (図5：化学距離 vs 誤差)
    └── fig6_model_comparison.png            (図6：モデル比較)
```

## 版とライセンス

- **論文ライセンス**: CC BY 4.0（`papers/acscentsci.2c01123.pdf`）
- **元コードライセンス**: MIT（ChemPropPedリポジトリ）
- **本ノートブック**: CC BY 4.0
  - 論文の図表そのものは転載していません
  - 数値・手法の記述のみを引用
  - コードとグラフはノートブック内で新規生成したものです
  - `chemproppred`パッケージのヘルパー関数は元実装をそのまま使用し、使用箇所を明示しています

## 参考・出典

### 底本論文

Bradford, G.; Lopez, J.; Ruza, J.; Stolberg, M. A.; Osterude, R.; Johnson, J. A.; Gomez-Bombarelli, R.; Shao-Horn, Y.  
"Chemistry-Informed Machine Learning for Polymer Electrolyte Discovery"  
*ACS Central Science* **2023**, *9*, 206–216.  
DOI: [10.1021/acscentsci.2c01123](https://doi.org/10.1021/acscentsci.2c01123)

### 元コードリポジトリ

[ChemPropPred](https://github.mit.edu/gbrad/ChemPropPred)（MIT License）

## 今後の課題（演習問題も含む）

1. Morganフィンガープリントのビット数を256-bitに変更して再実験
2. XGBoostのハイパーパラメータチューニング（検証セット使用）
3. Spearman相関の「論文と本ノートブックの差異」の原因究明
4. 全foldをプールした化学距離 vs 誤差の相関分析
5. ChemArrの公開コード(`chemarr`サブモジュール)を使った実装・比較

## 質問・フィードバック

本ノートブックについてのご質問・ご指摘は、プロジェクトの担当者までお寄せください。

---

**作成日**: 2026-08-11  
**実行環境**: Python 3.10, RDKit 2026.03.5, scikit-learn 1.5.1, XGBoost 3.2.0  
**実行検証**: 全36セル実データで実行、エラー0件確認
