"""
Exp01: TF-IDF + Logistic Regression Baseline
日期: 2026.10.26
CV Score: 0.2997 +/- 0.017
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

# 配置
DATA_DIR = "../../data/raw"

def load_data():
    """加载数据"""
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    return train, test

def build_pipeline():
    """构建TF-IDF + LR Pipeline"""
    pipeline = Pipeline([
        ('features', FeatureUnion([
            ('word_tfidf', TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=25000,
                sublinear_tf=True,
            )),
            ('char_tfidf', TfidfVectorizer(
                analyzer='char',
                ngram_range=(3, 5),
                max_features=35000,
                sublinear_tf=True,
            )),
        ])),
        ('clf', LogisticRegression(C=2.0, max_iter=1000)),
    ])
    return pipeline

def cross_validate(pipeline, train):
    """GroupKFold交叉验证 (按prompt_id分组)"""
    cv_scores = cross_val_score(
        pipeline,
        train['text'].fillna(''),
        train['model'],
        groups=train['prompt_id'],
        cv=GroupKFold(n_splits=5),
        scoring='balanced_accuracy',
        n_jobs=-1,
    )
    return cv_scores

def train_and_predict(pipeline, train, test):
    """训练并预测"""
    pipeline.fit(train['text'].fillna(''), train['model'])
    predictions = pipeline.predict(test['text'].fillna(''))
    return predictions

def create_submission(test, predictions, output_path):
    """创建提交文件"""
    submission = pd.DataFrame({
        'id': test['id'],
        'model': predictions,
    })
    submission.to_parquet(output_path, index=False)
    print(f'Saved submission to {output_path}')
    return submission

def main():
    print("="*60)
    print("Exp01: TF-IDF + LR Baseline")
    print("="*60)

    # 加载数据
    train, test = load_data()
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")

    # 构建pipeline
    pipeline = build_pipeline()

    # 交叉验证
    print("\n运行5-Fold GroupKFold交叉验证...")
    cv_scores = cross_validate(pipeline, train)
    print(f"CV Balanced Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"各折分数: {[round(s, 4) for s in cv_scores]}")

    # 训练和预测
    print("\n训练最终模型...")
    predictions = train_and_predict(pipeline, train, test)

    # 创建提交
    submission = create_submission(test, predictions, "submission.parquet")
    print(f"\n预测分布:\n{pd.Series(predictions).value_counts()}")

    print("\n" + "="*60)
    print("Baseline完成!")
    print("="*60)

if __name__ == "__main__":
    main()
