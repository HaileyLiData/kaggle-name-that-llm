"""
品牌混淆分析 - 完整版
输出:
1. 按品牌排列的18类混淆矩阵
2. 6品牌混淆矩阵
3. 同品牌内部错误占比
4. 各模型召回率
5. 品牌正确时的型号识别准确率
6. 推荐最值得尝试的品牌专家
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
import os
import warnings
warnings.filterwarnings('ignore')

# 配置
DATA_DIR = "../data/raw"
OUTPUT_DIR = "../data/processed"

# 品牌映射 (按品牌分组排列)
MODEL_TO_BRAND = {
    # Claude (5)
    'claude-fable-5': 'Claude',
    'claude-opus-4-6': 'Claude',
    'claude-opus-4-8': 'Claude',
    'claude-opus-5': 'Claude',
    'claude-sonnet-5': 'Claude',
    # GPT (5)
    'gpt-5.5': 'GPT',
    'gpt-5.6-luna': 'GPT',
    'gpt-5.6-sol': 'GPT',
    'gpt-5.6-terra': 'GPT',
    'gpt-6-astra': 'GPT',
    # Gemini (4)
    'gemini-3.1-pro-preview': 'Gemini',
    'gemini-3.6-flash': 'Gemini',
    'gemini-3.7-flash': 'Gemini',
    'gemini-3.8-flash': 'Gemini',
    # GLM (2)
    'glm-5.3': 'GLM',
    'glm-5.3-flash': 'GLM',
    # Kimi (1)
    'kimi-k3': 'Kimi',
    # Qwen (1)
    'qwen3.8-max': 'Qwen',
}

# 按品牌分组的模型顺序
MODELS_BY_BRAND = [
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'glm-5.3', 'glm-5.3-flash',
    'kimi-k3',
    'qwen3.8-max',
]

BRANDS = ['Claude', 'GPT', 'Gemini', 'GLM', 'Kimi', 'Qwen']
BRAND_MODEL_COUNT = {'Claude': 5, 'GPT': 5, 'Gemini': 4, 'GLM': 2, 'Kimi': 1, 'Qwen': 1}

def load_data():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    return train

def build_pipeline():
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

def get_oof_predictions(train):
    """获取OOF预测，确保每条样本恰好获得一次折外预测"""
    X = train['text'].fillna('')
    y = train['model']
    groups = train['prompt_id']

    n_samples = len(train)
    oof_preds = np.empty(n_samples, dtype=object)
    oof_probs = np.zeros((n_samples, 18))
    predicted_mask = np.zeros(n_samples, dtype=bool)

    gkf = GroupKFold(n_splits=5)
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        print(f"Fold {fold+1}/5 (train: {len(train_idx)}, val: {len(val_idx)})...")

        # 检查没有重叠
        assert not np.any(predicted_mask[val_idx]), "验证集索引重叠!"

        pipeline = build_pipeline()
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])

        preds = pipeline.predict(X.iloc[val_idx])
        probs = pipeline.predict_proba(X.iloc[val_idx])

        oof_preds[val_idx] = preds
        oof_probs[val_idx] = probs
        predicted_mask[val_idx] = True

        score = balanced_accuracy_score(y.iloc[val_idx], preds)
        fold_scores.append(score)
        print(f"  Fold {fold+1} BA: {score:.4f}")

    # 验证每条样本都有预测
    assert np.all(predicted_mask), f"有{(~predicted_mask).sum()}条样本没有预测!"
    print(f"\n验证通过: 每条样本恰好获得1次OOF预测")
    print(f"OOF BA: {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f}")

    return oof_preds, oof_probs, pipeline.classes_

def print_18class_confusion_matrix(y_true, y_pred):
    """输出按品牌排列的18类混淆矩阵"""
    print("\n" + "="*80)
    print("1. 按品牌排列的18类混淆矩阵")
    print("="*80)

    cm = confusion_matrix(y_true, y_pred, labels=MODELS_BY_BRAND)

    # 简化模型名用于显示
    short_names = []
    for m in MODELS_BY_BRAND:
        if 'claude' in m:
            short_names.append(m.replace('claude-', 'c-'))
        elif 'gpt' in m:
            short_names.append(m.replace('gpt-', 'g-'))
        elif 'gemini' in m:
            short_names.append(m.replace('gemini-', 'gm-'))
        elif 'glm' in m:
            short_names.append(m.replace('glm-', 'gl-'))
        else:
            short_names.append(m[:8])

    # 打印矩阵 (样本数)
    print("\n样本数 (行=真实, 列=预测):")
    header = "真实\\预测"
    print(f"{header:>14}", end="")
    for name in short_names:
        print(f"{name:>9}", end="")
    print("  | Total")

    print("-"*14 + "-"*9*18 + "--------")

    current_brand = None
    for i, model in enumerate(MODELS_BY_BRAND):
        brand = MODEL_TO_BRAND[model]
        if brand != current_brand:
            if current_brand is not None:
                print("-"*14 + "-"*9*18 + "--------")
            current_brand = brand

        print(f"{short_names[i]:>14}", end="")
        for j in range(18):
            val = cm[i, j]
            if i == j:
                print(f"  [{val:>4}]", end="")  # 对角线加括号
            elif val > 0:
                print(f"{val:>9}", end="")
            else:
                print(f"{'·':>9}", end="")
        print(f"  | {cm[i].sum():>4}")

    print("-"*14 + "-"*9*18 + "--------")

def print_6brand_confusion_matrix(y_true_brand, y_pred_brand):
    """输出6品牌混淆矩阵"""
    print("\n" + "="*80)
    print("2. 6品牌混淆矩阵")
    print("="*80)

    cm = confusion_matrix(y_true_brand, y_pred_brand, labels=BRANDS)

    # 样本数
    print("\n样本数:")
    header = "真实\\预测"
    print(f"{header:>10}", end="")
    for b in BRANDS:
        print(f"{b:>8}", end="")
    print("  | Total  Recall")

    for i, brand in enumerate(BRANDS):
        print(f"{brand:>10}", end="")
        for j in range(len(BRANDS)):
            val = cm[i, j]
            if i == j:
                print(f" [{val:>4}]", end="")
            elif val > 0:
                print(f"{val:>8}", end="")
            else:
                print(f"{'·':>8}", end="")
        total = cm[i].sum()
        recall = cm[i, i] / total if total > 0 else 0
        print(f"  | {total:>4}   {recall:.1%}")

    # 归一化 (按行)
    print("\n归一化 (按真实类别):")
    header = "真实\\预测"
    print(f"{header:>10}", end="")
    for b in BRANDS:
        print(f"{b:>8}", end="")
    print()

    for i, brand in enumerate(BRANDS):
        print(f"{brand:>10}", end="")
        row_sum = cm[i].sum()
        for j in range(len(BRANDS)):
            val = cm[i, j] / row_sum if row_sum > 0 else 0
            if i == j:
                print(f" [{val:.0%}]", end="")
            elif val > 0.01:
                print(f"{val:>7.0%}", end="")
            else:
                print(f"{'·':>8}", end="")
        print()

def analyze_error_types(y_true, y_pred, y_true_brand, y_pred_brand):
    """分析错误类型"""
    print("\n" + "="*80)
    print("3. 错误类型分析")
    print("="*80)

    total = len(y_true)
    correct_18 = (y_true == y_pred).sum()
    wrong_18 = total - correct_18

    # 品牌对但版本错
    brand_correct = (y_true_brand == y_pred_brand)
    model_wrong = (y_true != y_pred)
    brand_correct_model_wrong = (brand_correct & model_wrong).sum()

    # 品牌也错
    brand_wrong = (~brand_correct).sum()

    print(f"\n总样本数: {total}")
    print(f"18类正确: {correct_18} ({correct_18/total:.1%})")
    print(f"18类错误: {wrong_18} ({wrong_18/total:.1%})")
    print(f"  ├─ 品牌对，版本错 (品牌内混淆): {brand_correct_model_wrong} ({brand_correct_model_wrong/total:.1%})")
    print(f"  └─ 品牌也错 (跨品牌混淆): {brand_wrong} ({brand_wrong/total:.1%})")

    if wrong_18 > 0:
        print(f"\n错误构成:")
        print(f"  品牌内混淆占所有错误: {brand_correct_model_wrong/wrong_18:.1%}")
        print(f"  跨品牌混淆占所有错误: {brand_wrong/wrong_18:.1%}")

    return {
        'total': total,
        'correct_18': correct_18,
        'wrong_18': wrong_18,
        'brand_correct_model_wrong': brand_correct_model_wrong,
        'brand_wrong': brand_wrong,
    }

def analyze_model_recalls(y_true, y_pred):
    """各模型召回率"""
    print("\n" + "="*80)
    print("4. 各模型召回率 (按召回率排序)")
    print("="*80)

    recalls = {}
    for model in MODELS_BY_BRAND:
        mask = (y_true == model)
        total = mask.sum()
        correct = ((y_true == model) & (y_pred == model)).sum()
        recall = correct / total if total > 0 else 0
        recalls[model] = {'recall': recall, 'correct': correct, 'total': total}

    # 按召回率排序
    sorted_models = sorted(recalls.keys(), key=lambda x: recalls[x]['recall'])

    print(f"\n{'模型':<28} {'召回率':>8} {'正确/总数':>12} {'品牌':>8}")
    print("-"*60)

    for model in sorted_models:
        r = recalls[model]
        brand = MODEL_TO_BRAND[model]
        bar = '█' * int(r['recall'] * 20)
        print(f"{model:<28} {r['recall']:>7.1%} {r['correct']:>4}/{r['total']:<4}    {brand:<8} {bar}")

    return recalls

def analyze_conditional_accuracy(y_true, y_pred, y_true_brand, y_pred_brand):
    """品牌正确时的型号识别准确率"""
    print("\n" + "="*80)
    print("5. 品牌正确时的型号识别准确率")
    print("="*80)

    results = {}

    for brand in BRANDS:
        if BRAND_MODEL_COUNT[brand] == 1:
            print(f"\n{brand}: 只有1个模型，品牌对=型号对")
            results[brand] = {'conditional_acc': 1.0, 'n_brand_correct': 0, 'n_model_correct': 0}
            continue

        # 真实是这个品牌 且 预测也是这个品牌
        brand_correct_mask = (y_true_brand == brand) & (y_pred_brand == brand)
        n_brand_correct = brand_correct_mask.sum()

        if n_brand_correct == 0:
            print(f"\n{brand}: 没有样本被正确识别为此品牌")
            results[brand] = {'conditional_acc': 0, 'n_brand_correct': 0, 'n_model_correct': 0}
            continue

        # 在品牌正确的样本中，型号也正确的比例
        model_correct_mask = brand_correct_mask & (y_true == y_pred)
        n_model_correct = model_correct_mask.sum()
        conditional_acc = n_model_correct / n_brand_correct

        results[brand] = {
            'conditional_acc': conditional_acc,
            'n_brand_correct': n_brand_correct,
            'n_model_correct': n_model_correct,
        }

        print(f"\n{brand} ({BRAND_MODEL_COUNT[brand]}个模型):")
        print(f"  品牌识别正确: {n_brand_correct} 样本")
        print(f"  型号也正确: {n_model_correct} 样本")
        print(f"  条件准确率 P(型号对|品牌对): {conditional_acc:.1%}")

        # 详细看品牌内部混淆
        brand_models = [m for m, b in MODEL_TO_BRAND.items() if b == brand]
        y_true_subset = y_true[brand_correct_mask]
        y_pred_subset = y_pred[brand_correct_mask]

        cm_within = confusion_matrix(y_true_subset, y_pred_subset, labels=brand_models)

        print(f"  品牌内混淆矩阵 (品牌已正确识别时):")
        # 简化名称
        short = [m.split('-')[-1][:10] for m in brand_models]
        print(f"    {'':>12}", end="")
        for s in short:
            print(f"{s:>10}", end="")
        print()
        for i, m in enumerate(brand_models):
            print(f"    {short[i]:>12}", end="")
            for j in range(len(brand_models)):
                val = cm_within[i, j]
                if i == j:
                    print(f"  [{val:>4}]", end="")
                elif val > 0:
                    print(f"{val:>10}", end="")
                else:
                    print(f"{'·':>10}", end="")
            print()

    return results

def recommend_expert(error_stats, recalls, conditional_results):
    """推荐最值得尝试的品牌专家"""
    print("\n" + "="*80)
    print("6. 品牌专家推荐")
    print("="*80)

    candidates = []

    for brand in ['Claude', 'GPT', 'Gemini', 'GLM']:
        if BRAND_MODEL_COUNT[brand] < 2:
            continue

        cond = conditional_results.get(brand, {})
        conditional_acc = cond.get('conditional_acc', 0)
        n_brand_correct = cond.get('n_brand_correct', 0)

        # 品牌内错误数 (品牌对但型号错)
        within_error = n_brand_correct - cond.get('n_model_correct', 0)

        # 潜在提升 = 品牌内错误数 / 18 (粗略估计对BA的贡献)
        potential_gain = within_error / 18 / error_stats['total'] if error_stats['total'] > 0 else 0

        candidates.append({
            'brand': brand,
            'n_models': BRAND_MODEL_COUNT[brand],
            'conditional_acc': conditional_acc,
            'n_brand_correct': n_brand_correct,
            'within_error': within_error,
            'potential_gain': potential_gain,
        })

    # 按潜在提升排序
    candidates.sort(key=lambda x: x['within_error'], reverse=True)

    print("\n各品牌专家潜力分析:")
    print(f"{'品牌':<10} {'模型数':>6} {'品牌对时型号准确率':>18} {'品牌内错误数':>12} {'潜在BA提升':>12}")
    print("-"*65)

    for c in candidates:
        print(f"{c['brand']:<10} {c['n_models']:>6} {c['conditional_acc']:>17.1%} {c['within_error']:>12} {c['potential_gain']:>11.2%}")

    if candidates:
        best = candidates[0]
        print(f"\n推荐: 优先尝试 {best['brand']} 专家分类器")
        print(f"  理由: 有 {best['within_error']} 个品牌内错误，条件准确率仅 {best['conditional_acc']:.1%}")
        print(f"  如果专家能完美区分，潜在BA提升约 {best['potential_gain']:.2%}")

        if best['conditional_acc'] < 0.5:
            print(f"  注意: 条件准确率很低，说明即使认对品牌，型号仍很难分，专家可能也难解决")

def main():
    print("="*80)
    print("TF-IDF OOF 品牌混淆分析")
    print("="*80)

    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 加载数据
    train = load_data()
    print(f"Train shape: {train.shape}")
    print(f"模型数: {train['model'].nunique()}")
    print(f"Prompt数: {train['prompt_id'].nunique()}")

    # 获取OOF预测
    print("\n" + "-"*40)
    print("重跑 TF-IDF 5折CV...")
    print("-"*40)
    oof_preds, oof_probs, classes = get_oof_predictions(train)

    # 保存OOF预测
    train['oof_pred'] = oof_preds
    train['true_brand'] = train['model'].map(MODEL_TO_BRAND)
    train['oof_pred_brand'] = pd.Series(oof_preds).map(MODEL_TO_BRAND).values

    output_path = f"{OUTPUT_DIR}/tfidf_oof_predictions.csv"
    train.to_csv(output_path, index=False)
    print(f"\nOOF预测已保存: {output_path}")

    # 概率也保存
    prob_df = pd.DataFrame(oof_probs, columns=classes)
    prob_df.to_csv(f"{OUTPUT_DIR}/tfidf_oof_probabilities.csv", index=False)
    print(f"OOF概率已保存: {OUTPUT_DIR}/tfidf_oof_probabilities.csv")

    # 转换为Series便于分析
    y_true = train['model']
    y_pred = pd.Series(oof_preds)
    y_true_brand = train['true_brand']
    y_pred_brand = train['oof_pred_brand']

    # 1. 18类混淆矩阵
    print_18class_confusion_matrix(y_true, y_pred)

    # 2. 6品牌混淆矩阵
    print_6brand_confusion_matrix(y_true_brand, y_pred_brand)

    # 3. 错误类型分析
    error_stats = analyze_error_types(y_true, y_pred, y_true_brand, y_pred_brand)

    # 4. 各模型召回率
    recalls = analyze_model_recalls(y_true, y_pred)

    # 5. 品牌正确时的型号识别准确率
    conditional_results = analyze_conditional_accuracy(y_true, y_pred, y_true_brand, y_pred_brand)

    # 6. 推荐专家
    recommend_expert(error_stats, recalls, conditional_results)

    # 最终总结
    ba_18 = balanced_accuracy_score(y_true, y_pred)
    ba_6 = balanced_accuracy_score(y_true_brand, y_pred_brand)

    print("\n" + "="*80)
    print("总结")
    print("="*80)
    print(f"18类 Balanced Accuracy: {ba_18:.4f}")
    print(f"6品牌 Balanced Accuracy: {ba_6:.4f}")
    print(f"品牌内混淆占所有错误: {error_stats['brand_correct_model_wrong']/error_stats['wrong_18']:.1%}")
    print(f"跨品牌混淆占所有错误: {error_stats['brand_wrong']/error_stats['wrong_18']:.1%}")

if __name__ == "__main__":
    main()
