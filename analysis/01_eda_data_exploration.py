"""
Name That LLM - EDA数据探索
日期: 2026.10.26
"""

import pandas as pd
import numpy as np
import re
from collections import Counter

# 配置路径
DATA_DIR = "../data/raw"

def load_data():
    """加载数据"""
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")
    return train, test

def basic_stats(train):
    """基础统计"""
    print('='*60)
    print('1. 基础统计')
    print('='*60)
    print(f'总样本数: {len(train)}')
    print(f'Prompt数: {train["prompt_id"].nunique()}')
    print(f'模型数: {train["model"].nunique()}')
    print(f'\n各模型样本分布:')
    print(train['model'].value_counts().sort_values())

def text_length_analysis(train):
    """文本长度分析"""
    print('\n' + '='*60)
    print('2. 文本长度分布 (按模型)')
    print('='*60)

    train['text_len'] = train['text'].str.len()
    train['word_count'] = train['text'].str.split().str.len()
    train['sent_count'] = train['text'].str.count(r'[.!?]+')

    stats = train.groupby('model').agg({
        'text_len': ['mean', 'std'],
        'word_count': ['mean', 'std'],
        'sent_count': ['mean', 'std']
    }).round(1)
    print(stats.sort_values(('text_len', 'mean')))
    return train

def punctuation_analysis(train):
    """标点符号分析"""
    print('\n' + '='*60)
    print('3. 标点符号使用特征 (按模型)')
    print('='*60)

    def count_punctuation(text):
        return {
            'commas': text.count(','),
            'semicolons': text.count(';'),
            'colons': text.count(':'),
            'dashes': text.count('-') + text.count('—'),
            'exclamations': text.count('!'),
            'questions': text.count('?'),
            'parens': text.count('(') + text.count(')'),
        }

    punct_data = train['text'].apply(count_punctuation).apply(pd.Series)
    train_punct = pd.concat([train, punct_data], axis=1)

    punct_cols = ['commas', 'semicolons', 'colons', 'dashes', 'exclamations', 'questions', 'parens']
    punct_stats = train_punct.groupby('model')[punct_cols].mean().round(2)
    print(punct_stats.sort_values('semicolons', ascending=False))
    return train_punct

def lexical_analysis(train):
    """词汇复杂度分析"""
    print('\n' + '='*60)
    print('4. 词汇复杂度特征 (按模型)')
    print('='*60)

    def lexical_features(text):
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        if len(words) == 0:
            return {'ttr': 0, 'avg_word_len': 0, 'long_word_ratio': 0}
        unique_words = set(words)
        return {
            'ttr': len(unique_words) / len(words),  # Type-Token Ratio
            'avg_word_len': np.mean([len(w) for w in words]),
            'long_word_ratio': sum(1 for w in words if len(w) > 8) / len(words)
        }

    lex_data = train['text'].apply(lexical_features).apply(pd.Series)
    train_lex = pd.concat([train, lex_data], axis=1)

    lex_stats = train_lex.groupby('model')[['ttr', 'avg_word_len', 'long_word_ratio']].mean().round(3)
    print(lex_stats.sort_values('ttr', ascending=False))
    return train_lex

def vendor_analysis(train):
    """厂商级别分析"""
    print('\n' + '='*60)
    print('5. 厂商级别聚合分析')
    print('='*60)

    def get_vendor(model):
        if 'claude' in model: return 'Anthropic'
        if 'gemini' in model: return 'Google'
        if 'gpt' in model: return 'OpenAI'
        if 'glm' in model: return 'ZAI'
        if 'kimi' in model: return 'Moonshot'
        if 'qwen' in model: return 'Qwen'
        return 'Other'

    train['vendor'] = train['model'].apply(get_vendor)
    train['text_len'] = train['text'].str.len()
    train['semicolons'] = train['text'].str.count(';')

    vendor_stats = train.groupby('vendor').agg({
        'text_len': 'mean',
        'semicolons': 'mean'
    }).round(2)
    print(vendor_stats.sort_values('text_len', ascending=False))

    print('\n厂商模型数量:')
    print(train.groupby('vendor')['model'].nunique())

def main():
    print("="*60)
    print("Name That LLM - EDA数据探索")
    print("="*60)

    train, test = load_data()

    basic_stats(train)
    train = text_length_analysis(train)
    train = punctuation_analysis(train)
    train = lexical_analysis(train)
    vendor_analysis(train)

    print("\n" + "="*60)
    print("EDA完成!")
    print("="*60)

if __name__ == "__main__":
    main()
