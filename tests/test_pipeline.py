"""DataAnalyzer 핵심 로직에 대한 최소 회귀 테스트. `python -m unittest discover -s tests`로 실행."""
import ast
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from pipeline import DataAnalyzer, quartile_score


class DataAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = DataAnalyzer.__new__(DataAnalyzer)
        rng = np.random.default_rng(0)
        image = lambda: str((rng.integers(0, 255, (4, 4, 3))).tolist())
        self.analyzer.df = pd.DataFrame({
            'category': ['a', 'a', 'b', 'b', 'a'],
            'price': [10.0, np.nan, 100.0, 12.0, 8.0],
            'product_name': ['red shoe', 'blue hat box', 'x', 'daily cap set', 'ok'],
            'image': [image() for _ in range(5)],
        })
        self.analyzer.transactions = pd.DataFrame({
            'customer_id': ['c1', 'c1', 'c2', 'c3'],
            'order_date': pd.to_datetime(['2024-01-01', '2024-03-01', '2024-01-15', '2024-03-20']),
            'amount': [100.0, 200.0, 50.0, 500.0],
        })

    def test_handle_missing_values_uses_group_mean(self):
        missing_before = self.analyzer.handle_missing_values(columns=['price'])
        self.assertEqual(missing_before.loc['price', 'missing_count'], 1)
        self.assertFalse(self.analyzer.df['price'].isna().any())
        # 그룹 'a'의 평균((10+8)/2=9)으로 대치되었는지 확인
        self.assertAlmostEqual(self.analyzer.df.loc[1, 'price'], 9.0)

    def test_add_image_features_shapes(self):
        self.analyzer.df['image'] = self.analyzer.df['image'].apply(ast.literal_eval)
        self.analyzer.df['image'] = self.analyzer.df['image'].apply(lambda v: np.array(v, dtype=np.uint8))
        result = self.analyzer.add_image_features()
        self.assertIn('image_mean', result.columns)
        self.assertIn('image_std', result.columns)
        self.assertEqual(len(result), 5)

    def test_add_text_features(self):
        result = self.analyzer.add_text_features()
        self.assertEqual(result.loc[1, 'name_word_count'], 3)
        self.assertEqual(result.loc[0, 'name_length'], len('red shoe'))

    def test_detect_outliers_iqr(self):
        outliers = self.analyzer.detect_outliers('price', threshold=1.5)
        self.assertIn(100.0, outliers['price'].values)

    def test_calculate_rfm_scores_and_segments(self):
        rfm = self.analyzer.calculate_rfm(reference_date=pd.Timestamp('2024-04-01'))
        self.assertEqual(set(rfm['customer_id']), {'c1', 'c2', 'c3'})
        c1 = rfm[rfm['customer_id'] == 'c1'].iloc[0]
        self.assertEqual(c1['frequency'], 2)
        self.assertEqual(c1['monetary'], 300.0)
        self.assertTrue(set(rfm['segment']).issubset({'VIP', 'Loyal', 'New', 'Churned', 'Regular'}))

    def test_quartile_ties(self):
        values = pd.Series([10, 10, 10, 10])
        self.assertEqual(quartile_score(values).nunique(), 1)
        self.assertEqual(quartile_score(values, reverse=True).nunique(), 1)
        self.assertTrue(quartile_score(values).between(1, 4).all())

    def test_rfm_single_customer(self):
        self.analyzer.transactions = self.analyzer.transactions.iloc[:1]
        result = self.analyzer.calculate_rfm()
        self.assertEqual(len(result), 1)
        self.assertTrue(result[['r_score', 'f_score', 'm_score']].isin([1, 2, 3, 4]).all().all())


if __name__ == '__main__':
    unittest.main()
