"""이커머스 멀티모달 데이터 분석 파이프라인. sklearn/PIL/OpenCV 없이 NumPy/Pandas만 사용한다."""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

RFM_SEGMENT_RULES = [
    # (조건 함수, 세그먼트명) — R/F/M 점수(1~4, 4가 가장 좋음) 조합으로 판정한다.
    (lambda r, f, m: r >= 3 and f >= 3 and m >= 3, 'VIP'),
    (lambda r, f, m: f >= 3 and m >= 2, 'Loyal'),
    (lambda r, f, m: r >= 3 and f <= 2, 'New'),
    (lambda r, f, m: r <= 2 and f <= 2, 'Churned'),
]
DEFAULT_SEGMENT = 'Regular'


def quartile_score(values: pd.Series, reverse: bool = False) -> pd.Series:
    """기존 사분위 점수화; 경계 중복 시 동점에 동일한 중간순위 점수를 부여한다."""
    if values.empty:
        return values.astype(int)
    labels = [4, 3, 2, 1] if reverse else [1, 2, 3, 4]
    try:
        return pd.qcut(values, 4, labels=labels).astype(int)
    except ValueError:
        scores = np.ceil(4 * (values.rank(method='average') - 0.5) / len(values)).clip(1, 4).astype(int)
        return 5 - scores if reverse else scores


class DataAnalyzer:
    """상품(products) + 거래(transactions) 데이터를 받아 전처리, 피처 엔지니어링,
    RFM 세분화를 수행하는 분석 파이프라인."""

    def __init__(self, products_path: str, transactions_path: str):
        self.products_path = products_path
        self.transactions_path = transactions_path
        self.df: pd.DataFrame | None = None
        self.transactions: pd.DataFrame | None = None

    def load_data(self) -> pd.DataFrame:
        self.df = pd.read_csv(self.products_path, parse_dates=['registered_date'])
        self.df['image'] = self.df['image'].apply(
            lambda s: np.array(ast.literal_eval(s), dtype=np.uint8)
        )
        self.transactions = pd.read_csv(self.transactions_path, parse_dates=['order_date'])
        return self.df

    def handle_missing_values(
        self, strategy: str = 'group_mean', group_col: str = 'category', columns: list[str] | None = None
    ) -> pd.DataFrame:
        """결측치를 그룹별 평균(group_mean)으로 대치한다. 처리 전 결측치 현황을 반환한다."""
        if columns is None:
            columns = [c for c in self.df.select_dtypes('number').columns]

        missing_before = self.df[columns].isna().sum().to_frame('missing_count')
        missing_before['missing_ratio'] = (missing_before['missing_count'] / len(self.df)).round(4)

        if strategy == 'group_mean':
            for col in columns:
                self.df[col] = self.df.groupby(group_col)[col].transform(
                    lambda s: s.fillna(s.mean())
                )
        elif strategy == 'mean':
            for col in columns:
                self.df[col] = self.df[col].fillna(self.df[col].mean())
        else:
            raise ValueError(f'알 수 없는 strategy: {strategy}')

        return missing_before

    def add_image_features(self) -> pd.DataFrame:
        """이미지 배열의 평균/표준편차를 반복문 없이 벡터 연산으로 계산한다."""
        images = np.stack(self.df['image'].to_numpy())  # (N, H, W, 3)
        self.df['image_mean'] = images.mean(axis=(1, 2, 3))
        self.df['image_std'] = images.std(axis=(1, 2, 3))
        return self.df

    def add_text_features(self) -> pd.DataFrame:
        """상품명에서 단어 수, 문자열 길이를 파생 변수로 추가한다 (pandas 벡터 연산)."""
        self.df['name_word_count'] = self.df['product_name'].str.split().str.len()
        self.df['name_length'] = self.df['product_name'].str.len()
        return self.df

    def detect_outliers(self, column: str, threshold: float = 1.5) -> pd.DataFrame:
        """IQR 방식으로 이상치를 탐지해 해당 행만 반환한다."""
        q1 = self.df[column].quantile(0.25)
        q3 = self.df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        return self.df[(self.df[column] < lower) | (self.df[column] > upper)]

    def clip_outliers(self, column: str, threshold: float = 1.5) -> pd.Series:
        """이상치를 IQR 경계값으로 클리핑한 새 시리즈를 반환한다 (원본은 변경하지 않음)."""
        q1 = self.df[column].quantile(0.25)
        q3 = self.df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        return self.df[column].clip(lower, upper)

    def calculate_rfm(
        self,
        customer_col: str = 'customer_id',
        date_col: str = 'order_date',
        amount_col: str = 'amount',
        reference_date: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """고객별 R/F/M을 계산하고 4분위 점수(1~4)와 세그먼트를 부여한다."""
        tx = self.transactions
        if reference_date is None:
            reference_date = tx[date_col].max() + pd.Timedelta(days=1)

        rfm = tx.groupby(customer_col).agg(
            recency=(date_col, lambda s: (reference_date - s.max()).days),
            frequency=(date_col, 'count'),
            monetary=(amount_col, 'sum'),
        )

        # Recency는 작을수록 좋으므로 점수를 반대로 매긴다 (4=최근, 1=오래됨).
        rfm['r_score'] = quartile_score(rfm['recency'], reverse=True)
        rfm['f_score'] = quartile_score(rfm['frequency'].rank(method='first'))
        rfm['m_score'] = quartile_score(rfm['monetary'])

        def assign_segment(row) -> str:
            for condition, name in RFM_SEGMENT_RULES:
                if condition(row['r_score'], row['f_score'], row['m_score']):
                    return name
            return DEFAULT_SEGMENT

        rfm['segment'] = rfm.apply(assign_segment, axis=1) if not rfm.empty else pd.Series(index=rfm.index, dtype=str)
        return rfm.reset_index()
