"""이커머스 상품/거래 합성 데이터 생성. products.csv(멀티모달), transactions.csv(RFM용)를 만든다.

금지 라이브러리(OpenCV/Pillow) 없이 이미지 데이터를 NumPy 배열로 직접 생성한다.
"""
import ast
from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_PRODUCTS = 1200
N_CUSTOMERS = 400
N_TRANSACTIONS = 6000
IMAGE_SIZE = 16  # 16x16x3 썸네일

rng = np.random.default_rng(RANDOM_STATE)

CATEGORIES = ['electronics', 'fashion', 'home', 'beauty', 'sports', 'grocery']
# 카테고리별 평균 밝기(대표 색상 톤)를 다르게 주어, 이미지 통계 피처가 카테고리와
# 상관관계를 갖도록 설계한다 (EDA에서 의미 있는 인사이트가 나오도록).
CATEGORY_BRIGHTNESS = {
    'electronics': 60,
    'fashion': 150,
    'home': 120,
    'beauty': 200,
    'sports': 90,
    'grocery': 170,
}
CATEGORY_PRICE_RANGE = {
    'electronics': (30000, 900000),
    'fashion': (9900, 150000),
    'home': (5000, 300000),
    'beauty': (3000, 80000),
    'sports': (8000, 250000),
    'grocery': (1000, 40000),
}
ADJECTIVES = ['프리미엄', '베이직', '데일리', '클래식', '스마트', '컴팩트', '프로', '미니', '슬림', '에코']
NOUNS = {
    'electronics': ['이어폰', '충전기', '키보드', '모니터', '스피커'],
    'fashion': ['티셔츠', '자켓', '스니커즈', '가방', '모자'],
    'home': ['수납함', '조명', '쿠션', '매트', '정리대'],
    'beauty': ['크림', '세럼', '립밤', '선크림', '클렌저'],
    'sports': ['요가매트', '덤벨', '런닝화', '보틀', '밴드'],
    'grocery': ['원두', '견과류', '시리얼', '과자', '차'],
}
BRANDS = ['노바', '라이트하우스', '테라', '무브먼트', '코지', '스퀘어']


def make_image(brightness: float) -> np.ndarray:
    """카테고리 평균 밝기를 중심으로 한 노이즈 낀 16x16x3 이미지를 생성한다."""
    base = np.clip(rng.normal(brightness, 25, (IMAGE_SIZE, IMAGE_SIZE, 3)), 0, 255)
    return base.astype(np.uint8)


def generate_products() -> pd.DataFrame:
    categories = rng.choice(CATEGORIES, N_PRODUCTS)
    rows = []
    reg_start = np.datetime64('2023-01-01')
    for i, category in enumerate(categories):
        low, high = CATEGORY_PRICE_RANGE[category]
        price = int(rng.uniform(low, high))
        noun = rng.choice(NOUNS[category])
        adj = rng.choice(ADJECTIVES)
        brand = rng.choice(BRANDS)
        parts = [brand, adj, noun]
        if rng.random() < 0.4:
            parts.append(f"{int(rng.integers(1, 5))}세대")
        if rng.random() < 0.3:
            parts.insert(0, rng.choice(['2024', '리미티드', '한정']))
        if rng.random() < 0.2:
            parts.append(rng.choice(['세트', 'Pro', 'S']))
        name = ' '.join(parts)
        days_offset = int(rng.integers(0, 640))
        registered_date = reg_start + np.timedelta64(days_offset, 'D')
        image = make_image(CATEGORY_BRIGHTNESS[category])
        rows.append({
            'product_id': f'P{i:05d}',
            'product_name': name,
            'category': category,
            'brand': brand,
            'price': price,
            'stock_qty': int(rng.integers(0, 500)),
            'rating': round(float(np.clip(rng.normal(4.1, 0.6), 1.0, 5.0)), 1),
            'registered_date': registered_date,
            'image': str(image.tolist()),
        })
    df = pd.DataFrame(rows)
    df['price'] = df['price'].astype(float)

    # 의도적 결측치: 카테고리별 대치 로직을 검증하기 위해 rating과 stock_qty 일부를 비운다.
    missing_idx = rng.choice(df.index, size=int(0.05 * len(df)), replace=False)
    df.loc[missing_idx, 'rating'] = np.nan
    missing_idx2 = rng.choice(df.index, size=int(0.04 * len(df)), replace=False)
    df.loc[missing_idx2, 'stock_qty'] = np.nan

    # 의도적 이상치: price에 소수의 극단값을 주입해 IQR 탐지를 검증한다.
    outlier_idx = rng.choice(df.index, size=int(0.02 * len(df)), replace=False)
    df.loc[outlier_idx, 'price'] = df.loc[outlier_idx, 'price'] * rng.uniform(6, 10, len(outlier_idx))
    df['price'] = df['price'].round(0)
    return df


def generate_transactions(products: pd.DataFrame) -> pd.DataFrame:
    customer_ids = [f'C{i:04d}' for i in range(N_CUSTOMERS)]
    # 고객별 구매 성향(빈도 가중치)을 다르게 주어 RFM 세그먼트가 자연스럽게 갈리도록 한다.
    customer_weight = rng.gamma(shape=2.0, scale=1.0, size=N_CUSTOMERS)
    customer_weight = customer_weight / customer_weight.sum()

    order_start = np.datetime64('2024-01-01')
    rows = []
    for t in range(N_TRANSACTIONS):
        customer_id = rng.choice(customer_ids, p=customer_weight)
        product = products.iloc[int(rng.integers(0, len(products)))]
        qty = int(rng.integers(1, 5))
        # 기간 초반 거래가 더 많이 나오도록 지수 분포 오프셋 사용 (Recency 분포에 변화를 줌)
        day_offset = int(rng.exponential(scale=120))
        day_offset = min(day_offset, 619)
        order_date = order_start + np.timedelta64(day_offset, 'D')
        amount = qty * float(product['price'])
        rows.append({
            'transaction_id': f'T{t:06d}',
            'customer_id': customer_id,
            'order_date': order_date,
            'product_id': product['product_id'],
            'qty': qty,
            'amount': round(amount, 0),
        })
    return pd.DataFrame(rows)


def main() -> None:
    Path('data').mkdir(parents=True, exist_ok=True)
    products = generate_products()
    products.to_csv('data/products.csv', index=False)
    transactions = generate_transactions(products)
    transactions.to_csv('data/transactions.csv', index=False)

    print(f'products.csv: {len(products)}건, {len(products.columns)}개 컬럼')
    print(f'transactions.csv: {len(transactions)}건, 고객 수: {transactions["customer_id"].nunique()}')

    # 문자열로 저장된 이미지 배열이 ast.literal_eval로 정확히 복구되는지 즉석 점검
    restored = np.array(ast.literal_eval(products.loc[0, 'image']), dtype=np.uint8)
    assert restored.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)


if __name__ == '__main__':
    main()
