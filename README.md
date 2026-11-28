# a1-1 이커머스 멀티모달 데이터 분석 + RFM 고객 세분화

이커머스 상품(수치+텍스트+범주+날짜+이미지 배열) 데이터를 NumPy/Pandas만으로 전처리하고,
거래 데이터로 RFM 고객 세분화까지 수행하는 분석 파이프라인. scikit-learn, OpenCV,
Pillow, 자동 EDA 라이브러리는 사용하지 않는다.

## 개발 환경

| 항목 | 버전 |
|---|---|
| Python | 3.12 (프로젝트 최소 요구 버전: 3.12) |
| numpy | 2.5.3 |
| pandas | 3.0.6 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| jupyter | 1.1.1 |

위 라이브러리 버전은 `uv.lock`에 기록된 버전이다.

## 실행 방법

```bash
uv sync
uv run python generate_data.py                     # data/products.csv, data/transactions.csv 생성
uv run python -m unittest discover -s tests         # DataAnalyzer 핵심 로직 테스트
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/analysis_report.ipynb
```

`data/*.csv`는 `.gitignore`로 관리하며 저장소에 올리지 않는다. 재현 가능한 seed(42)로
생성되므로 `generate_data.py`만 실행하면 동일한 데이터를 다시 만들 수 있다.

## 데이터 설명

| 파일 | 건수 | 설명 |
|---|---:|---|
| `data/products.csv` | 1,200건 | 상품 마스터. 수치(price/stock_qty/rating), 범주(category/brand), 날짜(registered_date), 텍스트(product_name), 이미지 배열(image, 16x16x3 문자열 직렬화) 9개 컬럼 |
| `data/transactions.csv` | 6,000건 | 거래 로그. transaction_id/customer_id/order_date/product_id/qty/amount. RFM 계산에 사용 |

이미지는 카테고리별 평균 밝기(예: beauty 밝게, electronics 어둡게)를 중심으로 노이즈를
섞어 생성했다 — 실제 상품 이미지 톤의 차이를 흉내 내기 위함이다. `stock_qty`(4%),
`rating`(5%)에는 의도적 결측치를, `price`에는 의도적 이상치(정상가의 6~10배, 2%)를
주입해 결측치 대치와 IQR 이상치 탐지 로직을 검증할 수 있게 했다.

## 아키텍처

```mermaid
flowchart LR
    D1[data/products.csv] --> L["load_data()<br/>image 문자열 -&gt; np.array"]
    D2[data/transactions.csv] --> L
    L --> H["handle_missing_values()<br/>그룹별(category) 평균 대치"]
    H --> IMG["add_image_features()<br/>image_mean/std (벡터 연산)"]
    IMG --> TXT["add_text_features()<br/>word_count/length"]
    TXT --> OUT["detect_outliers()/clip_outliers()<br/>IQR"]
    OUT --> STAT[통계 분석 + 6종 시각화]
    L --> RFM["calculate_rfm()<br/>R/F/M 4분위 점수 + 세그먼트 규칙"]
    RFM --> SEG[VIP/Loyal/New/Churned/Regular]
```

`src/pipeline.py`의 `DataAnalyzer`는 절차 지향 스크립트가 아닌 클래스로 구성했으며,
`load_data → handle_missing_values → detect_outliers/add_*_features → calculate_rfm`
순서로 메서드를 호출한다. 자세한 실행 과정과 시각화는
[`notebooks/analysis_report.ipynb`](notebooks/analysis_report.ipynb)에 있다.

## 핵심 분석 결과

- 결측치: 재고 48건, 평점 60건 → 대치 후 0건.
- 가격 IQR: Q1=33,926.5원, Q3=204,273원, 상한=459,792.75원. 탐지 121건(10.1%). 주입한 이상치는 24건이므로 탐지 건수와 주입 건수는 구분한다.
- 거래 고객 394명, 누적 거래액 2,456,250,958원. VIP 123명의 누적 거래액 비중은 약 57.4%.
- 가격과 이미지 평균 밝기의 Pearson 상관계수 -0.566, 평점과 재고의 상관계수 0.049. 인과관계로 해석하지 않는다.
- RFM은 사분위 경계 중복 시 중간순위 기반 점수로 대체한다. Frequency의 기존 동점 순위 처리(first)는 유지한다.

## 비즈니스 인사이트 (합성 데이터 기반)

아래 결과는 실제 고객이나 상품에 대한 검증이 아니라 합성 데이터에서 관찰한 패턴이다. 특히 이미지 밝기와 카테고리의 관계는 생성 규칙에 포함되어 있다.

### 인사이트 1 — Churned 세그먼트가 가장 크고 재구매 유도 여지가 크다

(근거) 전체 394명 중 Churned가 133명(33.8%)으로 가장 큰 세그먼트이며, 평균 Recency는
420일로 다른 세그먼트(125~310일) 대비 압도적으로 오래됐다. 반면 평균 구매 빈도는
5.8회로 VIP(27.0회)의 5분의 1 수준이다.
(실행) Churned 대상 → 최근 400일 이상 미구매 고객에게 재구매 유도 쿠폰 + 카테고리
추천 이메일 발송 → 세그먼트 규모(33.8%)를 감안하면 소폭의 재활성화만으로도 전체
매출에 기여도가 크다.
(검증) 이탈 원인(가격/배송/경쟁사 이용)을 구분할 설문 또는 이탈 전후 행동 로그가
추가로 필요하다. 현재 데이터만으로는 재구매가 끊긴 원인이나 실제 이탈 여부를 확인할 수 없다.

### 인사이트 2 — VIP는 전체의 31.2%이며 1인당 매출이 압도적으로 크다

(근거) VIP 123명(31.2%)의 평균 Monetary는 11,459,546원으로, Churned(2,337,867원)의
약 4.9배다. R/F/M 평균 점수도 3.5~3.6으로 세 지표 모두 균형 있게 높다.
(실행) VIP 대상 → 전용 상담 채널 + 구매액 기준 등급 혜택(무료배송 상한 상향, 우선
입고 알림) → 고객당 누적 구매액이 높은 그룹이므로 이탈 방지가 곧 매출
방어다.
(검증) VIP 1명 이탈 시 매출 손실 규모를 시뮬레이션하려면 고객별 생애가치(LTV)
추정이 필요하며, 현재는 관측 기간(약 20개월)의 누적 매출만 알 수 있다.

### 인사이트 3 — 상품 이미지 밝기(`image_mean`)는 가격보다 카테고리를 더 잘 설명한다

(근거) `price`와 `image_mean`의 상관계수는 -0.566이지만, 이는 생성 규칙상 두 변수가 모두
`category`의 영향을 받는 간접 상관으로 해석할 수 있다 (예: electronics는 어둡고
고가, beauty는 밝고 저가). 카테고리별 평균 밝기 차이는 약 150(beauty ≈199 vs
electronics ≈60)로 가격보다 카테고리 구분에 더 직접적으로 쓸 수 있는 신호다.
(실행) 상품 등록 QA 대상 → 신규 등록 이미지의 밝기 통계가 해당 카테고리 평균에서
크게 벗어나면 카테고리 오분류/이미지 품질 이슈로 자동 플래그 → 수작업 카테고리
검수 비용 절감.
(검증) 실제 상품 이미지로 재현했을 때도 카테고리 간 밝기 격차가 유지되는지
확인이 필요하며, 조명/촬영 환경이 다른 실사 이미지에서는 노이즈가 더 클 수 있다.

## 제약 사항 준수

- OpenCV/Pillow 없이 이미지 배열을 NumPy로 직접 생성·집계했다 (`np.stack`, `mean(axis=(1,2,3))`).
- scikit-learn, NLTK, 자동 EDA 라이브러리를 사용하지 않았다.
- `DataAnalyzer`는 `load_data`, `handle_missing_values`, `detect_outliers`, `calculate_rfm`을
  포함한 클래스 기반(OOP) 구조다.

## 테스트

`tests/test_pipeline.py`가 결측치 대치, 이미지/텍스트 피처, IQR 이상치, RFM 점수·세그먼트
로직을 작은 합성 데이터로 검증한다 (`uv run python -m unittest discover -s tests`).
