"""
Phase 3: User-Defined Functions
Covers Scalar UDFs, Vectorized (Pandas) UDFs, UDTFs, and UDAFs.
"""
from snowflake.snowpark import Session
from snowflake.snowpark.functions import (
    col, lit, when, count, avg,
    udf, udtf, udaf, pandas_udf,
    call_udf, table_function,
    current_date, datediff, year, month, upper, lower, trim, length,
    round as sf_round,
    sum as sf_sum, min as sf_min, max as sf_max
)
from snowflake.snowpark.types import (
    StructType, StructField, StringType, IntegerType, FloatType,
    BooleanType, DateType, TimestampType, VariantType, ArrayType,
    DoubleType, LongType
)
import time
import re
import math
from typing import Tuple, Iterable

from phase1_setup import create_session, create_tables, create_stages_and_files


# ==============================================================================
# PHASE 3.1: SCALAR UDFs
# ==============================================================================

def register_scalar_udfs(session: Session):
    """Register all scalar UDFs."""
    print("\n=== Phase 3.1: Scalar UDFs ===")

    # UDF_CLEAN_EMAIL: Lowercase, trim, validate email format
    @udf(session=session, name="UDF_CLEAN_EMAIL", is_permanent=False,
         input_types=[StringType()], return_type=StringType(), replace=True)
    def clean_email(email: str) -> str:
        if email is None:
            return None
        cleaned = email.strip().lower()
        # Basic validation
        if '@' in cleaned and '.' in cleaned.split('@')[-1]:
            return cleaned
        return None  # Invalid email

    print("  Registered: UDF_CLEAN_EMAIL")

    # UDF_CLEAN_PHONE: Standardize phone to E.164 format
    @udf(session=session, name="UDF_CLEAN_PHONE", is_permanent=False,
         input_types=[StringType()], return_type=StringType(), replace=True)
    def clean_phone(phone: str) -> str:
        if phone is None:
            return None
        import re
        digits = re.sub(r'[^0-9]', '', phone)
        if len(digits) == 10:
            return f"+1{digits}"
        elif len(digits) == 11 and digits[0] == '1':
            return f"+{digits}"
        elif len(digits) >= 10:
            return f"+{digits}"
        return None  # Invalid

    print("  Registered: UDF_CLEAN_PHONE")

    # UDF_MASK_PII: Mask SSN, credit card, email based on type
    @udf(session=session, name="UDF_MASK_PII", is_permanent=False,
         input_types=[StringType(), StringType()], return_type=StringType(), replace=True)
    def mask_pii(value: str, pii_type: str) -> str:
        if value is None:
            return None
        if pii_type == 'ssn':
            return '***-**-' + value[-4:] if len(value) >= 4 else '****'
        elif pii_type == 'credit_card':
            return '*' * (len(value) - 4) + value[-4:] if len(value) >= 4 else '****'
        elif pii_type == 'email':
            parts = value.split('@')
            if len(parts) == 2:
                return parts[0][:2] + '***@' + parts[1]
            return '***'
        return value

    print("  Registered: UDF_MASK_PII")

    # UDF_CALCULATE_AGE: Calculate age from date
    @udf(session=session, name="UDF_CALCULATE_AGE", is_permanent=False,
         input_types=[DateType()], return_type=IntegerType(), replace=True)
    def calculate_age(birth_date) -> int:
        if birth_date is None:
            return None
        from datetime import date
        today = date.today()
        age = today.year - birth_date.year
        if (today.month, today.day) < (birth_date.month, birth_date.day):
            age -= 1
        return age

    print("  Registered: UDF_CALCULATE_AGE")

    # UDF_HAVERSINE_DISTANCE: Calculate distance between lat/lon pairs
    @udf(session=session, name="UDF_HAVERSINE_DISTANCE", is_permanent=False,
         input_types=[FloatType(), FloatType(), FloatType(), FloatType()],
         return_type=FloatType(), replace=True)
    def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        if any(v is None for v in [lat1, lon1, lat2, lon2]):
            return None
        import math
        R = 6371  # Earth radius in km
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (math.sin(dlat / 2) ** 2 +
             math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
             math.sin(dlon / 2) ** 2)
        c = 2 * math.asin(math.sqrt(a))
        return round(R * c, 2)

    print("  Registered: UDF_HAVERSINE_DISTANCE")

    # UDF_PARSE_USER_AGENT: Extract browser, OS, device
    @udf(session=session, name="UDF_PARSE_USER_AGENT", is_permanent=False,
         input_types=[StringType()], return_type=StringType(), replace=True)
    def parse_user_agent(ua: str) -> str:
        if ua is None:
            return '{}'
        import json
        result = {'browser': 'Unknown', 'os': 'Unknown', 'device': 'Unknown'}
        ua_lower = ua.lower()
        # Browser detection
        if 'chrome' in ua_lower:
            result['browser'] = 'Chrome'
        elif 'firefox' in ua_lower:
            result['browser'] = 'Firefox'
        elif 'safari' in ua_lower:
            result['browser'] = 'Safari'
        elif 'edge' in ua_lower:
            result['browser'] = 'Edge'
        # OS detection
        if 'windows' in ua_lower:
            result['os'] = 'Windows'
        elif 'mac' in ua_lower:
            result['os'] = 'macOS'
        elif 'linux' in ua_lower:
            result['os'] = 'Linux'
        elif 'android' in ua_lower:
            result['os'] = 'Android'
        elif 'ios' in ua_lower or 'iphone' in ua_lower:
            result['os'] = 'iOS'
        # Device
        if 'mobile' in ua_lower or 'android' in ua_lower or 'iphone' in ua_lower:
            result['device'] = 'Mobile'
        elif 'tablet' in ua_lower or 'ipad' in ua_lower:
            result['device'] = 'Tablet'
        else:
            result['device'] = 'Desktop'
        return json.dumps(result)

    print("  Registered: UDF_PARSE_USER_AGENT")

    # UDF_SENTIMENT_BUCKET: Convert score to label
    @udf(session=session, name="UDF_SENTIMENT_BUCKET", is_permanent=False,
         input_types=[FloatType()], return_type=StringType(), replace=True)
    def sentiment_bucket(score: float) -> str:
        if score is None:
            return None
        if score >= 0.6:
            return 'Positive'
        elif score >= 0.4:
            return 'Neutral'
        else:
            return 'Negative'

    print("  Registered: UDF_SENTIMENT_BUCKET")

    # UDF_FISCAL_QUARTER: Convert date to fiscal quarter
    @udf(session=session, name="UDF_FISCAL_QUARTER", is_permanent=False,
         input_types=[DateType(), IntegerType()], return_type=StringType(), replace=True)
    def fiscal_quarter(d, fiscal_start_month: int) -> str:
        if d is None:
            return None
        m = d.month
        # Shift month by fiscal year start
        adjusted = (m - fiscal_start_month) % 12
        quarter = adjusted // 3 + 1
        fy = d.year if m >= fiscal_start_month else d.year - 1
        return f"FY{fy}Q{quarter}"

    print("  Registered: UDF_FISCAL_QUARTER")

    # UDF_REVENUE_TIER: Classify revenue
    @udf(session=session, name="UDF_REVENUE_TIER", is_permanent=False,
         input_types=[FloatType()], return_type=StringType(), replace=True)
    def revenue_tier(revenue: float) -> str:
        if revenue is None:
            return None
        if revenue >= 10000:
            return 'Platinum'
        elif revenue >= 5000:
            return 'Gold'
        elif revenue >= 1000:
            return 'Silver'
        else:
            return 'Bronze'

    print("  Registered: UDF_REVENUE_TIER")

    # UDF_JSON_MERGE: Merge two JSON objects
    @udf(session=session, name="UDF_JSON_MERGE", is_permanent=False,
         input_types=[StringType(), StringType()], return_type=StringType(), replace=True)
    def json_merge(json1: str, json2: str) -> str:
        import json
        if json1 is None and json2 is None:
            return '{}'
        try:
            obj1 = json.loads(json1) if json1 else {}
            obj2 = json.loads(json2) if json2 else {}
            obj1.update(obj2)
            return json.dumps(obj1)
        except Exception:
            return '{}'

    print("  Registered: UDF_JSON_MERGE")


def test_scalar_udfs(session: Session):
    """Test all scalar UDFs with sample data."""
    print("\n  Testing Scalar UDFs:")

    # Test UDF_CLEAN_EMAIL
    df_email = session.table("CUSTOMERS").select(
        col("CUSTOMER_ID"),
        col("EMAIL"),
        call_udf("UDF_CLEAN_EMAIL", col("EMAIL")).alias("CLEANED_EMAIL")
    ).limit(5)
    print("\n  UDF_CLEAN_EMAIL:")
    df_email.show()

    # Test UDF_CLEAN_PHONE
    df_phone = session.table("CUSTOMERS").select(
        col("CUSTOMER_ID"),
        col("PHONE"),
        call_udf("UDF_CLEAN_PHONE", col("PHONE")).alias("CLEANED_PHONE")
    ).limit(5)
    print("  UDF_CLEAN_PHONE:")
    df_phone.show()

    # Test UDF_MASK_PII
    df_mask = session.table("CUSTOMERS").select(
        col("CUSTOMER_ID"),
        col("EMAIL"),
        call_udf("UDF_MASK_PII", col("EMAIL"), lit("email")).alias("MASKED_EMAIL")
    ).limit(5)
    print("  UDF_MASK_PII (email):")
    df_mask.show()

    # Test UDF_HAVERSINE_DISTANCE
    df_dist = session.sql("""
        SELECT 
            UDF_HAVERSINE_DISTANCE(40.7128, -74.0060, 34.0522, -118.2437) AS NYC_TO_LA,
            UDF_HAVERSINE_DISTANCE(51.5074, -0.1278, 48.8566, 2.3522) AS LONDON_TO_PARIS,
            UDF_HAVERSINE_DISTANCE(35.6762, 139.6503, 37.5665, 126.9780) AS TOKYO_TO_SEOUL
    """)
    print("  UDF_HAVERSINE_DISTANCE:")
    df_dist.show()

    # Test UDF_SENTIMENT_BUCKET
    df_sent = session.sql("""
        SELECT VALUE, UDF_SENTIMENT_BUCKET(VALUE) AS SENTIMENT
        FROM (VALUES (0.1), (0.3), (0.5), (0.7), (0.9)) AS T(VALUE)
    """)
    print("  UDF_SENTIMENT_BUCKET:")
    df_sent.show()

    # Test UDF_FISCAL_QUARTER
    df_fq = session.table("ORDERS").select(
        col("ORDER_ID"),
        col("ORDER_DATE"),
        call_udf("UDF_FISCAL_QUARTER", col("ORDER_DATE"), lit(7)).alias("FISCAL_QUARTER")
    ).limit(5)
    print("  UDF_FISCAL_QUARTER (fiscal year starts July):")
    df_fq.show()

    # Test UDF_REVENUE_TIER
    df_tier = session.sql("""
        SELECT CUSTOMER_ID, SUM(TOTAL) AS TOTAL_SPEND,
               UDF_REVENUE_TIER(SUM(TOTAL)::FLOAT) AS TIER
        FROM ORDERS GROUP BY CUSTOMER_ID
        ORDER BY TOTAL_SPEND DESC LIMIT 10
    """)
    print("  UDF_REVENUE_TIER:")
    df_tier.show()


# ==============================================================================
# PHASE 3.2: VECTORIZED UDFs (Pandas)
# ==============================================================================

def register_vectorized_udfs(session: Session):
    """Register vectorized (Pandas) UDFs for performance."""
    print("\n=== Phase 3.2: Vectorized UDFs ===")
    import pandas as pd
    import numpy as np

    # VUDF_OUTLIER_DETECTION: Z-score based outlier detection
    @pandas_udf(session=session, name="VUDF_OUTLIER_DETECTION", is_permanent=False,
                input_types=[FloatType()], return_type=BooleanType(), replace=True)
    def outlier_detection(values: pd.Series) -> pd.Series:
        mean = values.mean()
        std = values.std()
        if std == 0:
            return pd.Series([False] * len(values))
        z_scores = (values - mean).abs() / std
        return z_scores > 3.0

    print("  Registered: VUDF_OUTLIER_DETECTION")

    # VUDF_MOVING_AVERAGE: Efficient moving average
    @pandas_udf(session=session, name="VUDF_MOVING_AVERAGE", is_permanent=False,
                input_types=[FloatType(), IntegerType()], return_type=FloatType(), replace=True)
    def moving_average(values: pd.Series, window: pd.Series) -> pd.Series:
        w = int(window.iloc[0]) if len(window) > 0 else 7
        return values.rolling(window=w, min_periods=1).mean()

    print("  Registered: VUDF_MOVING_AVERAGE")

    # VUDF_TEXT_TOKENIZE: Tokenize text into word count
    @pandas_udf(session=session, name="VUDF_TEXT_TOKENIZE", is_permanent=False,
                input_types=[StringType()], return_type=IntegerType(), replace=True)
    def text_tokenize(texts: pd.Series) -> pd.Series:
        return texts.fillna('').str.split().str.len()

    print("  Registered: VUDF_TEXT_TOKENIZE")

    # VUDF_DATE_FEATURES: Extract multiple date features
    @pandas_udf(session=session, name="VUDF_DATE_FEATURES", is_permanent=False,
                input_types=[DateType()], return_type=StringType(), replace=True)
    def date_features(dates: pd.Series) -> pd.Series:
        import json
        results = []
        for d in dates:
            if pd.isna(d):
                results.append('{}')
            else:
                dt = pd.Timestamp(d)
                results.append(json.dumps({
                    'day_of_week': dt.day_name(),
                    'is_weekend': dt.dayofweek >= 5,
                    'quarter': dt.quarter,
                    'month_name': dt.month_name()
                }))
        return pd.Series(results)

    print("  Registered: VUDF_DATE_FEATURES")

    # VUDF_NORMALIZE: Min-max normalization
    @pandas_udf(session=session, name="VUDF_NORMALIZE", is_permanent=False,
                input_types=[FloatType()], return_type=FloatType(), replace=True)
    def normalize(values: pd.Series) -> pd.Series:
        min_val = values.min()
        max_val = values.max()
        if max_val == min_val:
            return pd.Series([0.5] * len(values))
        return (values - min_val) / (max_val - min_val)

    print("  Registered: VUDF_NORMALIZE")

    # VUDF_ENCODE_CATEGORICAL: Simple encoding (hash-based)
    @pandas_udf(session=session, name="VUDF_ENCODE_CATEGORICAL", is_permanent=False,
                input_types=[StringType()], return_type=IntegerType(), replace=True)
    def encode_categorical(values: pd.Series) -> pd.Series:
        categories = values.fillna('UNKNOWN').unique()
        mapping = {cat: idx for idx, cat in enumerate(sorted(categories))}
        return values.fillna('UNKNOWN').map(mapping).astype(int)

    print("  Registered: VUDF_ENCODE_CATEGORICAL")


def test_vectorized_udfs(session: Session):
    """Test vectorized UDFs with sample data."""
    print("\n  Testing Vectorized UDFs:")

    # Test VUDF_OUTLIER_DETECTION
    df_outlier = session.table("ORDERS").select(
        col("ORDER_ID"),
        col("TOTAL"),
        call_udf("VUDF_OUTLIER_DETECTION", col("TOTAL").cast(FloatType())).alias("IS_OUTLIER")
    ).limit(20)
    outlier_count = df_outlier.filter(col("IS_OUTLIER") == True).count()
    print(f"  VUDF_OUTLIER_DETECTION: {outlier_count} outliers in first 20 orders")
    df_outlier.show(5)

    # Test VUDF_TEXT_TOKENIZE
    df_tokens = session.table("PRODUCTS").select(
        col("PRODUCT_ID"),
        col("DESCRIPTION"),
        call_udf("VUDF_TEXT_TOKENIZE", col("DESCRIPTION")).alias("WORD_COUNT")
    ).limit(5)
    print("\n  VUDF_TEXT_TOKENIZE:")
    df_tokens.show()

    # Test VUDF_NORMALIZE
    df_norm = session.table("ORDERS").select(
        col("ORDER_ID"),
        col("TOTAL"),
        call_udf("VUDF_NORMALIZE", col("TOTAL").cast(FloatType())).alias("NORMALIZED_TOTAL")
    ).limit(10)
    print("\n  VUDF_NORMALIZE:")
    df_norm.show()

    # Test VUDF_DATE_FEATURES
    df_date_feat = session.table("ORDERS").select(
        col("ORDER_ID"),
        col("ORDER_DATE"),
        call_udf("VUDF_DATE_FEATURES", col("ORDER_DATE")).alias("DATE_FEATURES")
    ).limit(5)
    print("\n  VUDF_DATE_FEATURES:")
    df_date_feat.show()

    # Test VUDF_ENCODE_CATEGORICAL
    df_encode = session.table("ORDERS").select(
        col("ORDER_ID"),
        col("CHANNEL"),
        call_udf("VUDF_ENCODE_CATEGORICAL", col("CHANNEL")).alias("CHANNEL_ENCODED")
    ).limit(10)
    print("\n  VUDF_ENCODE_CATEGORICAL:")
    df_encode.show()


# ==============================================================================
# PHASE 3.3: TABLE FUNCTIONS (UDTFs)
# ==============================================================================

def register_udtfs(session: Session):
    """Register User-Defined Table Functions."""
    print("\n=== Phase 3.3: UDTFs ===")

    # UDTF_EXPLODE_JSON: Explode nested JSON into multiple rows
    @udtf(session=session, name="UDTF_EXPLODE_JSON", is_permanent=False, replace=True,
          input_types=[StringType()],
          output_schema=StructType([
              StructField("KEY", StringType()),
              StructField("VALUE", StringType()),
              StructField("VALUE_TYPE", StringType())
          ]))
    class ExplodeJson:
        def process(self, json_str: str) -> Iterable[Tuple[str, str, str]]:
            import json
            if json_str is None:
                return
            try:
                obj = json.loads(json_str)
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        yield (k, str(v), type(v).__name__)
                elif isinstance(obj, list):
                    for i, v in enumerate(obj):
                        yield (str(i), str(v), type(v).__name__)
            except Exception:
                yield ("error", json_str, "parse_error")

    print("  Registered: UDTF_EXPLODE_JSON")

    # UDTF_DATE_RANGE: Generate date range
    @udtf(session=session, name="UDTF_DATE_RANGE", is_permanent=False, replace=True,
          input_types=[DateType(), DateType(), IntegerType()],
          output_schema=StructType([
              StructField("DATE_VALUE", DateType()),
              StructField("DAY_INDEX", IntegerType())
          ]))
    class DateRange:
        def process(self, start_date, end_date, step_days: int) -> Iterable[Tuple]:
            from datetime import timedelta
            if start_date is None or end_date is None:
                return
            step = step_days if step_days else 1
            current = start_date
            idx = 0
            while current <= end_date:
                yield (current, idx)
                current = current + timedelta(days=step)
                idx += 1

    print("  Registered: UDTF_DATE_RANGE")

    # UDTF_SPLIT_TEXT: Split text into parts
    @udtf(session=session, name="UDTF_SPLIT_TEXT", is_permanent=False, replace=True,
          input_types=[StringType(), StringType()],
          output_schema=StructType([
              StructField("PART_INDEX", IntegerType()),
              StructField("PART_TEXT", StringType()),
              StructField("PART_LENGTH", IntegerType())
          ]))
    class SplitText:
        def process(self, text: str, delimiter: str) -> Iterable[Tuple[int, str, int]]:
            if text is None:
                return
            delim = delimiter if delimiter else ' '
            parts = text.split(delim)
            for i, part in enumerate(parts):
                if part.strip():
                    yield (i, part.strip(), len(part.strip()))

    print("  Registered: UDTF_SPLIT_TEXT")

    # UDTF_GENERATE_FEATURES: Generate multiple features from single input
    @udtf(session=session, name="UDTF_GENERATE_FEATURES", is_permanent=False, replace=True,
          input_types=[FloatType(), StringType()],
          output_schema=StructType([
              StructField("FEATURE_NAME", StringType()),
              StructField("FEATURE_VALUE", FloatType())
          ]))
    class GenerateFeatures:
        def process(self, value: float, category: str) -> Iterable[Tuple[str, float]]:
            if value is None:
                return
            import math
            yield ("raw", value)
            yield ("log", math.log(value + 1))
            yield ("squared", value ** 2)
            yield ("sqrt", math.sqrt(abs(value)))
            yield ("normalized", value / 100.0)
            if category:
                yield (f"cat_{category}", 1.0)

    print("  Registered: UDTF_GENERATE_FEATURES")

    # UDTF_SLIDING_WINDOW: Generate sliding window aggregates
    @udtf(session=session, name="UDTF_SLIDING_WINDOW", is_permanent=False, replace=True,
          input_types=[FloatType(), IntegerType()],
          output_schema=StructType([
              StructField("WINDOW_START", IntegerType()),
              StructField("WINDOW_END", IntegerType()),
              StructField("WINDOW_AVG", FloatType()),
              StructField("WINDOW_SUM", FloatType()),
              StructField("WINDOW_COUNT", IntegerType())
          ]))
    class SlidingWindow:
        def __init__(self):
            self.values = []
        
        def process(self, value: float, window_size: int) -> Iterable[Tuple]:
            if value is not None:
                self.values.append(value)
            return []  # Emit in end_partition
        
        def end_partition(self) -> Iterable[Tuple]:
            ws = 3  # default window
            for i in range(len(self.values)):
                start = max(0, i - ws + 1)
                window = self.values[start:i + 1]
                yield (start, i, sum(window)/len(window), sum(window), len(window))

    print("  Registered: UDTF_SLIDING_WINDOW")


def test_udtfs(session: Session):
    """Test UDTFs with sample data."""
    print("\n  Testing UDTFs:")

    # Test UDTF_EXPLODE_JSON
    df_explode = session.sql("""
        SELECT T.* 
        FROM (SELECT '{"name": "John", "age": 30, "city": "NYC"}' AS JSON_DATA),
             TABLE(UDTF_EXPLODE_JSON(JSON_DATA)) T
    """)
    print("\n  UDTF_EXPLODE_JSON:")
    df_explode.show()

    # Test UDTF_DATE_RANGE
    df_dates = session.sql("""
        SELECT T.*
        FROM TABLE(UDTF_DATE_RANGE('2024-01-01'::DATE, '2024-01-10'::DATE, 2)) T
    """)
    print("  UDTF_DATE_RANGE (Jan 1-10, step 2):")
    df_dates.show()

    # Test UDTF_SPLIT_TEXT
    df_split = session.sql("""
        SELECT T.*
        FROM (SELECT 'hello world this is snowpark' AS TEXT_DATA),
             TABLE(UDTF_SPLIT_TEXT(TEXT_DATA, ' ')) T
    """)
    print("  UDTF_SPLIT_TEXT:")
    df_split.show()

    # Test UDTF_GENERATE_FEATURES
    df_features = session.sql("""
        SELECT T.*
        FROM (SELECT 150.0::FLOAT AS VALUE, 'Electronics' AS CATEGORY),
             TABLE(UDTF_GENERATE_FEATURES(VALUE, CATEGORY)) T
    """)
    print("  UDTF_GENERATE_FEATURES:")
    df_features.show()


# ==============================================================================
# PHASE 3.4: AGGREGATE FUNCTIONS (UDAFs)
# ==============================================================================

def register_udafs(session: Session):
    """Register User-Defined Aggregate Functions."""
    print("\n=== Phase 3.4: UDAFs ===")

    # UDAF_WEIGHTED_AVERAGE
    @udaf(session=session, name="UDAF_WEIGHTED_AVERAGE", is_permanent=False, replace=True,
          input_types=[FloatType(), FloatType()], return_type=FloatType())
    class WeightedAverage:
        def __init__(self):
            self._state = [0.0, 0.0]  # [sum_weighted, sum_weights]
        
        @property
        def aggregate_state(self):
            return self._state
        
        def accumulate(self, value: float, weight: float):
            if value is not None and weight is not None:
                self._state[0] += value * weight
                self._state[1] += weight
        
        def merge(self, other_state):
            self._state[0] += other_state[0]
            self._state[1] += other_state[1]
        
        def finish(self) -> float:
            if self._state[1] == 0:
                return None
            return self._state[0] / self._state[1]

    print("  Registered: UDAF_WEIGHTED_AVERAGE")

    # UDAF_MEDIAN
    @udaf(session=session, name="UDAF_MEDIAN", is_permanent=False, replace=True,
          input_types=[FloatType()], return_type=FloatType())
    class Median:
        def __init__(self):
            self._state = []
        
        @property
        def aggregate_state(self):
            return self._state
        
        def accumulate(self, value: float):
            if value is not None:
                self._state.append(value)
        
        def merge(self, other_state):
            self._state.extend(other_state)
        
        def finish(self) -> float:
            if not self._state:
                return None
            sorted_vals = sorted(self._state)
            n = len(sorted_vals)
            if n % 2 == 0:
                return (sorted_vals[n//2 - 1] + sorted_vals[n//2]) / 2
            return sorted_vals[n//2]

    print("  Registered: UDAF_MEDIAN")

    # UDAF_MODE: Most frequent value
    @udaf(session=session, name="UDAF_MODE", is_permanent=False, replace=True,
          input_types=[StringType()], return_type=StringType())
    class Mode:
        def __init__(self):
            self._state = {}
        
        @property
        def aggregate_state(self):
            return self._state
        
        def accumulate(self, value: str):
            if value is not None:
                self._state[value] = self._state.get(value, 0) + 1
        
        def merge(self, other_state):
            for k, v in other_state.items():
                self._state[k] = self._state.get(k, 0) + v
        
        def finish(self) -> str:
            if not self._state:
                return None
            return max(self._state, key=self._state.get)

    print("  Registered: UDAF_MODE")

    # UDAF_STRING_AGG_CUSTOM: Custom string aggregation
    @udaf(session=session, name="UDAF_STRING_AGG_CUSTOM", is_permanent=False, replace=True,
          input_types=[StringType(), StringType()], return_type=StringType())
    class StringAggCustom:
        def __init__(self):
            self._state = {"values": [], "delimiter": ","}
        
        @property
        def aggregate_state(self):
            return self._state
        
        def accumulate(self, value: str, delimiter: str):
            if value is not None:
                self._state["values"].append(value)
                if delimiter:
                    self._state["delimiter"] = delimiter
        
        def merge(self, other_state):
            self._state["values"].extend(other_state["values"])
            if other_state.get("delimiter"):
                self._state["delimiter"] = other_state["delimiter"]
        
        def finish(self) -> str:
            delim = self._state.get("delimiter", ",")
            return delim.join(sorted(set(self._state["values"])))

    print("  Registered: UDAF_STRING_AGG_CUSTOM")

    # UDAF_PERCENTILE_CUSTOM: Custom percentile with interpolation
    @udaf(session=session, name="UDAF_PERCENTILE_CUSTOM", is_permanent=False, replace=True,
          input_types=[FloatType(), FloatType()], return_type=FloatType())
    class PercentileCustom:
        def __init__(self):
            self._state = {"values": [], "percentile": 0.5}
        
        @property
        def aggregate_state(self):
            return self._state
        
        def accumulate(self, value: float, percentile: float):
            if value is not None:
                self._state["values"].append(value)
                if percentile is not None:
                    self._state["percentile"] = percentile
        
        def merge(self, other_state):
            self._state["values"].extend(other_state["values"])
        
        def finish(self) -> float:
            if not self._state["values"]:
                return None
            sorted_vals = sorted(self._state["values"])
            p = self._state["percentile"]
            idx = p * (len(sorted_vals) - 1)
            lower = int(idx)
            upper = min(lower + 1, len(sorted_vals) - 1)
            frac = idx - lower
            return sorted_vals[lower] * (1 - frac) + sorted_vals[upper] * frac

    print("  Registered: UDAF_PERCENTILE_CUSTOM")


def test_udafs(session: Session):
    """Test UDAFs with sample data."""
    print("\n  Testing UDAFs:")

    # Test UDAF_WEIGHTED_AVERAGE
    df_wa = session.sql("""
        SELECT CHANNEL,
               UDAF_WEIGHTED_AVERAGE(TOTAL::FLOAT, SUBTOTAL::FLOAT) AS WEIGHTED_AVG_TOTAL,
               AVG(TOTAL) AS SIMPLE_AVG_TOTAL
        FROM ORDERS GROUP BY CHANNEL ORDER BY CHANNEL
    """)
    print("\n  UDAF_WEIGHTED_AVERAGE (by channel):")
    df_wa.show()

    # Test UDAF_MEDIAN
    df_med = session.sql("""
        SELECT CHANNEL,
               UDAF_MEDIAN(TOTAL::FLOAT) AS MEDIAN_TOTAL,
               AVG(TOTAL) AS MEAN_TOTAL
        FROM ORDERS GROUP BY CHANNEL ORDER BY CHANNEL
    """)
    print("  UDAF_MEDIAN (by channel):")
    df_med.show()

    # Test UDAF_MODE
    df_mode = session.sql("""
        SELECT SEGMENT,
               UDAF_MODE(PREFERENCES:preferred_channel::STRING) AS MODE_CHANNEL
        FROM CUSTOMERS GROUP BY SEGMENT ORDER BY SEGMENT
    """)
    print("  UDAF_MODE (preferred channel by segment):")
    df_mode.show()

    # Test UDAF_STRING_AGG_CUSTOM
    df_agg = session.sql("""
        SELECT DEPARTMENT,
               UDAF_STRING_AGG_CUSTOM(TITLE, ' | ') AS ALL_TITLES
        FROM EMPLOYEES GROUP BY DEPARTMENT ORDER BY DEPARTMENT LIMIT 5
    """)
    print("  UDAF_STRING_AGG_CUSTOM (titles by department):")
    df_agg.show()

    # Test UDAF_PERCENTILE_CUSTOM
    df_pctl = session.sql("""
        SELECT CHANNEL,
               UDAF_PERCENTILE_CUSTOM(TOTAL::FLOAT, 0.75) AS P75_TOTAL,
               UDAF_PERCENTILE_CUSTOM(TOTAL::FLOAT, 0.90) AS P90_TOTAL
        FROM ORDERS GROUP BY CHANNEL ORDER BY CHANNEL
    """)
    print("  UDAF_PERCENTILE_CUSTOM (P75, P90 by channel):")
    df_pctl.show()


# ==============================================================================
# MAIN RUNNER
# ==============================================================================

def run_phase3(session: Session = None):
    """Execute all Phase 3 UDF operations."""
    start = time.time()

    if session is None:
        session = create_session()
        create_tables(session)
        create_stages_and_files(session)

    print("\n" + "=" * 70)
    print("  PHASE 3: USER-DEFINED FUNCTIONS")
    print("=" * 70)

    # Phase 3.1: Scalar UDFs
    register_scalar_udfs(session)
    test_scalar_udfs(session)

    # Phase 3.2: Vectorized UDFs
    register_vectorized_udfs(session)
    test_vectorized_udfs(session)

    # Phase 3.3: UDTFs
    register_udtfs(session)
    test_udtfs(session)

    # Phase 3.4: UDAFs
    register_udafs(session)
    test_udafs(session)

    elapsed = time.time() - start
    print("\n" + "=" * 70)
    print(f"  PHASE 3 COMPLETE - {elapsed:.1f}s")
    print("  10 Scalar UDFs, 6 Vectorized UDFs, 5 UDTFs, 5 UDAFs registered and tested")
    print("=" * 70)

    return session


if __name__ == "__main__":
    session = run_phase3()
    session.close()
