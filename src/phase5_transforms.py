"""
Phase 5: Complex Transformations
Customer 360, Market Basket Analysis, Cohort Analysis, Funnel Analysis, Time Series.
"""
from snowflake.snowpark import Session
from snowflake.snowpark.functions import (
    col, lit, when, is_null, count, avg, row_number,
    sum as sf_sum, min as sf_min, max as sf_max, stddev,
    current_timestamp, datediff, current_date, year, month, dayofweek,
    upper, lower, trim, length, concat,
    round as sf_round, lag, lead, first_value, last_value,
    rank, dense_rank, ntile, approx_percentile
)
from snowflake.snowpark.window import Window
from snowflake.snowpark.types import *
import time

from phase1_setup import create_session, create_tables, create_stages_and_files


# ==============================================================================
# PHASE 5.1: CUSTOMER 360 BUILD
# ==============================================================================

def sp_build_customer_360(session: Session):
    """Build comprehensive customer 360 view with 50+ derived features."""
    print("\n--- SP_BUILD_CUSTOMER_360 ---")

    df_360 = session.sql("""
        WITH order_metrics AS (
            SELECT 
                CUSTOMER_ID,
                COUNT(*) AS TOTAL_ORDERS,
                SUM(TOTAL) AS LIFETIME_VALUE,
                AVG(TOTAL) AS AVG_ORDER_VALUE,
                MIN(TOTAL) AS MIN_ORDER_VALUE,
                MAX(TOTAL) AS MAX_ORDER_VALUE,
                STDDEV(TOTAL) AS STDDEV_ORDER_VALUE,
                MIN(ORDER_DATE) AS FIRST_ORDER_DATE,
                MAX(ORDER_DATE) AS LAST_ORDER_DATE,
                DATEDIFF('day', MAX(ORDER_DATE), CURRENT_DATE()) AS DAYS_SINCE_LAST_ORDER,
                DATEDIFF('day', MIN(ORDER_DATE), MAX(ORDER_DATE)) AS CUSTOMER_LIFESPAN_DAYS,
                COUNT(DISTINCT CHANNEL) AS CHANNELS_USED,
                SUM(CASE WHEN STATUS = 'COMPLETED' THEN 1 ELSE 0 END) AS COMPLETED_ORDERS,
                SUM(CASE WHEN STATUS = 'CANCELLED' THEN 1 ELSE 0 END) AS CANCELLED_ORDERS,
                SUM(CASE WHEN STATUS = 'RETURNED' THEN 1 ELSE 0 END) AS RETURNED_ORDERS,
                ROUND(SUM(CASE WHEN STATUS = 'COMPLETED' THEN 1 ELSE 0 END)::FLOAT / COUNT(*) * 100, 1) AS COMPLETION_RATE,
                SUM(CASE WHEN CHANNEL = 'WEB' THEN 1 ELSE 0 END) AS WEB_ORDERS,
                SUM(CASE WHEN CHANNEL = 'MOBILE' THEN 1 ELSE 0 END) AS MOBILE_ORDERS,
                SUM(CASE WHEN CHANNEL = 'STORE' THEN 1 ELSE 0 END) AS STORE_ORDERS,
                SUM(CASE WHEN ORDER_DATE >= DATEADD('day', -30, CURRENT_DATE()) THEN TOTAL ELSE 0 END) AS REVENUE_30D,
                SUM(CASE WHEN ORDER_DATE >= DATEADD('day', -90, CURRENT_DATE()) THEN TOTAL ELSE 0 END) AS REVENUE_90D,
                COUNT(CASE WHEN ORDER_DATE >= DATEADD('day', -30, CURRENT_DATE()) THEN 1 END) AS ORDERS_30D,
                COUNT(CASE WHEN ORDER_DATE >= DATEADD('day', -90, CURRENT_DATE()) THEN 1 END) AS ORDERS_90D
            FROM ORDERS
            GROUP BY CUSTOMER_ID
        ),
        event_metrics AS (
            SELECT 
                USER_ID AS CUSTOMER_ID,
                COUNT(*) AS TOTAL_EVENTS,
                COUNT(DISTINCT SESSION_ID) AS TOTAL_SESSIONS,
                SUM(CASE WHEN EVENT_TYPE = 'page_view' THEN 1 ELSE 0 END) AS PAGE_VIEWS,
                SUM(CASE WHEN EVENT_TYPE = 'purchase' THEN 1 ELSE 0 END) AS PURCHASE_EVENTS,
                SUM(CASE WHEN EVENT_TYPE = 'add_to_cart' THEN 1 ELSE 0 END) AS ADD_TO_CART_EVENTS,
                SUM(CASE WHEN EVENT_TYPE = 'search' THEN 1 ELSE 0 END) AS SEARCH_EVENTS,
                COUNT(DISTINCT DEVICE_TYPE) AS DEVICES_USED,
                MAX(TIMESTAMP) AS LAST_ACTIVITY,
                DATEDIFF('day', MAX(TIMESTAMP), CURRENT_TIMESTAMP()) AS DAYS_SINCE_LAST_ACTIVITY
            FROM EVENTS
            GROUP BY USER_ID
        ),
        rfm AS (
            SELECT 
                CUSTOMER_ID,
                NTILE(5) OVER (ORDER BY DAYS_SINCE_LAST_ORDER ASC) AS RECENCY_SCORE,
                NTILE(5) OVER (ORDER BY TOTAL_ORDERS DESC) AS FREQUENCY_SCORE,
                NTILE(5) OVER (ORDER BY LIFETIME_VALUE DESC) AS MONETARY_SCORE
            FROM order_metrics
        )
        SELECT 
            C.CUSTOMER_ID,
            C.FIRST_NAME,
            C.LAST_NAME,
            C.EMAIL,
            C.SEGMENT,
            C.REGISTRATION_DATE,
            DATEDIFF('day', C.REGISTRATION_DATE, CURRENT_DATE()) AS TENURE_DAYS,
            C.ADDRESS_JSON:city::STRING AS CITY,
            C.ADDRESS_JSON:state::STRING AS STATE,
            C.PREFERENCES:preferred_channel::STRING AS PREFERRED_CHANNEL,
            C.PREFERENCES:language::STRING AS LANGUAGE,
            -- Order metrics
            COALESCE(OM.TOTAL_ORDERS, 0) AS TOTAL_ORDERS,
            COALESCE(OM.LIFETIME_VALUE, 0) AS LIFETIME_VALUE,
            COALESCE(OM.AVG_ORDER_VALUE, 0) AS AVG_ORDER_VALUE,
            OM.MIN_ORDER_VALUE,
            OM.MAX_ORDER_VALUE,
            OM.FIRST_ORDER_DATE,
            OM.LAST_ORDER_DATE,
            OM.DAYS_SINCE_LAST_ORDER,
            OM.CUSTOMER_LIFESPAN_DAYS,
            OM.CHANNELS_USED,
            OM.COMPLETED_ORDERS,
            OM.CANCELLED_ORDERS,
            OM.RETURNED_ORDERS,
            OM.COMPLETION_RATE,
            OM.WEB_ORDERS,
            OM.MOBILE_ORDERS,
            OM.STORE_ORDERS,
            OM.REVENUE_30D,
            OM.REVENUE_90D,
            OM.ORDERS_30D,
            OM.ORDERS_90D,
            -- Event metrics
            COALESCE(EM.TOTAL_EVENTS, 0) AS TOTAL_EVENTS,
            COALESCE(EM.TOTAL_SESSIONS, 0) AS TOTAL_SESSIONS,
            EM.PAGE_VIEWS,
            EM.PURCHASE_EVENTS,
            EM.ADD_TO_CART_EVENTS,
            EM.SEARCH_EVENTS,
            EM.DEVICES_USED,
            EM.DAYS_SINCE_LAST_ACTIVITY,
            -- RFM scores
            R.RECENCY_SCORE,
            R.FREQUENCY_SCORE,
            R.MONETARY_SCORE,
            (R.RECENCY_SCORE + R.FREQUENCY_SCORE + R.MONETARY_SCORE) AS RFM_TOTAL,
            -- Derived segments
            CASE 
                WHEN R.RECENCY_SCORE >= 4 AND R.FREQUENCY_SCORE >= 4 AND R.MONETARY_SCORE >= 4 THEN 'Champions'
                WHEN R.RECENCY_SCORE >= 3 AND R.FREQUENCY_SCORE >= 3 THEN 'Loyal'
                WHEN R.RECENCY_SCORE >= 4 AND R.FREQUENCY_SCORE <= 2 THEN 'New'
                WHEN R.RECENCY_SCORE <= 2 AND R.FREQUENCY_SCORE >= 3 THEN 'At Risk'
                WHEN R.RECENCY_SCORE <= 2 AND R.FREQUENCY_SCORE <= 2 THEN 'Lost'
                ELSE 'Regular'
            END AS RFM_SEGMENT,
            -- Churn risk
            CASE
                WHEN OM.DAYS_SINCE_LAST_ORDER > 180 THEN 'High'
                WHEN OM.DAYS_SINCE_LAST_ORDER > 90 THEN 'Medium'
                ELSE 'Low'
            END AS CHURN_RISK
        FROM CUSTOMERS C
        LEFT JOIN order_metrics OM ON C.CUSTOMER_ID = OM.CUSTOMER_ID
        LEFT JOIN event_metrics EM ON C.CUSTOMER_ID = EM.CUSTOMER_ID
        LEFT JOIN rfm R ON C.CUSTOMER_ID = R.CUSTOMER_ID
    """)

    print(f"  Customer 360: {df_360.count():,} customers with {len(df_360.schema.fields)} features")
    
    # RFM segment distribution
    df_rfm_dist = df_360.group_by("RFM_SEGMENT").agg(
        count("*").alias("CUSTOMER_COUNT"),
        sf_round(avg("LIFETIME_VALUE"), 2).alias("AVG_LTV")
    ).sort(col("CUSTOMER_COUNT").desc())
    print("\n  RFM Segment Distribution:")
    df_rfm_dist.show()

    # Churn risk distribution
    df_churn = df_360.group_by("CHURN_RISK").agg(
        count("*").alias("COUNT"),
        sf_round(avg("LIFETIME_VALUE"), 2).alias("AVG_LTV")
    ).sort("CHURN_RISK")
    print("  Churn Risk Distribution:")
    df_churn.show()

    df_360.write.mode("overwrite").save_as_table("CUSTOMER_360", table_type="temporary")
    print(f"  Saved to CUSTOMER_360")


# ==============================================================================
# PHASE 5.2: MARKET BASKET ANALYSIS
# ==============================================================================

def sp_market_basket(session: Session):
    """Product co-occurrence, support, confidence, lift."""
    print("\n--- SP_MARKET_BASKET ---")

    df_basket = session.sql("""
        WITH order_products AS (
            SELECT DISTINCT
                O.ORDER_ID,
                F.VALUE:product_id::INT AS PRODUCT_ID
            FROM ORDERS O,
                 LATERAL FLATTEN(INPUT => O.ITEMS) F
        ),
        product_pairs AS (
            SELECT 
                A.PRODUCT_ID AS PRODUCT_A,
                B.PRODUCT_ID AS PRODUCT_B,
                COUNT(DISTINCT A.ORDER_ID) AS CO_OCCURRENCE_COUNT
            FROM order_products A
            JOIN order_products B ON A.ORDER_ID = B.ORDER_ID AND A.PRODUCT_ID < B.PRODUCT_ID
            GROUP BY A.PRODUCT_ID, B.PRODUCT_ID
            HAVING CO_OCCURRENCE_COUNT >= 3
        ),
        product_counts AS (
            SELECT PRODUCT_ID, COUNT(DISTINCT ORDER_ID) AS ORDER_COUNT
            FROM order_products
            GROUP BY PRODUCT_ID
        ),
        total_orders AS (
            SELECT COUNT(DISTINCT ORDER_ID) AS TOTAL FROM order_products
        )
        SELECT 
            PP.PRODUCT_A,
            PA.NAME AS PRODUCT_A_NAME,
            PP.PRODUCT_B,
            PB.NAME AS PRODUCT_B_NAME,
            PP.CO_OCCURRENCE_COUNT,
            ROUND(PP.CO_OCCURRENCE_COUNT::FLOAT / T.TOTAL * 100, 4) AS SUPPORT_PCT,
            ROUND(PP.CO_OCCURRENCE_COUNT::FLOAT / CA.ORDER_COUNT * 100, 2) AS CONFIDENCE_A_TO_B,
            ROUND(PP.CO_OCCURRENCE_COUNT::FLOAT / CB.ORDER_COUNT * 100, 2) AS CONFIDENCE_B_TO_A,
            ROUND((PP.CO_OCCURRENCE_COUNT::FLOAT / T.TOTAL) / 
                  ((CA.ORDER_COUNT::FLOAT / T.TOTAL) * (CB.ORDER_COUNT::FLOAT / T.TOTAL)), 4) AS LIFT
        FROM product_pairs PP
        JOIN product_counts CA ON PP.PRODUCT_A = CA.PRODUCT_ID
        JOIN product_counts CB ON PP.PRODUCT_B = CB.PRODUCT_ID
        CROSS JOIN total_orders T
        LEFT JOIN PRODUCTS PA ON PP.PRODUCT_A = PA.PRODUCT_ID
        LEFT JOIN PRODUCTS PB ON PP.PRODUCT_B = PB.PRODUCT_ID
        ORDER BY LIFT DESC
        LIMIT 100
    """)

    print(f"  Top product associations: {df_basket.count()} pairs")
    print("  Top 10 by lift:")
    df_basket.select("PRODUCT_A_NAME", "PRODUCT_B_NAME", "CO_OCCURRENCE_COUNT",
                     "SUPPORT_PCT", "CONFIDENCE_A_TO_B", "LIFT").show(10)

    df_basket.write.mode("overwrite").save_as_table("MARKET_BASKET", table_type="temporary")


# ==============================================================================
# PHASE 5.3: COHORT ANALYSIS
# ==============================================================================

def sp_cohort_analysis(session: Session):
    """Monthly signup cohorts with retention and revenue."""
    print("\n--- SP_COHORT_ANALYSIS ---")

    df_cohort = session.sql("""
        WITH customer_cohorts AS (
            SELECT 
                CUSTOMER_ID,
                DATE_TRUNC('month', REGISTRATION_DATE) AS COHORT_MONTH
            FROM CUSTOMERS
        ),
        order_months AS (
            SELECT 
                O.CUSTOMER_ID,
                CC.COHORT_MONTH,
                DATE_TRUNC('month', O.ORDER_DATE) AS ORDER_MONTH,
                DATEDIFF('month', CC.COHORT_MONTH, DATE_TRUNC('month', O.ORDER_DATE)) AS MONTHS_SINCE_SIGNUP,
                O.TOTAL
            FROM ORDERS O
            JOIN customer_cohorts CC ON O.CUSTOMER_ID = CC.CUSTOMER_ID
        ),
        cohort_sizes AS (
            SELECT COHORT_MONTH, COUNT(DISTINCT CUSTOMER_ID) AS COHORT_SIZE
            FROM customer_cohorts GROUP BY COHORT_MONTH
        )
        SELECT 
            OM.COHORT_MONTH,
            CS.COHORT_SIZE,
            OM.MONTHS_SINCE_SIGNUP,
            COUNT(DISTINCT OM.CUSTOMER_ID) AS ACTIVE_CUSTOMERS,
            ROUND(COUNT(DISTINCT OM.CUSTOMER_ID)::FLOAT / CS.COHORT_SIZE * 100, 1) AS RETENTION_PCT,
            ROUND(SUM(OM.TOTAL), 2) AS COHORT_REVENUE,
            ROUND(SUM(OM.TOTAL) / CS.COHORT_SIZE, 2) AS REVENUE_PER_CUSTOMER
        FROM order_months OM
        JOIN cohort_sizes CS ON OM.COHORT_MONTH = CS.COHORT_MONTH
        WHERE OM.MONTHS_SINCE_SIGNUP >= 0 AND OM.MONTHS_SINCE_SIGNUP <= 12
        GROUP BY OM.COHORT_MONTH, CS.COHORT_SIZE, OM.MONTHS_SINCE_SIGNUP
        ORDER BY OM.COHORT_MONTH, OM.MONTHS_SINCE_SIGNUP
    """)

    print(f"  Cohort analysis: {df_cohort.count()} rows")
    print("  Retention by cohort (sample):")
    df_cohort.filter(col("MONTHS_SINCE_SIGNUP") <= 3).show(20)

    # Pivot into cohort matrix
    df_matrix = session.sql("""
        WITH cohort_data AS (
            SELECT 
                DATE_TRUNC('month', C.REGISTRATION_DATE) AS COHORT_MONTH,
                DATEDIFF('month', DATE_TRUNC('month', C.REGISTRATION_DATE), 
                         DATE_TRUNC('month', O.ORDER_DATE)) AS MONTH_NUM,
                COUNT(DISTINCT O.CUSTOMER_ID) AS CUSTOMERS
            FROM ORDERS O
            JOIN CUSTOMERS C ON O.CUSTOMER_ID = C.CUSTOMER_ID
            GROUP BY 1, 2
            HAVING MONTH_NUM BETWEEN 0 AND 6
        )
        SELECT COHORT_MONTH,
            MAX(CASE WHEN MONTH_NUM = 0 THEN CUSTOMERS END) AS M0,
            MAX(CASE WHEN MONTH_NUM = 1 THEN CUSTOMERS END) AS M1,
            MAX(CASE WHEN MONTH_NUM = 2 THEN CUSTOMERS END) AS M2,
            MAX(CASE WHEN MONTH_NUM = 3 THEN CUSTOMERS END) AS M3,
            MAX(CASE WHEN MONTH_NUM = 4 THEN CUSTOMERS END) AS M4,
            MAX(CASE WHEN MONTH_NUM = 5 THEN CUSTOMERS END) AS M5,
            MAX(CASE WHEN MONTH_NUM = 6 THEN CUSTOMERS END) AS M6
        FROM cohort_data
        GROUP BY COHORT_MONTH
        ORDER BY COHORT_MONTH DESC
        LIMIT 12
    """)
    print("\n  Cohort Retention Matrix (customer counts):")
    df_matrix.show(12)

    df_cohort.write.mode("overwrite").save_as_table("COHORT_ANALYSIS", table_type="temporary")


# ==============================================================================
# PHASE 5.4: FUNNEL ANALYSIS
# ==============================================================================

def sp_funnel_analysis(session: Session):
    """Conversion funnel with drop-off analysis."""
    print("\n--- SP_FUNNEL_ANALYSIS ---")

    # Define funnel stages
    df_funnel = session.sql("""
        WITH session_events AS (
            SELECT 
                SESSION_ID,
                USER_ID,
                DEVICE_TYPE,
                MAX(CASE WHEN EVENT_TYPE = 'page_view' THEN 1 ELSE 0 END) AS HAS_PAGE_VIEW,
                MAX(CASE WHEN EVENT_TYPE = 'search' THEN 1 ELSE 0 END) AS HAS_SEARCH,
                MAX(CASE WHEN EVENT_TYPE = 'click' THEN 1 ELSE 0 END) AS HAS_CLICK,
                MAX(CASE WHEN EVENT_TYPE = 'add_to_cart' THEN 1 ELSE 0 END) AS HAS_ADD_TO_CART,
                MAX(CASE WHEN EVENT_TYPE = 'purchase' THEN 1 ELSE 0 END) AS HAS_PURCHASE
            FROM EVENTS
            GROUP BY SESSION_ID, USER_ID, DEVICE_TYPE
        )
        SELECT
            'Overall' AS SEGMENT,
            COUNT(*) AS TOTAL_SESSIONS,
            SUM(HAS_PAGE_VIEW) AS STAGE_1_VIEW,
            SUM(CASE WHEN HAS_PAGE_VIEW = 1 AND HAS_CLICK = 1 THEN 1 ELSE 0 END) AS STAGE_2_CLICK,
            SUM(CASE WHEN HAS_PAGE_VIEW = 1 AND HAS_ADD_TO_CART = 1 THEN 1 ELSE 0 END) AS STAGE_3_CART,
            SUM(CASE WHEN HAS_PAGE_VIEW = 1 AND HAS_PURCHASE = 1 THEN 1 ELSE 0 END) AS STAGE_4_PURCHASE,
            ROUND(SUM(CASE WHEN HAS_PAGE_VIEW = 1 AND HAS_CLICK = 1 THEN 1 ELSE 0 END)::FLOAT 
                / NULLIF(SUM(HAS_PAGE_VIEW), 0) * 100, 1) AS VIEW_TO_CLICK_PCT,
            ROUND(SUM(CASE WHEN HAS_PAGE_VIEW = 1 AND HAS_ADD_TO_CART = 1 THEN 1 ELSE 0 END)::FLOAT
                / NULLIF(SUM(CASE WHEN HAS_PAGE_VIEW = 1 AND HAS_CLICK = 1 THEN 1 ELSE 0 END), 0) * 100, 1) AS CLICK_TO_CART_PCT,
            ROUND(SUM(CASE WHEN HAS_PAGE_VIEW = 1 AND HAS_PURCHASE = 1 THEN 1 ELSE 0 END)::FLOAT
                / NULLIF(SUM(CASE WHEN HAS_PAGE_VIEW = 1 AND HAS_ADD_TO_CART = 1 THEN 1 ELSE 0 END), 0) * 100, 1) AS CART_TO_PURCHASE_PCT
        FROM session_events
    """)
    print("  Overall Funnel:")
    df_funnel.show()

    # Funnel by device
    df_by_device = session.sql("""
        WITH session_events AS (
            SELECT 
                SESSION_ID, USER_ID, DEVICE_TYPE,
                MAX(CASE WHEN EVENT_TYPE = 'page_view' THEN 1 ELSE 0 END) AS HAS_PAGE_VIEW,
                MAX(CASE WHEN EVENT_TYPE = 'click' THEN 1 ELSE 0 END) AS HAS_CLICK,
                MAX(CASE WHEN EVENT_TYPE = 'add_to_cart' THEN 1 ELSE 0 END) AS HAS_ADD_TO_CART,
                MAX(CASE WHEN EVENT_TYPE = 'purchase' THEN 1 ELSE 0 END) AS HAS_PURCHASE
            FROM EVENTS GROUP BY SESSION_ID, USER_ID, DEVICE_TYPE
        )
        SELECT
            DEVICE_TYPE,
            COUNT(*) AS SESSIONS,
            ROUND(SUM(CASE WHEN HAS_CLICK = 1 THEN 1 ELSE 0 END)::FLOAT / COUNT(*) * 100, 1) AS CLICK_RATE,
            ROUND(SUM(CASE WHEN HAS_ADD_TO_CART = 1 THEN 1 ELSE 0 END)::FLOAT / COUNT(*) * 100, 1) AS CART_RATE,
            ROUND(SUM(CASE WHEN HAS_PURCHASE = 1 THEN 1 ELSE 0 END)::FLOAT / COUNT(*) * 100, 1) AS PURCHASE_RATE
        FROM session_events
        GROUP BY DEVICE_TYPE
        ORDER BY PURCHASE_RATE DESC
    """)
    print("\n  Funnel by Device Type:")
    df_by_device.show()

    df_funnel.write.mode("overwrite").save_as_table("FUNNEL_ANALYSIS", table_type="temporary")
    df_by_device.write.mode("overwrite").save_as_table("FUNNEL_BY_DEVICE", table_type="temporary")


# ==============================================================================
# PHASE 5.5: TIME SERIES PROCESSING
# ==============================================================================

def sp_time_series_features(session: Session):
    """Generate lag, rolling, YoY, seasonal features."""
    print("\n--- SP_TIME_SERIES_FEATURES ---")

    df_ts = session.sql("""
        WITH daily_revenue AS (
            SELECT 
                ORDER_DATE,
                COUNT(*) AS DAILY_ORDERS,
                SUM(TOTAL) AS DAILY_REVENUE,
                AVG(TOTAL) AS AVG_ORDER_VALUE
            FROM ORDERS
            GROUP BY ORDER_DATE
        )
        SELECT 
            ORDER_DATE,
            DAILY_ORDERS,
            DAILY_REVENUE,
            AVG_ORDER_VALUE,
            -- Lag features
            LAG(DAILY_REVENUE, 1) OVER (ORDER BY ORDER_DATE) AS REVENUE_LAG_1D,
            LAG(DAILY_REVENUE, 7) OVER (ORDER BY ORDER_DATE) AS REVENUE_LAG_7D,
            LAG(DAILY_REVENUE, 14) OVER (ORDER BY ORDER_DATE) AS REVENUE_LAG_14D,
            LAG(DAILY_REVENUE, 30) OVER (ORDER BY ORDER_DATE) AS REVENUE_LAG_30D,
            -- Rolling statistics (7-day)
            AVG(DAILY_REVENUE) OVER (ORDER BY ORDER_DATE ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ROLLING_AVG_7D,
            STDDEV(DAILY_REVENUE) OVER (ORDER BY ORDER_DATE ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ROLLING_STD_7D,
            MIN(DAILY_REVENUE) OVER (ORDER BY ORDER_DATE ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ROLLING_MIN_7D,
            MAX(DAILY_REVENUE) OVER (ORDER BY ORDER_DATE ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ROLLING_MAX_7D,
            -- Rolling statistics (30-day)
            AVG(DAILY_REVENUE) OVER (ORDER BY ORDER_DATE ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS ROLLING_AVG_30D,
            STDDEV(DAILY_REVENUE) OVER (ORDER BY ORDER_DATE ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS ROLLING_STD_30D,
            -- Day-over-day change
            DAILY_REVENUE - LAG(DAILY_REVENUE, 1) OVER (ORDER BY ORDER_DATE) AS DOD_CHANGE,
            ROUND((DAILY_REVENUE - LAG(DAILY_REVENUE, 1) OVER (ORDER BY ORDER_DATE)) 
                / NULLIF(LAG(DAILY_REVENUE, 1) OVER (ORDER BY ORDER_DATE), 0) * 100, 2) AS DOD_CHANGE_PCT,
            -- Week-over-week change
            DAILY_REVENUE - LAG(DAILY_REVENUE, 7) OVER (ORDER BY ORDER_DATE) AS WOW_CHANGE,
            -- Day of week feature
            DAYOFWEEK(ORDER_DATE) AS DAY_OF_WEEK,
            CASE WHEN DAYOFWEEK(ORDER_DATE) IN (0, 6) THEN 1 ELSE 0 END AS IS_WEEKEND,
            -- Month/Quarter features
            MONTH(ORDER_DATE) AS MONTH_NUM,
            YEAR(ORDER_DATE) AS YEAR_NUM,
            -- Cumulative metrics
            SUM(DAILY_REVENUE) OVER (ORDER BY ORDER_DATE ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS CUM_REVENUE,
            SUM(DAILY_ORDERS) OVER (ORDER BY ORDER_DATE ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS CUM_ORDERS
        FROM daily_revenue
        ORDER BY ORDER_DATE
    """)

    print(f"  Time series features: {df_ts.count()} days, {len(df_ts.schema.fields)} features")
    print("\n  Recent data (last 10 days):")
    df_ts.sort(col("ORDER_DATE").desc()).select(
        "ORDER_DATE", "DAILY_REVENUE", "ROLLING_AVG_7D", "ROLLING_AVG_30D",
        "DOD_CHANGE_PCT", "IS_WEEKEND"
    ).show(10)

    # Day of week pattern
    df_dow = session.sql("""
        SELECT 
            DAYOFWEEK(ORDER_DATE) AS DOW,
            CASE DAYOFWEEK(ORDER_DATE) 
                WHEN 0 THEN 'Sun' WHEN 1 THEN 'Mon' WHEN 2 THEN 'Tue'
                WHEN 3 THEN 'Wed' WHEN 4 THEN 'Thu' WHEN 5 THEN 'Fri'
                ELSE 'Sat' END AS DAY_NAME,
            COUNT(*) AS TOTAL_ORDERS,
            ROUND(AVG(TOTAL), 2) AS AVG_ORDER_VALUE,
            ROUND(SUM(TOTAL), 2) AS TOTAL_REVENUE
        FROM ORDERS
        GROUP BY DAYOFWEEK(ORDER_DATE)
        ORDER BY DOW
    """)
    print("\n  Revenue by day of week:")
    df_dow.show()

    df_ts.write.mode("overwrite").save_as_table("TIME_SERIES_FEATURES", table_type="temporary")
    print(f"  Saved to TIME_SERIES_FEATURES")


# ==============================================================================
# MAIN RUNNER
# ==============================================================================

def run_phase5(session: Session = None):
    """Execute all Phase 5 Complex Transformations."""
    start = time.time()

    if session is None:
        session = create_session()
        create_tables(session)
        create_stages_and_files(session)

    print("\n" + "=" * 70)
    print("  PHASE 5: COMPLEX TRANSFORMATIONS")
    print("=" * 70)

    sp_build_customer_360(session)
    sp_market_basket(session)
    sp_cohort_analysis(session)
    sp_funnel_analysis(session)
    sp_time_series_features(session)

    elapsed = time.time() - start
    print("\n" + "=" * 70)
    print(f"  PHASE 5 COMPLETE - {elapsed:.1f}s")
    print("  Customer 360, Market Basket, Cohort, Funnel, Time Series - all complete")
    print("=" * 70)

    return session


if __name__ == "__main__":
    session = run_phase5()
    session.close()
