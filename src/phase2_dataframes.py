"""
Phase 2: DataFrame Fundamentals
Covers basic operations, aggregations, joins, window functions, and semi-structured data.
All operations run within a single Snowpark session using temporary tables from Phase 1.
"""
from snowflake.snowpark import Session
from snowflake.snowpark.functions import (
    col, lit, when, iff, is_null, equal_nan,
    count, sum as sf_sum, avg, min as sf_min, max as sf_max, stddev,
    row_number, rank, dense_rank, ntile, lag, lead, first_value, last_value,
    dateadd, datediff, year, month, dayofweek, current_date, current_timestamp,
    upper, lower, trim, length, substring, replace as sf_replace, concat, concat_ws,
    round as sf_round, abs as sf_abs, ceil, floor,
    to_date, to_timestamp, to_decimal, to_varchar,
    parse_json, get_path, flatten, array_size, array_contains,
    object_construct, array_construct, typeof,
    uniform, random, seq4, lpad,
    listagg, approx_percentile
)

def is_not_null(c):
    """Helper: negate is_null."""
    return ~is_null(c)
from snowflake.snowpark.window import Window
from snowflake.snowpark.types import *
import time

from phase1_setup import create_session, create_tables, create_stages_and_files


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2.1: BASIC DATAFRAME OPERATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def sp_read_table(session: Session):
    """Read each table into DataFrame, show schema, count, sample."""
    print("\n--- SP_READ_TABLE ---")
    tables = ["CUSTOMERS", "ORDERS", "PRODUCTS", "EVENTS",
              "EMPLOYEES", "SUPPLIER_ORDERS", "INVENTORY_SNAPSHOTS"]

    for tbl in tables:
        df = session.table(tbl)
        print(f"\n  {tbl}:")
        print(f"    Rows: {df.count():,}")
        print(f"    Columns: {len(df.schema.fields)}")
        print(f"    Schema: {', '.join(f.name for f in df.schema.fields)}")

    # Show detailed schema for CUSTOMERS
    print("\n  Detailed CUSTOMERS schema:")
    for field in session.table("CUSTOMERS").schema.fields:
        print(f"    {field.name:<25} {str(field.datatype):<30} nullable={field.nullable}")

    # Sample from ORDERS
    print("\n  ORDERS sample (3 rows):")
    session.table("ORDERS").sample(n=3).show()


def sp_select_transform(session: Session):
    """Column selection, renaming, type casting."""
    print("\n--- SP_SELECT_TRANSFORM ---")
    df = session.table("CUSTOMERS")

    # Select specific columns
    df_selected = df.select("CUSTOMER_ID", "FIRST_NAME", "LAST_NAME", "EMAIL", "SEGMENT")
    print(f"  Selected 5 columns: {df_selected.count()} rows")

    # Rename columns
    df_renamed = df.select(
        col("CUSTOMER_ID").alias("ID"),
        col("FIRST_NAME").alias("GIVEN_NAME"),
        col("LAST_NAME").alias("FAMILY_NAME"),
        col("EMAIL").alias("EMAIL_ADDRESS")
    )
    print(f"  Renamed columns: {[f.name for f in df_renamed.schema.fields]}")

    # Type casting
    df_cast = session.table("ORDERS").select(
        col("ORDER_ID"),
        col("SUBTOTAL").cast(FloatType()).alias("SUBTOTAL_FLOAT"),
        col("ORDER_DATE").cast(StringType()).alias("ORDER_DATE_STR"),
        col("TOTAL").cast(IntegerType()).alias("TOTAL_ROUNDED")
    )
    print("\n  Type casting examples:")
    df_cast.show(3)

    # Column expressions
    df_expr = df.select(
        col("CUSTOMER_ID"),
        concat(col("FIRST_NAME"), lit(" "), col("LAST_NAME")).alias("FULL_NAME"),
        upper(col("EMAIL")).alias("EMAIL_UPPER"),
        length(col("PHONE")).alias("PHONE_LENGTH")
    )
    print("\n  Column expressions (concat, upper, length):")
    df_expr.show(3)

    # Write result
    df_expr.write.mode("overwrite").save_as_table("SP_SELECT_TRANSFORM_RESULT", table_type="temporary")
    print(f"\n  Result saved: SP_SELECT_TRANSFORM_RESULT ({df_expr.count()} rows)")


def sp_filter_customers(session: Session):
    """Complex filtering with multiple conditions."""
    print("\n--- SP_FILTER_CUSTOMERS ---")
    df = session.table("CUSTOMERS")

    # Multiple conditions with AND
    df_enterprise = df.filter(
        (col("SEGMENT") == "Enterprise") & 
        (col("REGISTRATION_DATE") >= "2024-01-01")
    )
    print(f"  Enterprise customers since 2024: {df_enterprise.count()}")

    # OR conditions
    df_active = df.filter(
        (col("SEGMENT") == "Enterprise") | (col("SEGMENT") == "SMB")
    )
    print(f"  Enterprise or SMB: {df_active.count()}")

    # IN clause
    df_in = df.filter(col("SEGMENT").in_("Enterprise", "SMB", "Startup"))
    print(f"  IN (Enterprise, SMB, Startup): {df_in.count()}")

    # BETWEEN (using >= and <=)
    df_between = df.filter(
        (col("REGISTRATION_DATE") >= "2024-01-01") &
        (col("REGISTRATION_DATE") <= "2024-12-31")
    )
    print(f"  Registered in 2024: {df_between.count()}")

    # LIKE pattern
    df_like = df.filter(col("EMAIL").like("%gmail.com"))
    print(f"  Gmail users: {df_like.count()}")

    # RLIKE (regex)
    df_rlike = df.filter(col("EMAIL").rlike(".*@(gmail|yahoo)\\.com$"))
    print(f"  Gmail or Yahoo (regex): {df_rlike.count()}")

    # NOT NULL check
    df_not_null = df.filter(is_not_null(col("PHONE")))
    print(f"  With phone number: {df_not_null.count()}")

    # Complex nested filter
    df_complex = df.filter(
        (col("SEGMENT") == "Enterprise") &
        (col("EMAIL").like("%company.com")) &
        (col("REGISTRATION_DATE") >= "2023-01-01")
    )
    print(f"  Enterprise + company email + since 2023: {df_complex.count()}")

    df_complex.write.mode("overwrite").save_as_table("SP_FILTER_RESULT", table_type="temporary")
    print(f"  Result saved: SP_FILTER_RESULT")


def sp_sort_orders(session: Session):
    """Multi-column sorting with nulls handling."""
    print("\n--- SP_SORT_ORDERS ---")
    df = session.table("ORDERS")

    # Single column sort
    df_sorted = df.sort(col("TOTAL").desc())
    print("  Top 5 orders by total (desc):")
    df_sorted.select("ORDER_ID", "TOTAL", "STATUS").show(5)

    # Multi-column sort
    df_multi = df.sort(col("CUSTOMER_ID").asc(), col("ORDER_DATE").desc())
    print("  Sorted by customer_id ASC, order_date DESC:")
    df_multi.select("ORDER_ID", "CUSTOMER_ID", "ORDER_DATE").show(5)

    # Null handling with supplier orders
    df_supplier = session.table("SUPPLIER_ORDERS")
    df_nulls_first = df_supplier.sort(col("ACTUAL_DELIVERY").asc_nulls_first())
    print("  Supplier orders - NULL deliveries first:")
    df_nulls_first.select("PO_ID", "ACTUAL_DELIVERY", "STATUS").show(5)

    df_nulls_last = df_supplier.sort(col("ACTUAL_DELIVERY").asc_nulls_last())
    print("  Supplier orders - NULL deliveries last:")
    df_nulls_last.select("PO_ID", "ACTUAL_DELIVERY", "STATUS").show(5)

    # Sort with expression
    df_by_margin = df.select(
        col("ORDER_ID"),
        col("SUBTOTAL"),
        col("TOTAL"),
        (col("TOTAL") - col("SUBTOTAL")).alias("MARGIN")
    ).sort(col("MARGIN").desc())
    print("  Orders by margin (total - subtotal):")
    df_by_margin.show(5)

    df_by_margin.write.mode("overwrite").save_as_table("SP_SORT_RESULT", table_type="temporary")


def sp_limit_sample(session: Session):
    """Limit, sample, distinct operations."""
    print("\n--- SP_LIMIT_SAMPLE ---")
    df = session.table("ORDERS")

    # Limit
    df_limit = df.limit(100)
    print(f"  LIMIT 100: {df_limit.count()} rows")

    # Sample by fraction
    df_sample_frac = df.sample(frac=0.01)
    print(f"  SAMPLE 1%: ~{df_sample_frac.count()} rows (expected ~500)")

    # Sample by count
    df_sample_n = df.sample(n=200)
    print(f"  SAMPLE n=200: {df_sample_n.count()} rows")

    # Distinct
    df_distinct_status = df.select("STATUS").distinct()
    print(f"  Distinct STATUS values: {df_distinct_status.count()}")
    df_distinct_status.show()

    df_distinct_channel = df.select("CHANNEL").distinct()
    print(f"  Distinct CHANNEL values: {df_distinct_channel.count()}")
    df_distinct_channel.show()

    # Distinct combinations
    df_distinct_combo = df.select("STATUS", "CHANNEL").distinct()
    print(f"  Distinct STATUS x CHANNEL combinations: {df_distinct_combo.count()}")

    # Drop duplicates on subset
    df_dedup = session.table("CUSTOMERS").drop_duplicates("SEGMENT")
    print(f"  Customers deduped by SEGMENT: {df_dedup.count()} unique segments")


def sp_column_operations(session: Session):
    """Arithmetic, string functions, date functions, CASE/WHEN."""
    print("\n--- SP_COLUMN_OPERATIONS ---")

    # Arithmetic operations on ORDERS
    df = session.table("ORDERS")
    df_arith = df.select(
        col("ORDER_ID"),
        col("SUBTOTAL"),
        col("TAX"),
        col("SHIPPING"),
        col("TOTAL"),
        (col("TAX") / col("SUBTOTAL") * 100).alias("TAX_RATE_PCT"),
        (col("TOTAL") - col("SUBTOTAL") - col("TAX") - col("SHIPPING")).alias("DISCREPANCY"),
        sf_round(col("TOTAL") / lit(1.08), 2).alias("PRE_TAX_ESTIMATE")
    )
    print("  Arithmetic operations on ORDERS:")
    df_arith.show(5)

    # String functions on CUSTOMERS
    df_cust = session.table("CUSTOMERS")
    df_str = df_cust.select(
        col("CUSTOMER_ID"),
        concat(col("FIRST_NAME"), lit(" "), col("LAST_NAME")).alias("FULL_NAME"),
        upper(col("EMAIL")).alias("EMAIL_UPPER"),
        lower(col("FIRST_NAME")).alias("FIRST_LOWER"),
        length(col("EMAIL")).alias("EMAIL_LEN"),
        substring(col("EMAIL"), lit(1), lit(4)).alias("EMAIL_PREFIX")
    )
    print("\n  String functions on CUSTOMERS:")
    df_str.show(5)

    # Date functions on ORDERS
    df_dates = df.select(
        col("ORDER_ID"),
        col("ORDER_DATE"),
        year(col("ORDER_DATE")).alias("ORDER_YEAR"),
        month(col("ORDER_DATE")).alias("ORDER_MONTH"),
        dayofweek(col("ORDER_DATE")).alias("DAY_OF_WEEK"),
        datediff("day", col("ORDER_DATE"), current_date()).alias("DAYS_SINCE_ORDER"),
        dateadd("month", lit(1), col("ORDER_DATE")).alias("ONE_MONTH_LATER")
    )
    print("\n  Date functions on ORDERS:")
    df_dates.show(5)

    # CASE/WHEN expressions
    df_case = df.select(
        col("ORDER_ID"),
        col("TOTAL"),
        when(col("TOTAL") >= 400, "High")
        .when(col("TOTAL") >= 200, "Medium")
        .when(col("TOTAL") >= 100, "Low")
        .otherwise("Very Low").alias("ORDER_TIER"),
        when(col("STATUS") == "COMPLETED", lit(1)).otherwise(lit(0)).alias("IS_COMPLETED"),
        iff(col("CHANNEL") == "WEB", "Online", "Offline").alias("CHANNEL_TYPE")
    )
    print("\n  CASE/WHEN expressions:")
    df_case.show(5)

    # Save combined result
    df_case.write.mode("overwrite").save_as_table("SP_COLUMN_OPS_RESULT", table_type="temporary")
    print(f"\n  Result saved: SP_COLUMN_OPS_RESULT ({df_case.count()} rows)")


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2.2: AGGREGATION OPERATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def sp_customer_aggregates(session: Session):
    """Group by segment, compute count, avg, sum, min, max, stddev."""
    print("\n--- SP_CUSTOMER_AGGREGATES ---")
    df_orders = session.table("ORDERS")
    df_cust = session.table("CUSTOMERS")

    # Join orders with customers for segment info
    df_joined = df_orders.join(df_cust, df_orders["CUSTOMER_ID"] == df_cust["CUSTOMER_ID"]) \
        .select(df_cust["SEGMENT"], df_orders["TOTAL"], df_orders["ORDER_ID"])

    df_agg = df_joined.group_by("SEGMENT").agg(
        count("ORDER_ID").alias("ORDER_COUNT"),
        sf_sum("TOTAL").alias("TOTAL_REVENUE"),
        avg("TOTAL").alias("AVG_ORDER_VALUE"),
        sf_min("TOTAL").alias("MIN_ORDER"),
        sf_max("TOTAL").alias("MAX_ORDER"),
        stddev("TOTAL").alias("STDDEV_ORDER")
    ).sort(col("TOTAL_REVENUE").desc())

    print("  Customer segment aggregates:")
    df_agg.show()

    df_agg.write.mode("overwrite").save_as_table("SP_CUSTOMER_AGGREGATES_RESULT", table_type="temporary")
    print(f"  Result saved: SP_CUSTOMER_AGGREGATES_RESULT")


def sp_order_daily_summary(session: Session):
    """Group by date, aggregate revenue, orders, avg order value."""
    print("\n--- SP_ORDER_DAILY_SUMMARY ---")
    df = session.table("ORDERS")

    df_daily = df.group_by("ORDER_DATE").agg(
        count("ORDER_ID").alias("NUM_ORDERS"),
        sf_sum("TOTAL").alias("DAILY_REVENUE"),
        avg("TOTAL").alias("AVG_ORDER_VALUE"),
        sf_min("TOTAL").alias("MIN_ORDER"),
        sf_max("TOTAL").alias("MAX_ORDER")
    ).sort(col("ORDER_DATE").desc())

    print("  Daily order summary (last 10 days):")
    df_daily.show(10)

    df_daily.write.mode("overwrite").save_as_table("SP_ORDER_DAILY_RESULT", table_type="temporary")
    print(f"  Result saved: SP_ORDER_DAILY_RESULT ({df_daily.count()} rows)")


def sp_product_category_stats(session: Session):
    """Hierarchical grouping (category -> subcategory -> brand)."""
    print("\n--- SP_PRODUCT_CATEGORY_STATS ---")
    df = session.table("PRODUCTS")

    # Category level
    df_cat = df.group_by("CATEGORY").agg(
        count("PRODUCT_ID").alias("PRODUCT_COUNT"),
        avg("PRICE").alias("AVG_PRICE"),
        sf_sum("PRICE").alias("TOTAL_CATALOG_VALUE")
    ).sort(col("PRODUCT_COUNT").desc())
    print("  By Category:")
    df_cat.show()

    # Category + Subcategory
    df_subcat = df.group_by("CATEGORY", "SUBCATEGORY").agg(
        count("PRODUCT_ID").alias("PRODUCT_COUNT"),
        avg("PRICE").alias("AVG_PRICE")
    ).sort("CATEGORY", "SUBCATEGORY")
    print("  By Category + Subcategory (first 10):")
    df_subcat.show(10)

    # Category + Subcategory + Brand
    df_brand = df.group_by("CATEGORY", "SUBCATEGORY", "BRAND").agg(
        count("PRODUCT_ID").alias("PRODUCT_COUNT"),
        avg("PRICE").alias("AVG_PRICE"),
        avg("COST").alias("AVG_COST")
    ).sort(col("PRODUCT_COUNT").desc())
    print("  By Category + Subcategory + Brand (top 10):")
    df_brand.show(10)

    df_brand.write.mode("overwrite").save_as_table("SP_PRODUCT_STATS_RESULT", table_type="temporary")


def sp_pivot_orders_by_channel(session: Session):
    """Pivot orders by channel."""
    print("\n--- SP_PIVOT_ORDERS_BY_CHANNEL ---")
    df = session.table("ORDERS")

    # Aggregate by date and channel first
    df_by_channel = df.group_by("ORDER_DATE", "CHANNEL").agg(
        count("ORDER_ID").alias("NUM_ORDERS")
    )

    # Pivot
    df_pivoted = df_by_channel.pivot("CHANNEL", ["WEB", "MOBILE", "STORE", "PHONE"]).agg(
        sf_sum("NUM_ORDERS")
    ).sort(col("ORDER_DATE").desc())

    print("  Pivoted orders by channel (last 10 days):")
    df_pivoted.show(10)

    df_pivoted.write.mode("overwrite").save_as_table("SP_PIVOT_RESULT", table_type="temporary")
    print(f"  Result saved: SP_PIVOT_RESULT ({df_pivoted.count()} rows)")


def sp_unpivot_metrics(session: Session):
    """Unpivot wide table to long format."""
    print("\n--- SP_UNPIVOT_METRICS ---")
    # Create a wide metrics table first
    df = session.table("ORDERS")
    df_wide = df.group_by("ORDER_DATE").agg(
        sf_sum(when(col("CHANNEL") == "WEB", col("TOTAL")).otherwise(lit(0))).alias("WEB_REVENUE"),
        sf_sum(when(col("CHANNEL") == "MOBILE", col("TOTAL")).otherwise(lit(0))).alias("MOBILE_REVENUE"),
        sf_sum(when(col("CHANNEL") == "STORE", col("TOTAL")).otherwise(lit(0))).alias("STORE_REVENUE"),
        sf_sum(when(col("CHANNEL") == "PHONE", col("TOTAL")).otherwise(lit(0))).alias("PHONE_REVENUE")
    )

    # Unpivot
    df_unpivoted = df_wide.unpivot(
        "REVENUE", "CHANNEL_SOURCE",
        ["WEB_REVENUE", "MOBILE_REVENUE", "STORE_REVENUE", "PHONE_REVENUE"]
    ).sort(col("ORDER_DATE").desc(), "CHANNEL_SOURCE")

    print("  Unpivoted metrics (long format, first 10):")
    df_unpivoted.show(10)

    df_unpivoted.write.mode("overwrite").save_as_table("SP_UNPIVOT_RESULT", table_type="temporary")
    print(f"  Result saved: SP_UNPIVOT_RESULT ({df_unpivoted.count()} rows)")


def sp_cube_rollup(session: Session):
    """CUBE and ROLLUP aggregations."""
    print("\n--- SP_CUBE_ROLLUP ---")
    df = session.table("ORDERS")

    # Use SQL for ROLLUP (not directly in DataFrame API)
    df_rollup = session.sql("""
        SELECT STATUS, CHANNEL, 
               COUNT(*) AS ORDER_COUNT, 
               SUM(TOTAL) AS TOTAL_REVENUE,
               AVG(TOTAL) AS AVG_ORDER
        FROM ORDERS
        GROUP BY ROLLUP(STATUS, CHANNEL)
        ORDER BY STATUS NULLS LAST, CHANNEL NULLS LAST
    """)
    print("  ROLLUP (STATUS, CHANNEL) - first 15 rows:")
    df_rollup.show(15)

    # CUBE
    df_cube = session.sql("""
        SELECT STATUS, CHANNEL,
               COUNT(*) AS ORDER_COUNT,
               SUM(TOTAL) AS TOTAL_REVENUE
        FROM ORDERS
        GROUP BY CUBE(STATUS, CHANNEL)
        ORDER BY STATUS NULLS LAST, CHANNEL NULLS LAST
    """)
    print("  CUBE (STATUS, CHANNEL) - first 15 rows:")
    df_cube.show(15)

    df_cube.write.mode("overwrite").save_as_table("SP_CUBE_RESULT", table_type="temporary")


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2.3: JOIN OPERATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def sp_order_enrichment(session: Session):
    """3-way inner join: orders + customers + products."""
    print("\n--- SP_ORDER_ENRICHMENT ---")
    df_orders = session.table("ORDERS")
    df_customers = session.table("CUSTOMERS")
    df_products = session.table("PRODUCTS")

    # Flatten order items to get product_id for joining
    df_items = session.sql("""
        SELECT O.ORDER_ID, O.CUSTOMER_ID, O.ORDER_DATE, O.STATUS, O.TOTAL,
               F.VALUE:product_id::INT AS PRODUCT_ID,
               F.VALUE:qty::INT AS QTY,
               F.VALUE:price::FLOAT AS ITEM_PRICE
        FROM ORDERS O,
             LATERAL FLATTEN(INPUT => O.ITEMS) F
    """)

    # 3-way join
    df_enriched = df_items.join(
        df_customers, df_items["CUSTOMER_ID"] == df_customers["CUSTOMER_ID"]
    ).join(
        df_products, df_items["PRODUCT_ID"] == df_products["PRODUCT_ID"]
    ).select(
        df_items["ORDER_ID"],
        df_customers["FIRST_NAME"],
        df_customers["LAST_NAME"],
        df_customers["SEGMENT"],
        df_products["NAME"].alias("PRODUCT_NAME"),
        df_products["CATEGORY"],
        df_items["QTY"],
        df_items["ITEM_PRICE"],
        df_items["ORDER_DATE"]
    )

    print(f"  3-way join result: {df_enriched.count():,} rows")
    print("  Sample enriched orders:")
    df_enriched.show(5)

    df_enriched.write.mode("overwrite").save_as_table("SP_ORDER_ENRICHMENT_RESULT", table_type="temporary")


def sp_left_join_analysis(session: Session):
    """Left join to find customers with no orders."""
    print("\n--- SP_LEFT_JOIN_ANALYSIS ---")
    df_customers = session.table("CUSTOMERS")
    df_orders = session.table("ORDERS")

    # Get distinct customer IDs who have orders
    df_order_custs = df_orders.select("CUSTOMER_ID").distinct()

    # Left join
    df_left = df_customers.join(
        df_order_custs,
        df_customers["CUSTOMER_ID"] == df_order_custs["CUSTOMER_ID"],
        "left"
    ).select(
        df_customers["CUSTOMER_ID"],
        df_customers["FIRST_NAME"],
        df_customers["SEGMENT"],
        df_order_custs["CUSTOMER_ID"].alias("HAS_ORDER")
    )

    df_no_orders = df_left.filter(is_null(col("HAS_ORDER")))
    print(f"  Total customers: {df_customers.count():,}")
    print(f"  Customers with orders: {df_order_custs.count():,}")
    print(f"  Customers WITHOUT orders: {df_no_orders.count():,}")
    print("\n  Sample customers without orders:")
    df_no_orders.show(5)

    df_no_orders.write.mode("overwrite").save_as_table("SP_LEFT_JOIN_RESULT", table_type="temporary")


def sp_anti_join(session: Session):
    """Anti-join to find orphan records."""
    print("\n--- SP_ANTI_JOIN ---")
    df_orders = session.table("ORDERS")
    df_customers = session.table("CUSTOMERS")

    # Find orders with customer_ids that don't exist in customers table
    df_orphan = df_orders.join(
        df_customers,
        df_orders["CUSTOMER_ID"] == df_customers["CUSTOMER_ID"],
        "left_anti"
    )
    print(f"  Orphan orders (customer not found): {df_orphan.count()}")

    # Find products in orders that don't exist in products table
    df_order_products = session.sql("""
        SELECT DISTINCT F.VALUE:product_id::INT AS PRODUCT_ID
        FROM ORDERS, LATERAL FLATTEN(INPUT => ITEMS) F
    """)
    df_products = session.table("PRODUCTS")
    
    df_orphan_products = df_order_products.join(
        df_products,
        df_order_products["PRODUCT_ID"] == df_products["PRODUCT_ID"],
        "left_anti"
    )
    print(f"  Orphan product IDs in orders: {df_orphan_products.count()}")
    if df_orphan_products.count() > 0:
        df_orphan_products.show(5)


def sp_self_join(session: Session):
    """Self-join employees to build org hierarchy."""
    print("\n--- SP_SELF_JOIN ---")

    # Use SQL for self-join (cleaner for self-referencing)
    df_hierarchy = session.sql("""
        SELECT 
            E.EMPLOYEE_ID,
            E.NAME AS EMPLOYEE_NAME,
            E.DEPARTMENT,
            E.TITLE,
            M.NAME AS MANAGER_NAME,
            M.DEPARTMENT AS MANAGER_DEPT
        FROM EMPLOYEES E
        LEFT JOIN EMPLOYEES M ON E.MANAGER_ID = M.EMPLOYEE_ID
    """)

    print(f"  Employee hierarchy: {df_hierarchy.count()} rows")
    print("  Sample org structure:")
    df_hierarchy.filter(is_not_null(col("MANAGER_NAME"))).show(10)

    # Count direct reports per manager
    df_reports = df_hierarchy.filter(is_not_null(col("MANAGER_NAME"))) \
        .group_by("MANAGER_NAME") \
        .agg(count("EMPLOYEE_ID").alias("DIRECT_REPORTS")) \
        .sort(col("DIRECT_REPORTS").desc())
    print("\n  Managers with most direct reports:")
    df_reports.show(5)

    df_hierarchy.write.mode("overwrite").save_as_table("SP_SELF_JOIN_RESULT", table_type="temporary")


def sp_cross_join(session: Session):
    """Cross join for all product-warehouse combinations."""
    print("\n--- SP_CROSS_JOIN ---")
    df_products = session.table("PRODUCTS").select("PRODUCT_ID", "NAME", "CATEGORY").limit(10)
    df_warehouses = session.sql("SELECT DISTINCT WAREHOUSE_ID FROM INVENTORY_SNAPSHOTS")

    # Cross join: every product in every warehouse
    df_cross = df_products.cross_join(df_warehouses)
    print(f"  Products: {df_products.count()}, Warehouses: {df_warehouses.count()}")
    print(f"  Cross join result: {df_cross.count()} rows (product x warehouse)")
    print("  Sample combinations:")
    df_cross.show(10)


def sp_asof_join(session: Session):
    """Temporal join for point-in-time inventory lookups."""
    print("\n--- SP_ASOF_JOIN (simulated) ---")
    # ASOF join using window functions to find closest inventory snapshot
    df_result = session.sql("""
        WITH order_dates AS (
            SELECT DISTINCT ORDER_DATE, 
                   F.VALUE:product_id::INT AS PRODUCT_ID
            FROM ORDERS, LATERAL FLATTEN(INPUT => ITEMS) F
            LIMIT 100
        ),
        inventory_ranked AS (
            SELECT od.ORDER_DATE, od.PRODUCT_ID,
                   i.SNAPSHOT_DATE, i.QUANTITY_AVAILABLE, i.WAREHOUSE_ID,
                   ROW_NUMBER() OVER (
                       PARTITION BY od.ORDER_DATE, od.PRODUCT_ID
                       ORDER BY ABS(DATEDIFF('day', i.SNAPSHOT_DATE, od.ORDER_DATE))
                   ) AS RN
            FROM order_dates od
            JOIN INVENTORY_SNAPSHOTS i ON od.PRODUCT_ID = i.PRODUCT_ID
        )
        SELECT ORDER_DATE, PRODUCT_ID, SNAPSHOT_DATE, QUANTITY_AVAILABLE, WAREHOUSE_ID
        FROM inventory_ranked
        WHERE RN = 1
        ORDER BY ORDER_DATE DESC
    """)
    print(f"  ASOF join (point-in-time inventory): {df_result.count()} rows")
    print("  Sample results:")
    df_result.show(10)


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2.4: WINDOW FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def sp_ranking(session: Session):
    """ROW_NUMBER, RANK, DENSE_RANK, NTILE for customer segmentation."""
    print("\n--- SP_RANKING ---")
    # Rank customers by total spend
    df_spend = session.sql("""
        SELECT CUSTOMER_ID, SUM(TOTAL) AS TOTAL_SPEND, COUNT(*) AS ORDER_COUNT
        FROM ORDERS GROUP BY CUSTOMER_ID
    """)

    window = Window.order_by(col("TOTAL_SPEND").desc())
    df_ranked = df_spend.select(
        col("CUSTOMER_ID"),
        col("TOTAL_SPEND"),
        col("ORDER_COUNT"),
        row_number().over(window).alias("ROW_NUM"),
        rank().over(window).alias("RANK"),
        dense_rank().over(window).alias("DENSE_RANK"),
        ntile(lit(4)).over(window).alias("QUARTILE")
    )

    print("  Customer spend ranking (top 10):")
    df_ranked.sort(col("ROW_NUM")).show(10)

    # Segment assignment based on quartile
    df_segmented = df_ranked.select(
        col("CUSTOMER_ID"),
        col("TOTAL_SPEND"),
        when(col("QUARTILE") == 1, "Platinum")
        .when(col("QUARTILE") == 2, "Gold")
        .when(col("QUARTILE") == 3, "Silver")
        .otherwise("Bronze").alias("SPEND_TIER")
    )
    print("\n  Tier distribution:")
    df_segmented.group_by("SPEND_TIER").agg(
        count("CUSTOMER_ID").alias("CUSTOMER_COUNT"),
        avg("TOTAL_SPEND").alias("AVG_SPEND")
    ).sort("SPEND_TIER").show()

    df_ranked.write.mode("overwrite").save_as_table("SP_RANKING_RESULT", table_type="temporary")


def sp_running_totals(session: Session):
    """Running sum, avg, count of orders per customer."""
    print("\n--- SP_RUNNING_TOTALS ---")
    df = session.table("ORDERS").filter(col("CUSTOMER_ID") <= 10)  # Limit for readability

    window = Window.partition_by("CUSTOMER_ID").order_by("ORDER_DATE") \
        .rows_between(Window.UNBOUNDED_PRECEDING, Window.CURRENT_ROW)

    df_running = df.select(
        col("CUSTOMER_ID"),
        col("ORDER_DATE"),
        col("TOTAL"),
        sf_sum("TOTAL").over(window).alias("RUNNING_TOTAL"),
        avg("TOTAL").over(window).alias("RUNNING_AVG"),
        count("ORDER_ID").over(window).alias("RUNNING_COUNT")
    ).sort("CUSTOMER_ID", "ORDER_DATE")

    print("  Running totals for customers 1-10:")
    df_running.show(15)

    df_running.write.mode("overwrite").save_as_table("SP_RUNNING_TOTALS_RESULT", table_type="temporary")


def sp_lag_lead(session: Session):
    """Compare current vs previous order, next expected order."""
    print("\n--- SP_LAG_LEAD ---")
    df = session.table("ORDERS").filter(col("CUSTOMER_ID") <= 5)

    window = Window.partition_by("CUSTOMER_ID").order_by("ORDER_DATE")

    df_lag_lead = df.select(
        col("CUSTOMER_ID"),
        col("ORDER_DATE"),
        col("TOTAL"),
        lag(col("ORDER_DATE"), 1).over(window).alias("PREV_ORDER_DATE"),
        lag(col("TOTAL"), 1).over(window).alias("PREV_TOTAL"),
        lead(col("ORDER_DATE"), 1).over(window).alias("NEXT_ORDER_DATE"),
        lead(col("TOTAL"), 1).over(window).alias("NEXT_TOTAL")
    ).sort("CUSTOMER_ID", "ORDER_DATE")

    # Calculate days between orders
    df_with_gap = df_lag_lead.select(
        col("CUSTOMER_ID"),
        col("ORDER_DATE"),
        col("TOTAL"),
        col("PREV_ORDER_DATE"),
        datediff("day", col("PREV_ORDER_DATE"), col("ORDER_DATE")).alias("DAYS_SINCE_PREV"),
        (col("TOTAL") - col("PREV_TOTAL")).alias("TOTAL_CHANGE")
    )

    print("  Order comparison with LAG/LEAD:")
    df_with_gap.show(15)

    df_with_gap.write.mode("overwrite").save_as_table("SP_LAG_LEAD_RESULT", table_type="temporary")


def sp_first_last(session: Session):
    """First/last order per customer, first/last event per session."""
    print("\n--- SP_FIRST_LAST ---")
    df = session.table("ORDERS")

    window = Window.partition_by("CUSTOMER_ID").order_by("ORDER_DATE")
    window_desc = Window.partition_by("CUSTOMER_ID").order_by(col("ORDER_DATE").desc())

    df_first_last = df.select(
        col("CUSTOMER_ID"),
        col("ORDER_ID"),
        col("ORDER_DATE"),
        col("TOTAL"),
        first_value(col("ORDER_DATE")).over(window).alias("FIRST_ORDER_DATE"),
        first_value(col("TOTAL")).over(window).alias("FIRST_ORDER_TOTAL"),
        first_value(col("ORDER_DATE")).over(window_desc).alias("LAST_ORDER_DATE"),
        first_value(col("TOTAL")).over(window_desc).alias("LAST_ORDER_TOTAL")
    ).filter(col("CUSTOMER_ID") <= 5).sort("CUSTOMER_ID", "ORDER_DATE")

    print("  First/Last order per customer:")
    df_first_last.show(15)

    # Session-level: first and last event per session
    df_events = session.table("EVENTS").filter(col("SESSION_ID").in_(
        "sess_1", "sess_2", "sess_3", "sess_4", "sess_5"
    ))
    window_sess = Window.partition_by("SESSION_ID").order_by("TIMESTAMP")
    window_sess_desc = Window.partition_by("SESSION_ID").order_by(col("TIMESTAMP").desc())

    df_session = df_events.select(
        col("SESSION_ID"),
        col("EVENT_TYPE"),
        col("TIMESTAMP"),
        first_value(col("EVENT_TYPE")).over(window_sess).alias("FIRST_EVENT"),
        first_value(col("EVENT_TYPE")).over(window_sess_desc).alias("LAST_EVENT")
    )
    print("\n  First/Last event per session:")
    df_session.show(10)


def sp_moving_averages(session: Session):
    """7-day, 30-day, 90-day moving averages of daily revenue."""
    print("\n--- SP_MOVING_AVERAGES ---")
    
    df_daily = session.sql("""
        SELECT ORDER_DATE, SUM(TOTAL) AS DAILY_REVENUE, COUNT(*) AS NUM_ORDERS
        FROM ORDERS GROUP BY ORDER_DATE ORDER BY ORDER_DATE
    """)

    # Define windows for different periods
    window_7d = Window.order_by("ORDER_DATE").rows_between(-6, Window.CURRENT_ROW)
    window_30d = Window.order_by("ORDER_DATE").rows_between(-29, Window.CURRENT_ROW)
    window_90d = Window.order_by("ORDER_DATE").rows_between(-89, Window.CURRENT_ROW)

    df_ma = df_daily.select(
        col("ORDER_DATE"),
        col("DAILY_REVENUE"),
        sf_round(avg("DAILY_REVENUE").over(window_7d), 2).alias("MA_7D"),
        sf_round(avg("DAILY_REVENUE").over(window_30d), 2).alias("MA_30D"),
        sf_round(avg("DAILY_REVENUE").over(window_90d), 2).alias("MA_90D")
    ).sort(col("ORDER_DATE").desc())

    print("  Moving averages (7d, 30d, 90d) - last 15 days:")
    df_ma.show(15)

    df_ma.write.mode("overwrite").save_as_table("SP_MOVING_AVG_RESULT", table_type="temporary")
    print(f"  Result saved: SP_MOVING_AVG_RESULT ({df_ma.count()} rows)")


def sp_percentiles(session: Session):
    """Compute percentile distributions for order values."""
    print("\n--- SP_PERCENTILES ---")
    
    df_pctl = session.sql("""
        SELECT 
            PERCENTILE_CONT(0.10) WITHIN GROUP (ORDER BY TOTAL) AS P10,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY TOTAL) AS P25,
            PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY TOTAL) AS P50_MEDIAN,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY TOTAL) AS P75,
            PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY TOTAL) AS P90,
            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY TOTAL) AS P95,
            PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY TOTAL) AS P99,
            AVG(TOTAL) AS MEAN,
            STDDEV(TOTAL) AS STDDEV
        FROM ORDERS
    """)
    print("  Order value distribution:")
    df_pctl.show()

    # Per-channel percentiles
    df_channel_pctl = session.sql("""
        SELECT CHANNEL,
            COUNT(*) AS N,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY TOTAL) AS P25,
            PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY TOTAL) AS MEDIAN,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY TOTAL) AS P75,
            AVG(TOTAL) AS MEAN
        FROM ORDERS
        GROUP BY CHANNEL
        ORDER BY MEDIAN DESC
    """)
    print("\n  Per-channel percentiles:")
    df_channel_pctl.show()


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2.5: SEMI-STRUCTURED DATA PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def sp_flatten_address(session: Session):
    """Flatten VARIANT address JSON into columns."""
    print("\n--- SP_FLATTEN_ADDRESS ---")
    df = session.table("CUSTOMERS")

    df_flat = df.select(
        col("CUSTOMER_ID"),
        col("FIRST_NAME"),
        col("ADDRESS_JSON")["street"].cast(StringType()).alias("STREET"),
        col("ADDRESS_JSON")["city"].cast(StringType()).alias("CITY"),
        col("ADDRESS_JSON")["state"].cast(StringType()).alias("STATE"),
        col("ADDRESS_JSON")["zip"].cast(StringType()).alias("ZIP_CODE")
    )

    print("  Flattened address JSON:")
    df_flat.show(5)

    # Aggregate by city
    df_by_city = df_flat.group_by("CITY").agg(
        count("CUSTOMER_ID").alias("CUSTOMER_COUNT")
    ).sort(col("CUSTOMER_COUNT").desc())
    print("\n  Customers by city:")
    df_by_city.show(10)

    df_flat.write.mode("overwrite").save_as_table("SP_FLATTEN_ADDRESS_RESULT", table_type="temporary")


def sp_flatten_order_items(session: Session):
    """Flatten VARIANT items array into rows."""
    print("\n--- SP_FLATTEN_ORDER_ITEMS ---")

    df_flat = session.sql("""
        SELECT 
            O.ORDER_ID,
            O.CUSTOMER_ID,
            O.ORDER_DATE,
            F.INDEX AS ITEM_INDEX,
            F.VALUE:product_id::INT AS PRODUCT_ID,
            F.VALUE:qty::INT AS QUANTITY,
            F.VALUE:price::FLOAT AS UNIT_PRICE,
            F.VALUE:qty::INT * F.VALUE:price::FLOAT AS LINE_TOTAL
        FROM ORDERS O,
             LATERAL FLATTEN(INPUT => O.ITEMS) F
        ORDER BY O.ORDER_ID, F.INDEX
    """)

    print(f"  Flattened order items: {df_flat.count():,} rows (from 50,000 orders)")
    print("  Sample flattened items:")
    df_flat.show(10)

    # Summary stats
    df_stats = df_flat.agg(
        count("*").alias("TOTAL_LINE_ITEMS"),
        avg("QUANTITY").alias("AVG_QTY"),
        avg("UNIT_PRICE").alias("AVG_PRICE"),
        sf_sum("LINE_TOTAL").alias("GROSS_REVENUE")
    )
    print("\n  Line item statistics:")
    df_stats.show()

    df_flat.limit(10000).write.mode("overwrite").save_as_table(
        "SP_FLATTEN_ITEMS_RESULT", table_type="temporary"
    )


def sp_parse_preferences(session: Session):
    """Extract nested preferences fields."""
    print("\n--- SP_PARSE_PREFERENCES ---")
    df = session.table("CUSTOMERS")

    df_prefs = df.select(
        col("CUSTOMER_ID"),
        col("SEGMENT"),
        col("PREFERENCES")["newsletter"].cast(BooleanType()).alias("NEWSLETTER"),
        col("PREFERENCES")["sms_alerts"].cast(BooleanType()).alias("SMS_ALERTS"),
        col("PREFERENCES")["preferred_channel"].cast(StringType()).alias("PREF_CHANNEL"),
        col("PREFERENCES")["language"].cast(StringType()).alias("LANGUAGE")
    )

    print("  Parsed preferences:")
    df_prefs.show(5)

    # Aggregate by preference
    df_by_channel = df_prefs.group_by("PREF_CHANNEL").agg(
        count("CUSTOMER_ID").alias("COUNT")
    ).sort(col("COUNT").desc())
    print("\n  Distribution by preferred channel:")
    df_by_channel.show()

    df_by_lang = df_prefs.group_by("LANGUAGE").agg(
        count("CUSTOMER_ID").alias("COUNT")
    ).sort(col("COUNT").desc())
    print("  Distribution by language:")
    df_by_lang.show()

    # Newsletter opt-in by segment
    df_newsletter = df_prefs.group_by("SEGMENT", "NEWSLETTER").agg(
        count("CUSTOMER_ID").alias("COUNT")
    ).sort("SEGMENT", "NEWSLETTER")
    print("  Newsletter opt-in by segment:")
    df_newsletter.show()

    df_prefs.write.mode("overwrite").save_as_table("SP_PREFERENCES_RESULT", table_type="temporary")


def sp_array_operations(session: Session):
    """Array contains, size, intersection, flatten tags."""
    print("\n--- SP_ARRAY_OPERATIONS ---")
    df = session.table("PRODUCTS")

    # Array size
    df_array = df.select(
        col("PRODUCT_ID"),
        col("NAME"),
        col("TAGS"),
        array_size(col("TAGS")).alias("TAG_COUNT")
    )
    print("  Products with tag arrays:")
    df_array.show(5)

    # Array contains
    df_popular = session.sql("""
        SELECT PRODUCT_ID, NAME, CATEGORY, TAGS
        FROM PRODUCTS
        WHERE ARRAY_CONTAINS('popular'::VARIANT, TAGS)
    """)
    print(f"\n  Products with 'popular' tag: {df_popular.count()}")
    df_popular.show(5)

    # Flatten tags to rows
    df_tags_flat = session.sql("""
        SELECT PRODUCT_ID, NAME, F.VALUE::STRING AS TAG
        FROM PRODUCTS, LATERAL FLATTEN(INPUT => TAGS) F
    """)
    print(f"\n  Flattened tags: {df_tags_flat.count()} rows")

    # Tag frequency
    df_tag_freq = df_tags_flat.group_by("TAG").agg(
        count("PRODUCT_ID").alias("PRODUCT_COUNT")
    ).sort(col("PRODUCT_COUNT").desc())
    print("  Tag frequency:")
    df_tag_freq.show()


def sp_variant_queries(session: Session):
    """GET_PATH, LATERAL FLATTEN, type checking."""
    print("\n--- SP_VARIANT_QUERIES ---")

    # GET_PATH for nested access
    df_nested = session.sql("""
        SELECT CUSTOMER_ID,
               ADDRESS_JSON,
               GET_PATH(ADDRESS_JSON, 'city')::STRING AS CITY,
               GET_PATH(ADDRESS_JSON, 'state')::STRING AS STATE,
               TYPEOF(ADDRESS_JSON) AS JSON_TYPE,
               TYPEOF(GET_PATH(ADDRESS_JSON, 'zip')) AS ZIP_TYPE
        FROM CUSTOMERS
        LIMIT 5
    """)
    print("  GET_PATH and TYPEOF:")
    df_nested.show()

    # LATERAL FLATTEN on event properties
    df_event_props = session.sql("""
        SELECT EVENT_ID, EVENT_TYPE,
               F.KEY AS PROP_KEY,
               F.VALUE::STRING AS PROP_VALUE,
               TYPEOF(F.VALUE) AS VALUE_TYPE
        FROM EVENTS,
             LATERAL FLATTEN(INPUT => PROPERTIES) F
        LIMIT 20
    """)
    print("\n  LATERAL FLATTEN on event properties:")
    df_event_props.show(10)

    # Type checking across variant fields
    df_types = session.sql("""
        SELECT 
            TYPEOF(PREFERENCES) AS PREF_TYPE,
            TYPEOF(PREFERENCES:newsletter) AS NEWSLETTER_TYPE,
            TYPEOF(PREFERENCES:language) AS LANG_TYPE,
            TYPEOF(ADDRESS_JSON:zip) AS ZIP_TYPE
        FROM CUSTOMERS
        LIMIT 5
    """)
    print("\n  Type inspection:")
    df_types.show()


def sp_json_to_table(session: Session):
    """Convert JSON array to relational table structure."""
    print("\n--- SP_JSON_TO_TABLE ---")

    # Read JSON from stage and convert to relational format
    df_json = session.read.json("@JSON_STAGE/events_batch_01.json")
    print(f"  Raw JSON rows: {df_json.count()}")
    print("  JSON schema:")
    for f in df_json.schema.fields:
        print(f"    {f.name}: {f.datatype}")

    # Convert to relational columns
    df_relational = df_json.select(
        col("$1")["event_id"].cast(IntegerType()).alias("EVENT_ID"),
        col("$1")["user_id"].cast(IntegerType()).alias("USER_ID"),
        col("$1")["session_id"].cast(StringType()).alias("SESSION_ID"),
        col("$1")["event_type"].cast(StringType()).alias("EVENT_TYPE"),
        col("$1")["page"].cast(StringType()).alias("PAGE"),
        col("$1")["device_type"].cast(StringType()).alias("DEVICE_TYPE"),
        col("$1")["browser"].cast(StringType()).alias("BROWSER"),
        col("$1")["timestamp"].cast(TimestampType()).alias("TIMESTAMP")
    )

    print(f"\n  Relational result: {df_relational.count()} rows")
    print("  Sample relational data:")
    df_relational.show(5)

    df_relational.write.mode("overwrite").save_as_table("SP_JSON_TO_TABLE_RESULT", table_type="temporary")
    print(f"  Result saved: SP_JSON_TO_TABLE_RESULT")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_phase2(session: Session = None):
    """Execute all Phase 2 DataFrame operations."""
    start = time.time()
    
    if session is None:
        session = create_session()
        create_tables(session)
        create_stages_and_files(session)

    print("\n" + "=" * 70)
    print("  PHASE 2: DATAFRAME FUNDAMENTALS")
    print("=" * 70)

    # Phase 2.1: Basic Operations
    print("\n" + "-" * 70)
    print("  Phase 2.1: Basic DataFrame Operations")
    print("-" * 70)
    sp_read_table(session)
    sp_select_transform(session)
    sp_filter_customers(session)
    sp_sort_orders(session)
    sp_limit_sample(session)
    sp_column_operations(session)

    # Phase 2.2: Aggregations
    print("\n" + "-" * 70)
    print("  Phase 2.2: Aggregation Operations")
    print("-" * 70)
    sp_customer_aggregates(session)
    sp_order_daily_summary(session)
    sp_product_category_stats(session)
    sp_pivot_orders_by_channel(session)
    sp_unpivot_metrics(session)
    sp_cube_rollup(session)

    # Phase 2.3: Joins
    print("\n" + "-" * 70)
    print("  Phase 2.3: Join Operations")
    print("-" * 70)
    sp_order_enrichment(session)
    sp_left_join_analysis(session)
    sp_anti_join(session)
    sp_self_join(session)
    sp_cross_join(session)
    sp_asof_join(session)

    # Phase 2.4: Window Functions
    print("\n" + "-" * 70)
    print("  Phase 2.4: Window Functions")
    print("-" * 70)
    sp_ranking(session)
    sp_running_totals(session)
    sp_lag_lead(session)
    sp_first_last(session)
    sp_moving_averages(session)
    sp_percentiles(session)

    # Phase 2.5: Semi-Structured Data
    print("\n" + "-" * 70)
    print("  Phase 2.5: Semi-Structured Data Processing")
    print("-" * 70)
    sp_flatten_address(session)
    sp_flatten_order_items(session)
    sp_parse_preferences(session)
    sp_array_operations(session)
    sp_variant_queries(session)
    sp_json_to_table(session)

    elapsed = time.time() - start
    print("\n" + "=" * 70)
    print(f"  PHASE 2 COMPLETE - {elapsed:.1f}s")
    print(f"  30+ DataFrame operations executed successfully")
    print("=" * 70)

    return session


if __name__ == "__main__":
    session = run_phase2()
    session.close()
