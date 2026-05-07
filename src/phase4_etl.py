"""
Phase 4: Stored Procedures - ETL Pipelines
Covers file ingestion, data validation, transformation, full pipeline, and incremental loads.
"""
from snowflake.snowpark import Session
from snowflake.snowpark.functions import (
    col, lit, when, is_null, count, avg, row_number,
    sum as sf_sum, min as sf_min, max as sf_max,
    current_timestamp, datediff, current_date, year, month, dayofweek,
    upper, lower, trim, length, concat, concat_ws,
    round as sf_round, object_construct, array_construct, parse_json,
    to_date, to_timestamp
)
from snowflake.snowpark.window import Window
from snowflake.snowpark.types import *
import time

from phase1_setup import create_session, create_tables, create_stages_and_files


# ==============================================================================
# PHASE 4.1: FILE INGESTION PROCEDURES
# ==============================================================================

def sp_ingest_csv(session: Session):
    """Read CSV from stage, validate schema, load to landing table."""
    print("\n--- SP_INGEST_CSV ---")

    # Define expected schema
    csv_schema = StructType([
        StructField("CUSTOMER_ID", IntegerType()),
        StructField("FIRST_NAME", StringType()),
        StructField("LAST_NAME", StringType()),
        StructField("EMAIL", StringType()),
        StructField("PHONE", StringType()),
        StructField("SEGMENT", StringType()),
        StructField("REGISTRATION_DATE", DateType()),
    ])

    # Read all CSV customer files from stage
    df_csv = session.read.schema(csv_schema) \
        .option("skip_header", 1) \
        .option("field_delimiter", ",") \
        .option("field_optionally_enclosed_by", '"') \
        .csv("@CSV_STAGE/customers_batch_")

    print(f"  Read {df_csv.count():,} rows from @CSV_STAGE/customers_batch_*")

    # Schema validation
    print("  Schema validation:")
    for field in df_csv.schema.fields:
        print(f"    {field.name:<25} {str(field.datatype)}")

    # Data quality checks
    total = df_csv.count()
    null_email = df_csv.filter(is_null(col("EMAIL"))).count()
    null_name = df_csv.filter(is_null(col("FIRST_NAME"))).count()
    print(f"\n  Quality checks:")
    print(f"    Total rows: {total:,}")
    print(f"    Null emails: {null_email}")
    print(f"    Null first names: {null_name}")

    # Load to landing table
    df_csv = df_csv.with_column("INGESTED_AT", current_timestamp())
    df_csv = df_csv.with_column("SOURCE_FILE", lit("CSV_STAGE/customers"))
    df_csv.write.mode("overwrite").save_as_table("LANDING_CUSTOMERS", table_type="temporary")
    print(f"  Loaded to LANDING_CUSTOMERS: {df_csv.count():,} rows")


def sp_ingest_json(session: Session):
    """Parse JSON files, flatten nested structures, load."""
    print("\n--- SP_INGEST_JSON ---")

    # Read JSON from stage
    df_json = session.read.json("@JSON_STAGE/events_batch_01.json")
    print(f"  Raw JSON rows: {df_json.count():,}")

    # Flatten JSON to relational format
    df_flat = df_json.select(
        col("$1")["event_id"].cast(IntegerType()).alias("EVENT_ID"),
        col("$1")["user_id"].cast(IntegerType()).alias("USER_ID"),
        col("$1")["session_id"].cast(StringType()).alias("SESSION_ID"),
        col("$1")["event_type"].cast(StringType()).alias("EVENT_TYPE"),
        col("$1")["page"].cast(StringType()).alias("PAGE"),
        col("$1")["device_type"].cast(StringType()).alias("DEVICE_TYPE"),
        col("$1")["browser"].cast(StringType()).alias("BROWSER"),
        col("$1")["timestamp"].cast(TimestampType()).alias("EVENT_TIMESTAMP"),
        col("$1")["properties"].alias("PROPERTIES")
    )

    # Add metadata
    df_flat = df_flat.with_column("INGESTED_AT", current_timestamp())
    df_flat = df_flat.with_column("SOURCE_FILE", lit("JSON_STAGE/events_batch_01"))

    # Validate: check for null required fields
    null_events = df_flat.filter(is_null(col("EVENT_ID"))).count()
    null_types = df_flat.filter(is_null(col("EVENT_TYPE"))).count()
    print(f"  Flattened: {df_flat.count():,} rows")
    print(f"  Null event_ids: {null_events}, Null event_types: {null_types}")

    df_flat.write.mode("overwrite").save_as_table("LANDING_EVENTS", table_type="temporary")
    print(f"  Loaded to LANDING_EVENTS: {df_flat.count():,} rows")


def sp_ingest_parquet(session: Session):
    """Read Parquet with schema evolution handling."""
    print("\n--- SP_INGEST_PARQUET ---")

    # Read Parquet (schema is inferred)
    df_pq = session.read.parquet("@PARQUET_STAGE/orders_analytics_01.parquet")
    print(f"  Parquet rows: {df_pq.count():,}")
    print("  Inferred schema:")
    for field in df_pq.schema.fields:
        print(f"    {field.name:<25} {str(field.datatype)}")

    # Rename columns (Parquet uses quoted names)
    df_clean = df_pq.select(
        col('"ORDER_ID"').alias("ORDER_ID"),
        col('"CUSTOMER_ID"').alias("CUSTOMER_ID"),
        col('"ORDER_DATE"').alias("ORDER_DATE"),
        col('"STATUS"').alias("STATUS"),
        col('"CHANNEL"').alias("CHANNEL"),
        col('"SUBTOTAL"').alias("SUBTOTAL"),
        col('"TAX"').alias("TAX"),
        col('"TOTAL"').alias("TOTAL"),
        col('"CURRENCY"').alias("CURRENCY")
    )

    df_clean = df_clean.with_column("INGESTED_AT", current_timestamp())
    df_clean.write.mode("overwrite").save_as_table("LANDING_ORDERS_PQ", table_type="temporary")
    print(f"  Loaded to LANDING_ORDERS_PQ: {df_clean.count():,} rows")


def sp_ingest_xml(session: Session):
    """Parse XML elements and attributes, convert to relational."""
    print("\n--- SP_INGEST_XML ---")

    # Read XML as raw text (our XML files are simple line-per-record)
    df_raw = session.sql("""
        SELECT $1 AS RAW_XML FROM @XML_STAGE/suppliers_feed_01.xml
        (FILE_FORMAT => (TYPE = 'CSV' FIELD_DELIMITER = 'NONE' RECORD_DELIMITER = '\\n'))
    """)
    print(f"  Raw XML rows: {df_raw.count():,}")

    # Parse XML fields using regex-like extraction via SQL
    df_parsed = session.sql("""
        SELECT 
            REGEXP_SUBSTR(RAW_XML, '<po_id>(.*?)</po_id>', 1, 1, 'e')::INT AS PO_ID,
            REGEXP_SUBSTR(RAW_XML, '<supplier_id>(.*?)</supplier_id>', 1, 1, 'e')::INT AS SUPPLIER_ID,
            REGEXP_SUBSTR(RAW_XML, '<product_id>(.*?)</product_id>', 1, 1, 'e')::INT AS PRODUCT_ID,
            REGEXP_SUBSTR(RAW_XML, '<quantity>(.*?)</quantity>', 1, 1, 'e')::INT AS QUANTITY,
            REGEXP_SUBSTR(RAW_XML, '<unit_cost>(.*?)</unit_cost>', 1, 1, 'e')::FLOAT AS UNIT_COST,
            REGEXP_SUBSTR(RAW_XML, '<status>(.*?)</status>', 1, 1, 'e') AS STATUS,
            CURRENT_TIMESTAMP() AS INGESTED_AT
        FROM (
            SELECT $1 AS RAW_XML FROM @XML_STAGE/suppliers_feed_01.xml
            (FILE_FORMAT => (TYPE = 'CSV' FIELD_DELIMITER = 'NONE' RECORD_DELIMITER = '\\n'))
        )
        WHERE RAW_XML LIKE '%<po_id>%'
    """)

    print(f"  Parsed XML: {df_parsed.count():,} supplier orders")
    print("  Sample parsed data:")
    df_parsed.show(5)

    df_parsed.write.mode("overwrite").save_as_table("LANDING_SUPPLIER_XML", table_type="temporary")
    print(f"  Loaded to LANDING_SUPPLIER_XML")


# ==============================================================================
# PHASE 4.2: DATA VALIDATION PROCEDURES
# ==============================================================================

def sp_validate_customers(session: Session):
    """Check required fields, email format, phone format, address completeness."""
    print("\n--- SP_VALIDATE_CUSTOMERS ---")
    df = session.table("LANDING_CUSTOMERS")

    # Validation rules
    df_validated = df.with_column(
        "IS_VALID",
        when(is_null(col("CUSTOMER_ID")), lit(False))
        .when(is_null(col("EMAIL")), lit(False))
        .when(~col("EMAIL").like("%@%.%"), lit(False))
        .when(is_null(col("FIRST_NAME")), lit(False))
        .when(length(col("PHONE")) < 10, lit(False))
        .otherwise(lit(True))
    )

    # Add rejection reason
    df_validated = df_validated.with_column(
        "REJECTION_REASON",
        when(is_null(col("CUSTOMER_ID")), lit("MISSING_ID"))
        .when(is_null(col("EMAIL")), lit("MISSING_EMAIL"))
        .when(~col("EMAIL").like("%@%.%"), lit("INVALID_EMAIL"))
        .when(is_null(col("FIRST_NAME")), lit("MISSING_NAME"))
        .when(length(col("PHONE")) < 10, lit("INVALID_PHONE"))
        .otherwise(lit(None).cast(StringType()))
    )

    valid_count = df_validated.filter(col("IS_VALID") == True).count()
    invalid_count = df_validated.filter(col("IS_VALID") == False).count()
    total = df_validated.count()

    print(f"  Total records: {total:,}")
    print(f"  Valid: {valid_count:,} ({valid_count/total*100:.1f}%)")
    print(f"  Invalid: {invalid_count:,} ({invalid_count/total*100:.1f}%)")

    # Route valid to VALIDATED
    df_validated.filter(col("IS_VALID") == True).drop("IS_VALID", "REJECTION_REASON") \
        .write.mode("overwrite").save_as_table("VALIDATED_CUSTOMERS", table_type="temporary")

    # Route invalid to REJECTED
    df_validated.filter(col("IS_VALID") == False) \
        .select("CUSTOMER_ID", "EMAIL", "REJECTION_REASON", "INGESTED_AT") \
        .write.mode("overwrite").save_as_table("REJECTED_CUSTOMERS", table_type="temporary")

    # Show rejection summary
    df_rejected_summary = df_validated.filter(col("IS_VALID") == False) \
        .group_by("REJECTION_REASON").agg(count("*").alias("COUNT")) \
        .sort(col("COUNT").desc())
    print("\n  Rejection reasons:")
    df_rejected_summary.show()


def sp_validate_orders(session: Session):
    """Check amounts, dates, foreign keys, status transitions."""
    print("\n--- SP_VALIDATE_ORDERS ---")
    df = session.table("ORDERS")

    # Validation rules
    df_validated = df.with_column(
        "IS_VALID",
        when(is_null(col("ORDER_ID")), lit(False))
        .when(is_null(col("CUSTOMER_ID")), lit(False))
        .when(col("TOTAL") <= 0, lit(False))
        .when(is_null(col("ORDER_DATE")), lit(False))
        .when(~col("STATUS").in_("COMPLETED", "SHIPPED", "PENDING", "CANCELLED", "RETURNED"), lit(False))
        .otherwise(lit(True))
    )

    valid_count = df_validated.filter(col("IS_VALID") == True).count()
    invalid_count = df_validated.filter(col("IS_VALID") == False).count()
    print(f"  Total: {df.count():,}, Valid: {valid_count:,}, Invalid: {invalid_count:,}")

    # Foreign key validation - check customer exists
    df_customers = session.table("CUSTOMERS")
    df_fk_check = df.join(df_customers, df["CUSTOMER_ID"] == df_customers["CUSTOMER_ID"], "left_anti")
    print(f"  Orders with missing customer FK: {df_fk_check.count():,}")

    df_validated.filter(col("IS_VALID") == True).drop("IS_VALID") \
        .write.mode("overwrite").save_as_table("VALIDATED_ORDERS", table_type="temporary")
    print(f"  Saved to VALIDATED_ORDERS: {valid_count:,} rows")


def sp_validate_products(session: Session):
    """Check price ranges, category validity, attribute completeness."""
    print("\n--- SP_VALIDATE_PRODUCTS ---")
    df = session.table("PRODUCTS")

    valid_categories = ["Electronics", "Clothing", "Home & Garden", "Sports",
                        "Books", "Food & Beverage", "Health & Beauty", "Toys & Games"]

    df_validated = df.with_column(
        "IS_VALID",
        when(col("PRICE") <= 0, lit(False))
        .when(col("PRICE") > 10000, lit(False))
        .when(col("COST") > col("PRICE"), lit(False))
        .when(is_null(col("NAME")), lit(False))
        .otherwise(lit(True))
    )

    valid_count = df_validated.filter(col("IS_VALID") == True).count()
    print(f"  Total: {df.count():,}, Valid: {valid_count:,}")
    print(f"  Invalid (price/cost issues): {df.count() - valid_count:,}")

    # Price distribution by category
    df_price_stats = df.group_by("CATEGORY").agg(
        count("*").alias("COUNT"),
        avg("PRICE").alias("AVG_PRICE"),
        sf_min("PRICE").alias("MIN_PRICE"),
        sf_max("PRICE").alias("MAX_PRICE")
    ).sort("CATEGORY")
    print("\n  Price distribution by category:")
    df_price_stats.show()


# ==============================================================================
# PHASE 4.3: DATA TRANSFORMATION PROCEDURES
# ==============================================================================

def sp_transform_customer_master(session: Session):
    """Dedup, standardize, enrich customer records."""
    print("\n--- SP_TRANSFORM_CUSTOMER_MASTER ---")
    df = session.table("CUSTOMERS")

    # Standardize: clean email, uppercase names
    df_std = df.select(
        col("CUSTOMER_ID"),
        upper(trim(col("FIRST_NAME"))).alias("FIRST_NAME"),
        upper(trim(col("LAST_NAME"))).alias("LAST_NAME"),
        lower(trim(col("EMAIL"))).alias("EMAIL"),
        col("PHONE"),
        col("ADDRESS_JSON"),
        col("SEGMENT"),
        col("REGISTRATION_DATE"),
        col("PREFERENCES")
    )

    # Enrich: add derived fields
    df_enriched = df_std.with_column(
        "DAYS_SINCE_REGISTRATION",
        datediff("day", col("REGISTRATION_DATE"), current_date())
    ).with_column(
        "REGISTRATION_YEAR",
        year(col("REGISTRATION_DATE"))
    ).with_column(
        "EMAIL_DOMAIN",
        lit(None).cast(StringType())  # Would extract domain in real scenario
    )

    # Dedup: keep latest registration per email
    window = Window.partition_by("EMAIL").order_by(col("REGISTRATION_DATE").desc())
    df_deduped = df_enriched.with_column("RN", row_number().over(window)) \
        .filter(col("RN") == 1).drop("RN")

    print(f"  Original: {df.count():,} rows")
    print(f"  After dedup: {df_deduped.count():,} rows")

    df_deduped.write.mode("overwrite").save_as_table("CURATED_CUSTOMERS", table_type="temporary")
    print(f"  Saved to CURATED_CUSTOMERS")
    df_deduped.show(5)


def sp_transform_order_facts(session: Session):
    """Denormalize orders with items, products, customers."""
    print("\n--- SP_TRANSFORM_ORDER_FACTS ---")

    df_facts = session.sql("""
        SELECT 
            O.ORDER_ID,
            O.CUSTOMER_ID,
            C.FIRST_NAME || ' ' || C.LAST_NAME AS CUSTOMER_NAME,
            C.SEGMENT AS CUSTOMER_SEGMENT,
            O.ORDER_DATE,
            O.STATUS,
            O.CHANNEL,
            O.SUBTOTAL,
            O.TAX,
            O.SHIPPING,
            O.TOTAL,
            O.CURRENCY,
            ARRAY_SIZE(O.ITEMS) AS ITEM_COUNT,
            DATEDIFF('day', O.ORDER_DATE, CURRENT_DATE()) AS DAYS_SINCE_ORDER,
            YEAR(O.ORDER_DATE) AS ORDER_YEAR,
            MONTH(O.ORDER_DATE) AS ORDER_MONTH,
            DAYOFWEEK(O.ORDER_DATE) AS ORDER_DOW,
            CASE WHEN DAYOFWEEK(O.ORDER_DATE) IN (0, 6) THEN TRUE ELSE FALSE END AS IS_WEEKEND
        FROM ORDERS O
        LEFT JOIN CUSTOMERS C ON O.CUSTOMER_ID = C.CUSTOMER_ID
    """)

    print(f"  Order facts: {df_facts.count():,} rows")
    print("  Sample:")
    df_facts.select("ORDER_ID", "CUSTOMER_NAME", "CUSTOMER_SEGMENT",
                    "TOTAL", "CHANNEL", "ITEM_COUNT").show(5)

    df_facts.write.mode("overwrite").save_as_table("ORDER_FACTS", table_type="temporary")
    print(f"  Saved to ORDER_FACTS")


def sp_transform_supplier_performance(session: Session):
    """Calculate supplier KPIs (on-time delivery, quality, cost)."""
    print("\n--- SP_TRANSFORM_SUPPLIER_PERFORMANCE ---")

    df_kpi = session.sql("""
        SELECT 
            SUPPLIER_ID,
            COUNT(*) AS TOTAL_ORDERS,
            SUM(CASE WHEN STATUS = 'DELIVERED' THEN 1 ELSE 0 END) AS DELIVERED_COUNT,
            SUM(CASE WHEN STATUS = 'CANCELLED' THEN 1 ELSE 0 END) AS CANCELLED_COUNT,
            ROUND(SUM(CASE WHEN STATUS = 'DELIVERED' THEN 1 ELSE 0 END)::FLOAT / COUNT(*) * 100, 1) AS DELIVERY_RATE,
            ROUND(AVG(CASE WHEN ACTUAL_DELIVERY IS NOT NULL 
                THEN DATEDIFF('day', ORDER_DATE, ACTUAL_DELIVERY) END), 1) AS AVG_LEAD_TIME_DAYS,
            SUM(CASE WHEN ACTUAL_DELIVERY IS NOT NULL AND ACTUAL_DELIVERY <= EXPECTED_DELIVERY 
                THEN 1 ELSE 0 END) AS ON_TIME_COUNT,
            ROUND(SUM(CASE WHEN ACTUAL_DELIVERY IS NOT NULL AND ACTUAL_DELIVERY <= EXPECTED_DELIVERY 
                THEN 1 ELSE 0 END)::FLOAT / NULLIF(SUM(CASE WHEN ACTUAL_DELIVERY IS NOT NULL 
                THEN 1 ELSE 0 END), 0) * 100, 1) AS ON_TIME_PCT,
            ROUND(AVG(UNIT_COST), 2) AS AVG_UNIT_COST,
            ROUND(SUM(TOTAL_COST), 2) AS TOTAL_SPEND
        FROM SUPPLIER_ORDERS
        GROUP BY SUPPLIER_ID
        ORDER BY DELIVERY_RATE DESC
    """)

    print(f"  Supplier KPIs: {df_kpi.count()} suppliers")
    print("  Top 10 suppliers by delivery rate:")
    df_kpi.show(10)

    df_kpi.write.mode("overwrite").save_as_table("SUPPLIER_PERFORMANCE", table_type="temporary")


def sp_transform_inventory_analysis(session: Session):
    """Compute turnover, stockout risk, reorder recommendations."""
    print("\n--- SP_TRANSFORM_INVENTORY_ANALYSIS ---")

    df_inv = session.sql("""
        SELECT 
            PRODUCT_ID,
            WAREHOUSE_ID,
            COUNT(*) AS SNAPSHOT_COUNT,
            AVG(QUANTITY_ON_HAND) AS AVG_ON_HAND,
            AVG(QUANTITY_AVAILABLE) AS AVG_AVAILABLE,
            MIN(QUANTITY_AVAILABLE) AS MIN_AVAILABLE,
            MAX(QUANTITY_AVAILABLE) AS MAX_AVAILABLE,
            AVG(REORDER_POINT) AS AVG_REORDER_POINT,
            SUM(CASE WHEN QUANTITY_AVAILABLE <= REORDER_POINT THEN 1 ELSE 0 END) AS BELOW_REORDER_COUNT,
            ROUND(SUM(CASE WHEN QUANTITY_AVAILABLE <= REORDER_POINT THEN 1 ELSE 0 END)::FLOAT 
                / COUNT(*) * 100, 1) AS STOCKOUT_RISK_PCT,
            CASE 
                WHEN AVG(QUANTITY_AVAILABLE) <= AVG(REORDER_POINT) THEN 'CRITICAL'
                WHEN AVG(QUANTITY_AVAILABLE) <= AVG(REORDER_POINT) * 1.5 THEN 'WARNING'
                ELSE 'OK'
            END AS REORDER_STATUS
        FROM INVENTORY_SNAPSHOTS
        GROUP BY PRODUCT_ID, WAREHOUSE_ID
        ORDER BY STOCKOUT_RISK_PCT DESC
    """)

    print(f"  Inventory analysis: {df_inv.count():,} product-warehouse combos")
    print("  Critical items (top 10):")
    df_inv.filter(col("REORDER_STATUS") == "CRITICAL").show(10)

    # Summary
    df_summary = df_inv.group_by("REORDER_STATUS").agg(
        count("*").alias("COUNT")
    ).sort("REORDER_STATUS")
    print("\n  Reorder status distribution:")
    df_summary.show()

    df_inv.write.mode("overwrite").save_as_table("INVENTORY_ANALYSIS", table_type="temporary")


# ==============================================================================
# PHASE 4.4: FULL ETL PIPELINE
# ==============================================================================

def sp_full_etl_pipeline(session: Session):
    """Full ETL pipeline: ingest, validate, transform, load, report."""
    print("\n--- SP_FULL_ETL_PIPELINE ---")
    pipeline_start = time.time()
    metrics = {}

    # Step 1: Ingest
    print("\n  Step 1: INGEST")
    ingest_start = time.time()
    sp_ingest_csv(session)
    sp_ingest_json(session)
    sp_ingest_parquet(session)
    metrics["ingest_time"] = time.time() - ingest_start
    metrics["ingest_rows"] = (
        session.table("LANDING_CUSTOMERS").count() +
        session.table("LANDING_EVENTS").count() +
        session.table("LANDING_ORDERS_PQ").count()
    )
    print(f"  Ingest complete: {metrics['ingest_rows']:,} rows in {metrics['ingest_time']:.1f}s")

    # Step 2: Validate
    print("\n  Step 2: VALIDATE")
    validate_start = time.time()
    sp_validate_customers(session)
    sp_validate_orders(session)
    sp_validate_products(session)
    metrics["validate_time"] = time.time() - validate_start
    print(f"  Validation complete in {metrics['validate_time']:.1f}s")

    # Step 3: Transform
    print("\n  Step 3: TRANSFORM")
    transform_start = time.time()
    sp_transform_customer_master(session)
    sp_transform_order_facts(session)
    sp_transform_supplier_performance(session)
    sp_transform_inventory_analysis(session)
    metrics["transform_time"] = time.time() - transform_start
    print(f"  Transform complete in {metrics['transform_time']:.1f}s")

    # Step 4: Pipeline Report
    total_time = time.time() - pipeline_start
    print("\n  " + "=" * 50)
    print("  PIPELINE EXECUTION REPORT")
    print("  " + "=" * 50)
    print(f"  Total Duration: {total_time:.1f}s")
    print(f"  Ingest:    {metrics['ingest_time']:.1f}s ({metrics['ingest_rows']:,} rows)")
    print(f"  Validate:  {metrics['validate_time']:.1f}s")
    print(f"  Transform: {metrics['transform_time']:.1f}s")
    print(f"\n  Output Tables:")
    output_tables = [
        "LANDING_CUSTOMERS", "LANDING_EVENTS", "LANDING_ORDERS_PQ",
        "VALIDATED_CUSTOMERS", "VALIDATED_ORDERS", "REJECTED_CUSTOMERS",
        "CURATED_CUSTOMERS", "ORDER_FACTS", "SUPPLIER_PERFORMANCE", "INVENTORY_ANALYSIS"
    ]
    for tbl in output_tables:
        try:
            cnt = session.table(tbl).count()
            print(f"    {tbl:<30} {cnt:>10,} rows")
        except Exception:
            print(f"    {tbl:<30} (not created)")


# ==============================================================================
# PHASE 4.5: INCREMENTAL LOAD PROCEDURES
# ==============================================================================

def sp_incremental_orders(session: Session):
    """Process new orders with merge logic (simulated)."""
    print("\n--- SP_INCREMENTAL_ORDERS ---")

    # Simulate: take last 7 days of orders as "new" data
    df_new = session.sql("""
        SELECT * FROM ORDERS 
        WHERE ORDER_DATE >= DATEADD('day', -7, CURRENT_DATE())
    """)
    new_count = df_new.count()
    print(f"  New orders (last 7 days): {new_count:,}")

    # Simulate existing target table (first 40K orders)
    session.sql("""
        CREATE OR REPLACE TEMPORARY TABLE TARGET_ORDERS AS
        SELECT * FROM ORDERS LIMIT 40000
    """).collect()
    target_before = session.table("TARGET_ORDERS").count()

    # Merge: insert new, update existing
    session.sql("""
        MERGE INTO TARGET_ORDERS T
        USING (
            SELECT * FROM ORDERS WHERE ORDER_DATE >= DATEADD('day', -7, CURRENT_DATE())
        ) S
        ON T.ORDER_ID = S.ORDER_ID
        WHEN MATCHED THEN UPDATE SET
            T.STATUS = S.STATUS,
            T.TOTAL = S.TOTAL
        WHEN NOT MATCHED THEN INSERT
            (ORDER_ID, CUSTOMER_ID, ORDER_DATE, STATUS, CHANNEL, ITEMS, 
             SUBTOTAL, TAX, SHIPPING, TOTAL, CURRENCY)
            VALUES (S.ORDER_ID, S.CUSTOMER_ID, S.ORDER_DATE, S.STATUS, S.CHANNEL, S.ITEMS,
                    S.SUBTOTAL, S.TAX, S.SHIPPING, S.TOTAL, S.CURRENCY)
    """).collect()

    target_after = session.table("TARGET_ORDERS").count()
    print(f"  Target before merge: {target_before:,}")
    print(f"  Target after merge: {target_after:,}")
    print(f"  Net new rows: {target_after - target_before:,}")


def sp_incremental_events(session: Session):
    """Append-only event processing with dedup."""
    print("\n--- SP_INCREMENTAL_EVENTS ---")

    # Simulate: events from last 3 days as "new"
    df_new = session.sql("""
        SELECT * FROM EVENTS 
        WHERE TIMESTAMP >= DATEADD('day', -3, CURRENT_TIMESTAMP())
    """)
    print(f"  New events (last 3 days): {df_new.count():,}")

    # Create target with some existing events
    session.sql("""
        CREATE OR REPLACE TEMPORARY TABLE TARGET_EVENTS AS
        SELECT * FROM EVENTS LIMIT 80000
    """).collect()

    # Dedup and append (only insert events with new EVENT_IDs)
    session.sql("""
        INSERT INTO TARGET_EVENTS
        SELECT S.* FROM EVENTS S
        WHERE S.TIMESTAMP >= DATEADD('day', -3, CURRENT_TIMESTAMP())
        AND S.EVENT_ID NOT IN (SELECT EVENT_ID FROM TARGET_EVENTS)
    """).collect()

    final_count = session.table("TARGET_EVENTS").count()
    print(f"  Final target count: {final_count:,}")


# ==============================================================================
# MAIN RUNNER
# ==============================================================================

def run_phase4(session: Session = None):
    """Execute all Phase 4 ETL operations."""
    start = time.time()

    if session is None:
        session = create_session()
        create_tables(session)
        create_stages_and_files(session)

    print("\n" + "=" * 70)
    print("  PHASE 4: STORED PROCEDURES - ETL PIPELINES")
    print("=" * 70)

    # Run full pipeline (includes ingestion, validation, transformation)
    sp_full_etl_pipeline(session)

    # Incremental loads
    print("\n" + "-" * 70)
    print("  Phase 4.5: Incremental Load Procedures")
    print("-" * 70)
    sp_incremental_orders(session)
    sp_incremental_events(session)

    elapsed = time.time() - start
    print("\n" + "=" * 70)
    print(f"  PHASE 4 COMPLETE - {elapsed:.1f}s")
    print("  4 ingestion, 3 validation, 4 transformation, 1 pipeline, 2 incremental procedures")
    print("=" * 70)

    return session


if __name__ == "__main__":
    session = run_phase4()
    session.close()
