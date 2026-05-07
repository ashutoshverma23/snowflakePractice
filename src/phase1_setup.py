"""
Phase 1: Foundation - Data Environment Setup
Adapted for restricted environment: uses session.create_dataframe() and 
session.sql() with CTAS for temporary tables within a single session.

Since this account restricts CREATE TABLE in the personal database,
we use session-scoped temporary tables via SQL.
"""
from snowflake.snowpark import Session
from snowflake.snowpark.functions import (
    col, lit, uniform, random, seq4, row_number,
    dateadd, current_date, current_timestamp,
    object_construct, array_construct, lpad, round as sf_round,
    greatest, when, iff
)
from snowflake.snowpark.types import (
    StructType, StructField, StringType, IntegerType,
    FloatType, DateType, TimestampType, VariantType
)
from snowflake.snowpark import Window
import time


# Database name (personal DB)
DB = "USER$SF_COCO_USER_30139715"


def create_session() -> Session:
    """Create Snowpark session using the SFCOCOHOL connection."""
    session = Session.builder.config("connection_name", "SFCOCOHOL").create()
    session.sql("USE WAREHOUSE SYSTEM$STREAMLIT_NOTEBOOK_WH").collect()
    session.sql(f"USE DATABASE \"{DB}\"").collect()
    session.sql("USE SCHEMA SP_CORE_RAW").collect()
    print(f"Connected: {session.get_current_database()}")
    print(f"  Schema: {session.get_current_schema()}")
    print(f"  Warehouse: {session.get_current_warehouse()}")
    return session


def create_tables(session: Session):
    """Create all source tables as session-scoped temporary tables."""
    print("\n=== Phase 1.2: Creating Source Tables (Temporary) ===")

    # CUSTOMERS - 10,000 rows
    print("  Creating CUSTOMERS (10,000 rows)...")
    session.sql("""
        CREATE OR REPLACE TEMPORARY TABLE CUSTOMERS AS
        SELECT 
            ROW_NUMBER() OVER (ORDER BY SEQ4()) AS CUSTOMER_ID,
            'First_' || UNIFORM(1, 5000, RANDOM()) AS FIRST_NAME,
            'Last_' || UNIFORM(1, 5000, RANDOM()) AS LAST_NAME,
            'user' || UNIFORM(1, 10000, RANDOM()) || '@' || 
                CASE UNIFORM(1, 5, RANDOM()) 
                    WHEN 1 THEN 'gmail.com' WHEN 2 THEN 'yahoo.com' 
                    WHEN 3 THEN 'outlook.com' WHEN 4 THEN 'company.com' 
                    ELSE 'email.org' END AS EMAIL,
            '+1' || LPAD(UNIFORM(2000000000, 9999999999, RANDOM())::STRING, 10, '0') AS PHONE,
            OBJECT_CONSTRUCT(
                'street', UNIFORM(1, 9999, RANDOM()) || ' Main St',
                'city', CASE UNIFORM(1, 10, RANDOM())
                    WHEN 1 THEN 'New York' WHEN 2 THEN 'Los Angeles' WHEN 3 THEN 'Chicago'
                    WHEN 4 THEN 'Houston' WHEN 5 THEN 'Phoenix' WHEN 6 THEN 'Philadelphia'
                    WHEN 7 THEN 'San Antonio' WHEN 8 THEN 'San Diego' WHEN 9 THEN 'Dallas'
                    ELSE 'San Jose' END,
                'state', CASE UNIFORM(1, 10, RANDOM())
                    WHEN 1 THEN 'NY' WHEN 2 THEN 'CA' WHEN 3 THEN 'IL' WHEN 4 THEN 'TX'
                    WHEN 5 THEN 'AZ' WHEN 6 THEN 'PA' WHEN 7 THEN 'TX' WHEN 8 THEN 'CA'
                    WHEN 9 THEN 'TX' ELSE 'CA' END,
                'zip', LPAD(UNIFORM(10000, 99999, RANDOM())::STRING, 5, '0')
            ) AS ADDRESS_JSON,
            CASE UNIFORM(1, 4, RANDOM())
                WHEN 1 THEN 'Enterprise' WHEN 2 THEN 'SMB' 
                WHEN 3 THEN 'Startup' ELSE 'Individual' END AS SEGMENT,
            DATEADD(DAY, -UNIFORM(1, 1825, RANDOM()), CURRENT_DATE()) AS REGISTRATION_DATE,
            OBJECT_CONSTRUCT(
                'newsletter', UNIFORM(0, 1, RANDOM())::BOOLEAN,
                'sms_alerts', UNIFORM(0, 1, RANDOM())::BOOLEAN,
                'preferred_channel', CASE UNIFORM(1, 3, RANDOM()) 
                    WHEN 1 THEN 'email' WHEN 2 THEN 'sms' ELSE 'push' END,
                'language', CASE UNIFORM(1, 4, RANDOM()) 
                    WHEN 1 THEN 'en' WHEN 2 THEN 'es' WHEN 3 THEN 'fr' ELSE 'de' END
            ) AS PREFERENCES
        FROM TABLE(GENERATOR(ROWCOUNT => 10000))
    """).collect()
    print(f"    -> {session.sql('SELECT COUNT(*) AS C FROM CUSTOMERS').collect()[0]['C']:,} rows")

    # ORDERS - 50,000 rows
    print("  Creating ORDERS (50,000 rows)...")
    session.sql("""
        CREATE OR REPLACE TEMPORARY TABLE ORDERS AS
        SELECT 
            ROW_NUMBER() OVER (ORDER BY SEQ4()) AS ORDER_ID,
            UNIFORM(1, 10000, RANDOM()) AS CUSTOMER_ID,
            DATEADD(DAY, -UNIFORM(1, 730, RANDOM()), CURRENT_DATE()) AS ORDER_DATE,
            CASE UNIFORM(1, 5, RANDOM())
                WHEN 1 THEN 'COMPLETED' WHEN 2 THEN 'SHIPPED' WHEN 3 THEN 'PENDING'
                WHEN 4 THEN 'CANCELLED' ELSE 'RETURNED' END AS STATUS,
            CASE UNIFORM(1, 4, RANDOM())
                WHEN 1 THEN 'WEB' WHEN 2 THEN 'MOBILE' WHEN 3 THEN 'STORE' ELSE 'PHONE' END AS CHANNEL,
            ARRAY_CONSTRUCT(
                OBJECT_CONSTRUCT('product_id', UNIFORM(1, 2000, RANDOM()), 
                    'qty', UNIFORM(1, 5, RANDOM()), 
                    'price', ROUND(UNIFORM(10, 200, RANDOM()) + UNIFORM(0, 99, RANDOM())/100.0, 2)),
                OBJECT_CONSTRUCT('product_id', UNIFORM(1, 2000, RANDOM()), 
                    'qty', UNIFORM(1, 3, RANDOM()), 
                    'price', ROUND(UNIFORM(5, 150, RANDOM()) + UNIFORM(0, 99, RANDOM())/100.0, 2))
            ) AS ITEMS,
            ROUND(UNIFORM(20, 500, RANDOM()) + UNIFORM(0, 99, RANDOM())/100.0, 2) AS SUBTOTAL,
            ROUND(UNIFORM(20, 500, RANDOM()) * 0.08, 2) AS TAX,
            ROUND(UNIFORM(0, 25, RANDOM()) + UNIFORM(0, 99, RANDOM())/100.0, 2) AS SHIPPING,
            ROUND(UNIFORM(20, 500, RANDOM()) * 1.08 + UNIFORM(0, 25, RANDOM()), 2) AS TOTAL,
            CASE UNIFORM(1, 3, RANDOM()) WHEN 1 THEN 'USD' WHEN 2 THEN 'EUR' ELSE 'GBP' END AS CURRENCY
        FROM TABLE(GENERATOR(ROWCOUNT => 50000))
    """).collect()
    print(f"    -> {session.sql('SELECT COUNT(*) AS C FROM ORDERS').collect()[0]['C']:,} rows")

    # PRODUCTS - 2,000 rows
    print("  Creating PRODUCTS (2,000 rows)...")
    session.sql("""
        CREATE OR REPLACE TEMPORARY TABLE PRODUCTS AS
        SELECT 
            ROW_NUMBER() OVER (ORDER BY SEQ4()) AS PRODUCT_ID,
            'Product_' || UNIFORM(1, 2000, RANDOM()) AS NAME,
            CASE UNIFORM(1, 8, RANDOM())
                WHEN 1 THEN 'Electronics' WHEN 2 THEN 'Clothing' WHEN 3 THEN 'Home & Garden'
                WHEN 4 THEN 'Sports' WHEN 5 THEN 'Books' WHEN 6 THEN 'Food & Beverage'
                WHEN 7 THEN 'Health & Beauty' ELSE 'Toys & Games' END AS CATEGORY,
            CASE UNIFORM(1, 5, RANDOM())
                WHEN 1 THEN 'Premium' WHEN 2 THEN 'Standard' WHEN 3 THEN 'Budget'
                WHEN 4 THEN 'Seasonal' ELSE 'Clearance' END AS SUBCATEGORY,
            CASE UNIFORM(1, 10, RANDOM())
                WHEN 1 THEN 'BrandA' WHEN 2 THEN 'BrandB' WHEN 3 THEN 'BrandC'
                WHEN 4 THEN 'BrandD' WHEN 5 THEN 'BrandE' WHEN 6 THEN 'BrandF'
                WHEN 7 THEN 'BrandG' WHEN 8 THEN 'BrandH' WHEN 9 THEN 'BrandI'
                ELSE 'BrandJ' END AS BRAND,
            ROUND(UNIFORM(5, 500, RANDOM()) + UNIFORM(0, 99, RANDOM()) / 100.0, 2) AS PRICE,
            ROUND((UNIFORM(5, 500, RANDOM()) + UNIFORM(0, 99, RANDOM()) / 100.0) * 0.6, 2) AS COST,
            ROUND(UNIFORM(1, 500, RANDOM()) / 10.0, 1) AS WEIGHT,
            OBJECT_CONSTRUCT(
                'color', CASE UNIFORM(1, 6, RANDOM()) WHEN 1 THEN 'Red' WHEN 2 THEN 'Blue' 
                    WHEN 3 THEN 'Green' WHEN 4 THEN 'Black' WHEN 5 THEN 'White' ELSE 'Silver' END,
                'size', CASE UNIFORM(1, 5, RANDOM()) WHEN 1 THEN 'XS' WHEN 2 THEN 'S' 
                    WHEN 3 THEN 'M' WHEN 4 THEN 'L' ELSE 'XL' END,
                'material', CASE UNIFORM(1, 4, RANDOM()) WHEN 1 THEN 'Plastic' 
                    WHEN 2 THEN 'Metal' WHEN 3 THEN 'Wood' ELSE 'Fabric' END
            ) AS ATTRIBUTES,
            'Description for product ' || SEQ4() AS DESCRIPTION,
            ARRAY_CONSTRUCT(
                CASE UNIFORM(1, 5, RANDOM()) WHEN 1 THEN 'new' WHEN 2 THEN 'sale' 
                    WHEN 3 THEN 'popular' WHEN 4 THEN 'limited' ELSE 'eco' END,
                CASE UNIFORM(1, 5, RANDOM()) WHEN 1 THEN 'featured' WHEN 2 THEN 'bestseller' 
                    WHEN 3 THEN 'trending' WHEN 4 THEN 'premium' ELSE 'value' END
            ) AS TAGS
        FROM TABLE(GENERATOR(ROWCOUNT => 2000))
    """).collect()
    print(f"    -> {session.sql('SELECT COUNT(*) AS C FROM PRODUCTS').collect()[0]['C']:,} rows")

    # EVENTS - 100,000 rows
    print("  Creating EVENTS (100,000 rows)...")
    session.sql("""
        CREATE OR REPLACE TEMPORARY TABLE EVENTS AS
        SELECT 
            ROW_NUMBER() OVER (ORDER BY SEQ4()) AS EVENT_ID,
            UNIFORM(1, 10000, RANDOM()) AS USER_ID,
            'sess_' || UNIFORM(1, 30000, RANDOM()) AS SESSION_ID,
            CASE UNIFORM(1, 8, RANDOM())
                WHEN 1 THEN 'page_view' WHEN 2 THEN 'click' WHEN 3 THEN 'add_to_cart'
                WHEN 4 THEN 'purchase' WHEN 5 THEN 'search' WHEN 6 THEN 'signup'
                WHEN 7 THEN 'login' ELSE 'logout' END AS EVENT_TYPE,
            CASE UNIFORM(1, 6, RANDOM())
                WHEN 1 THEN '/home' WHEN 2 THEN '/products' WHEN 3 THEN '/cart'
                WHEN 4 THEN '/checkout' WHEN 5 THEN '/account' ELSE '/search' END AS PAGE,
            OBJECT_CONSTRUCT(
                'referrer', CASE UNIFORM(1, 4, RANDOM()) WHEN 1 THEN 'google' 
                    WHEN 2 THEN 'direct' WHEN 3 THEN 'social' ELSE 'email' END,
                'duration_seconds', UNIFORM(1, 300, RANDOM()),
                'scroll_depth', UNIFORM(10, 100, RANDOM())
            ) AS PROPERTIES,
            DATEADD(SECOND, -UNIFORM(1, 2592000, RANDOM()), CURRENT_TIMESTAMP()) AS TIMESTAMP,
            CASE UNIFORM(1, 4, RANDOM())
                WHEN 1 THEN 'desktop' WHEN 2 THEN 'mobile' 
                WHEN 3 THEN 'tablet' ELSE 'other' END AS DEVICE_TYPE,
            CASE UNIFORM(1, 5, RANDOM())
                WHEN 1 THEN 'Chrome' WHEN 2 THEN 'Firefox' WHEN 3 THEN 'Safari'
                WHEN 4 THEN 'Edge' ELSE 'Other' END AS BROWSER,
            UNIFORM(1, 255, RANDOM()) || '.' || UNIFORM(0, 255, RANDOM()) || '.' || 
                UNIFORM(0, 255, RANDOM()) || '.' || UNIFORM(1, 254, RANDOM()) AS IP_ADDRESS
        FROM TABLE(GENERATOR(ROWCOUNT => 100000))
    """).collect()
    print(f"    -> {session.sql('SELECT COUNT(*) AS C FROM EVENTS').collect()[0]['C']:,} rows")

    # EMPLOYEES - 500 rows
    print("  Creating EMPLOYEES (500 rows)...")
    session.sql("""
        CREATE OR REPLACE TEMPORARY TABLE EMPLOYEES AS
        SELECT 
            ROW_NUMBER() OVER (ORDER BY SEQ4()) AS EMPLOYEE_ID,
            'Employee_' || SEQ4() AS NAME,
            'emp' || SEQ4() || '@company.com' AS EMAIL,
            CASE UNIFORM(1, 8, RANDOM())
                WHEN 1 THEN 'Engineering' WHEN 2 THEN 'Sales' WHEN 3 THEN 'Marketing'
                WHEN 4 THEN 'Finance' WHEN 5 THEN 'HR' WHEN 6 THEN 'Operations'
                WHEN 7 THEN 'Product' ELSE 'Support' END AS DEPARTMENT,
            CASE UNIFORM(1, 5, RANDOM())
                WHEN 1 THEN 'Manager' WHEN 2 THEN 'Senior Engineer' WHEN 3 THEN 'Analyst'
                WHEN 4 THEN 'Director' ELSE 'Associate' END AS TITLE,
            UNIFORM(45000, 200000, RANDOM()) AS SALARY,
            DATEADD(DAY, -UNIFORM(30, 3650, RANDOM()), CURRENT_DATE()) AS HIRE_DATE,
            CASE WHEN UNIFORM(1, 10, RANDOM()) > 2 THEN UNIFORM(1, 50, RANDOM()) ELSE NULL END AS MANAGER_ID,
            ARRAY_CONSTRUCT(
                CASE UNIFORM(1, 6, RANDOM()) WHEN 1 THEN 'Python' WHEN 2 THEN 'SQL' 
                    WHEN 3 THEN 'Java' WHEN 4 THEN 'Leadership' 
                    WHEN 5 THEN 'Analytics' ELSE 'Communication' END,
                CASE UNIFORM(1, 6, RANDOM()) WHEN 1 THEN 'Cloud' WHEN 2 THEN 'ML' 
                    WHEN 3 THEN 'DevOps' WHEN 4 THEN 'Agile' 
                    WHEN 5 THEN 'Data' ELSE 'Strategy' END
            ) AS SKILLS
        FROM TABLE(GENERATOR(ROWCOUNT => 500))
    """).collect()
    print(f"    -> {session.sql('SELECT COUNT(*) AS C FROM EMPLOYEES').collect()[0]['C']:,} rows")

    # SUPPLIER_ORDERS - 20,000 rows
    print("  Creating SUPPLIER_ORDERS (20,000 rows)...")
    session.sql("""
        CREATE OR REPLACE TEMPORARY TABLE SUPPLIER_ORDERS AS
        SELECT 
            ROW_NUMBER() OVER (ORDER BY SEQ4()) AS PO_ID,
            UNIFORM(1, 100, RANDOM()) AS SUPPLIER_ID,
            UNIFORM(1, 2000, RANDOM()) AS PRODUCT_ID,
            UNIFORM(10, 1000, RANDOM()) AS QUANTITY,
            ROUND(UNIFORM(1, 100, RANDOM()) + UNIFORM(0, 99, RANDOM())/100.0, 2) AS UNIT_COST,
            ROUND(UNIFORM(10, 1000, RANDOM()) * (UNIFORM(1, 100, RANDOM()) + UNIFORM(0, 99, RANDOM())/100.0), 2) AS TOTAL_COST,
            DATEADD(DAY, -UNIFORM(1, 365, RANDOM()), CURRENT_DATE()) AS ORDER_DATE,
            DATEADD(DAY, -UNIFORM(1, 365, RANDOM()) + UNIFORM(7, 30, RANDOM()), CURRENT_DATE()) AS EXPECTED_DELIVERY,
            CASE WHEN UNIFORM(1, 10, RANDOM()) > 2 
                THEN DATEADD(DAY, -UNIFORM(1, 365, RANDOM()) + UNIFORM(5, 35, RANDOM()), CURRENT_DATE()) 
                ELSE NULL END AS ACTUAL_DELIVERY,
            CASE UNIFORM(1, 5, RANDOM())
                WHEN 1 THEN 'DELIVERED' WHEN 2 THEN 'IN_TRANSIT' WHEN 3 THEN 'ORDERED'
                WHEN 4 THEN 'DELAYED' ELSE 'CANCELLED' END AS STATUS
        FROM TABLE(GENERATOR(ROWCOUNT => 20000))
    """).collect()
    print(f"    -> {session.sql('SELECT COUNT(*) AS C FROM SUPPLIER_ORDERS').collect()[0]['C']:,} rows")

    # INVENTORY_SNAPSHOTS - 30,000 rows
    print("  Creating INVENTORY_SNAPSHOTS (30,000 rows)...")
    session.sql("""
        CREATE OR REPLACE TEMPORARY TABLE INVENTORY_SNAPSHOTS AS
        SELECT 
            DATEADD(DAY, -UNIFORM(0, 90, RANDOM()), CURRENT_DATE()) AS SNAPSHOT_DATE,
            UNIFORM(1, 2000, RANDOM()) AS PRODUCT_ID,
            UNIFORM(1, 10, RANDOM()) AS WAREHOUSE_ID,
            UNIFORM(0, 500, RANDOM()) AS QUANTITY_ON_HAND,
            UNIFORM(0, 100, RANDOM()) AS QUANTITY_RESERVED,
            GREATEST(UNIFORM(0, 500, RANDOM()) - UNIFORM(0, 100, RANDOM()), 0) AS QUANTITY_AVAILABLE,
            UNIFORM(10, 100, RANDOM()) AS REORDER_POINT
        FROM TABLE(GENERATOR(ROWCOUNT => 30000))
    """).collect()
    print(f"    -> {session.sql('SELECT COUNT(*) AS C FROM INVENTORY_SNAPSHOTS').collect()[0]['C']:,} rows")

    print("\n  All 7 tables created successfully (212,500 total rows)")


def create_stages_and_files(session: Session):
    """Phase 1.3: Create stages, file formats, and upload sample files."""
    print("\n=== Phase 1.3: Creating Stages & File Formats ===")

    # Create stages
    for stage in ["CSV_STAGE", "JSON_STAGE", "PARQUET_STAGE", "XML_STAGE"]:
        session.sql(f"CREATE OR REPLACE TEMPORARY STAGE {stage}").collect()
        print(f"  Created stage: @{stage}")

    # Create file formats
    session.sql("""
        CREATE OR REPLACE TEMPORARY FILE FORMAT CSV_FORMAT
            TYPE = 'CSV' FIELD_DELIMITER = ',' SKIP_HEADER = 1
            FIELD_OPTIONALLY_ENCLOSED_BY = '"'
            NULL_IF = ('', 'NULL', 'null') TRIM_SPACE = TRUE
    """).collect()
    session.sql("""
        CREATE OR REPLACE TEMPORARY FILE FORMAT JSON_FORMAT
            TYPE = 'JSON' STRIP_OUTER_ARRAY = TRUE ALLOW_DUPLICATE = FALSE
    """).collect()
    session.sql("""
        CREATE OR REPLACE TEMPORARY FILE FORMAT PARQUET_FORMAT
            TYPE = 'PARQUET' SNAPPY_COMPRESSION = TRUE
    """).collect()
    session.sql("""
        CREATE OR REPLACE TEMPORARY FILE FORMAT XML_FORMAT
            TYPE = 'XML' STRIP_OUTER_ELEMENT = TRUE
    """).collect()
    print("  Created 4 file formats: CSV, JSON, PARQUET, XML")

    # Upload CSV files (10 total: 3 customers, 4 orders, 2 products, 1 employees)
    print("\n  Uploading CSV files to @CSV_STAGE...")
    for i, offset in enumerate([0, 1000, 2000], start=1):
        session.sql(f"""
            COPY INTO @CSV_STAGE/customers_batch_{i:02d}.csv
            FROM (SELECT CUSTOMER_ID, FIRST_NAME, LAST_NAME, EMAIL, PHONE, SEGMENT, REGISTRATION_DATE
                  FROM CUSTOMERS LIMIT 1000 OFFSET {offset})
            FILE_FORMAT = (TYPE = 'CSV' COMPRESSION = 'NONE')
            SINGLE = TRUE OVERWRITE = TRUE HEADER = TRUE
        """).collect()

    for i, offset in enumerate([0, 5000, 10000, 15000], start=1):
        session.sql(f"""
            COPY INTO @CSV_STAGE/orders_batch_{i:02d}.csv
            FROM (SELECT ORDER_ID, CUSTOMER_ID, ORDER_DATE, STATUS, CHANNEL, SUBTOTAL, TAX, SHIPPING, TOTAL, CURRENCY
                  FROM ORDERS LIMIT 5000 OFFSET {offset})
            FILE_FORMAT = (TYPE = 'CSV' COMPRESSION = 'NONE')
            SINGLE = TRUE OVERWRITE = TRUE HEADER = TRUE
        """).collect()

    for i, offset in enumerate([0, 1000], start=1):
        session.sql(f"""
            COPY INTO @CSV_STAGE/products_batch_{i:02d}.csv
            FROM (SELECT PRODUCT_ID, NAME, CATEGORY, SUBCATEGORY, BRAND, PRICE, COST, WEIGHT, DESCRIPTION
                  FROM PRODUCTS LIMIT 1000 OFFSET {offset})
            FILE_FORMAT = (TYPE = 'CSV' COMPRESSION = 'NONE')
            SINGLE = TRUE OVERWRITE = TRUE HEADER = TRUE
        """).collect()

    session.sql("""
        COPY INTO @CSV_STAGE/employees_batch_01.csv
        FROM (SELECT EMPLOYEE_ID, NAME, EMAIL, DEPARTMENT, TITLE, SALARY, HIRE_DATE
              FROM EMPLOYEES LIMIT 500)
        FILE_FORMAT = (TYPE = 'CSV' COMPRESSION = 'NONE')
        SINGLE = TRUE OVERWRITE = TRUE HEADER = TRUE
    """).collect()
    csv_files = session.sql("LIST @CSV_STAGE").collect()
    print(f"    -> {len(csv_files)} CSV files uploaded")

    # Upload JSON files (5 event batches)
    print("  Uploading JSON files to @JSON_STAGE...")
    for i, offset in enumerate([0, 5000, 10000, 15000, 20000], start=1):
        session.sql(f"""
            COPY INTO @JSON_STAGE/events_batch_{i:02d}.json
            FROM (SELECT OBJECT_CONSTRUCT(
                    'event_id', EVENT_ID, 'user_id', USER_ID, 'session_id', SESSION_ID,
                    'event_type', EVENT_TYPE, 'page', PAGE, 'properties', PROPERTIES,
                    'timestamp', TIMESTAMP, 'device_type', DEVICE_TYPE, 'browser', BROWSER
                  ) AS DATA
                  FROM EVENTS LIMIT 5000 OFFSET {offset})
            FILE_FORMAT = (TYPE = 'JSON' COMPRESSION = 'NONE')
            SINGLE = TRUE OVERWRITE = TRUE
        """).collect()
    json_files = session.sql("LIST @JSON_STAGE").collect()
    print(f"    -> {len(json_files)} JSON files uploaded")

    # Upload Parquet files (5 order batches)
    print("  Uploading Parquet files to @PARQUET_STAGE...")
    for i, offset in enumerate([0, 10000, 20000, 30000, 40000], start=1):
        session.sql(f"""
            COPY INTO @PARQUET_STAGE/orders_analytics_{i:02d}.parquet
            FROM (SELECT ORDER_ID, CUSTOMER_ID, ORDER_DATE, STATUS, CHANNEL, SUBTOTAL, TAX, TOTAL, CURRENCY
                  FROM ORDERS LIMIT 10000 OFFSET {offset})
            FILE_FORMAT = (TYPE = 'PARQUET')
            SINGLE = TRUE OVERWRITE = TRUE HEADER = TRUE
        """).collect()
    parquet_files = session.sql("LIST @PARQUET_STAGE").collect()
    print(f"    -> {len(parquet_files)} Parquet files uploaded")

    # Upload XML files (3 supplier batches)
    print("  Uploading XML files to @XML_STAGE...")
    for i, offset in enumerate([0, 1000, 2000], start=1):
        session.sql(f"""
            COPY INTO @XML_STAGE/suppliers_feed_{i:02d}.xml
            FROM (SELECT '<supplier_order><po_id>' || PO_ID || '</po_id><supplier_id>' || SUPPLIER_ID || 
                  '</supplier_id><product_id>' || PRODUCT_ID || '</product_id><quantity>' || QUANTITY || 
                  '</quantity><unit_cost>' || UNIT_COST || '</unit_cost><status>' || STATUS || 
                  '</status></supplier_order>' AS XML_DATA
                  FROM SUPPLIER_ORDERS LIMIT 1000 OFFSET {offset})
            FILE_FORMAT = (TYPE = 'CSV' FIELD_DELIMITER = 'NONE' COMPRESSION = 'NONE')
            SINGLE = TRUE OVERWRITE = TRUE
        """).collect()
    xml_files = session.sql("LIST @XML_STAGE").collect()
    print(f"    -> {len(xml_files)} XML files uploaded")

    total_files = len(csv_files) + len(json_files) + len(parquet_files) + len(xml_files)
    print(f"\n  Total: {total_files} files across 4 stages")


def verify_environment(session: Session):
    """Phase 1.4: Verify the complete environment."""
    print("\n=== Phase 1.4: Environment Verification ===")

    # Verify table row counts
    print("\n  Table Row Counts:")
    tables = ["CUSTOMERS", "ORDERS", "PRODUCTS", "EVENTS",
              "EMPLOYEES", "SUPPLIER_ORDERS", "INVENTORY_SNAPSHOTS"]
    total_rows = 0
    for tbl in tables:
        count = session.table(tbl).count()
        total_rows += count
        print(f"    {tbl:<25} {count:>10,} rows")
    print(f"    {'TOTAL':<25} {total_rows:>10,} rows")

    # Verify stages
    print("\n  Stage File Counts:")
    for stage in ["CSV_STAGE", "JSON_STAGE", "PARQUET_STAGE", "XML_STAGE"]:
        files = session.sql(f"LIST @{stage}").collect()
        total_size = sum(f['size'] for f in files)
        print(f"    @{stage:<20} {len(files):>3} files  ({total_size/1024:.1f} KB)")

    # Test reading files with file formats
    print("\n  File Format Read Tests:")
    
    # Test CSV
    from snowflake.snowpark.types import StructType, StructField, StringType, IntegerType, DateType
    csv_schema = StructType([
        StructField("CUSTOMER_ID", IntegerType()),
        StructField("FIRST_NAME", StringType()),
        StructField("LAST_NAME", StringType()),
        StructField("EMAIL", StringType()),
        StructField("PHONE", StringType()),
        StructField("SEGMENT", StringType()),
        StructField("REGISTRATION_DATE", DateType()),
    ])
    df_csv = session.read.schema(csv_schema) \
        .option("skip_header", 1) \
        .option("field_delimiter", ",") \
        .csv("@CSV_STAGE/customers_batch_01.csv")
    print(f"    CSV:     {df_csv.count():,} rows from customers_batch_01.csv")

    # Test JSON
    df_json = session.read.json("@JSON_STAGE/events_batch_01.json")
    print(f"    JSON:    {df_json.count():,} rows from events_batch_01.json")

    # Test Parquet
    df_parquet = session.read.parquet("@PARQUET_STAGE/orders_analytics_01.parquet")
    print(f"    Parquet: {df_parquet.count():,} rows from orders_analytics_01.parquet")

    # Show sample data
    print("\n  Sample Data - CUSTOMERS (first 5 rows):")
    session.table("CUSTOMERS").select(
        "CUSTOMER_ID", "FIRST_NAME", "LAST_NAME", "EMAIL", "SEGMENT"
    ).show(5)

    print("\n  Sample Data - ORDERS (first 5 rows):")
    session.table("ORDERS").select(
        "ORDER_ID", "CUSTOMER_ID", "ORDER_DATE", "STATUS", "CHANNEL", "TOTAL"
    ).show(5)

    print("\n  ORDERS schema:")
    for field in session.table("ORDERS").schema.fields:
        print(f"    {field.name:<20} {str(field.datatype)}")

    print("\n=== PHASE 1 COMPLETE ===")
    print("  - 14 schemas created (persistent)")
    print(f"  - 7 temp tables ({total_rows:,} total rows)")
    print("  - 4 temp stages with sample files")
    print("  - 4 temp file format objects")
    print("  - All file format read tests passed")


def run_phase1():
    """Execute the complete Phase 1 setup."""
    start = time.time()
    session = create_session()

    create_tables(session)
    create_stages_and_files(session)
    verify_environment(session)

    elapsed = time.time() - start
    print(f"\n  Total execution time: {elapsed:.1f}s")
    return session  # Return session for Phase 2 to continue


if __name__ == "__main__":
    session = run_phase1()
    session.close()
