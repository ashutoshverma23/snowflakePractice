"""Test UDAF registration with aggregate_state property."""
from snowflake.snowpark import Session
from snowflake.snowpark.types import FloatType
from snowflake.snowpark.functions import udaf

session = Session.builder.config('connection_name', 'SFCOCOHOL').create()
session.sql('USE WAREHOUSE SYSTEM$STREAMLIT_NOTEBOOK_WH').collect()
session.sql('USE DATABASE "USER$SF_COCO_USER_30139715"').collect()
session.sql('USE SCHEMA SP_CORE_RAW').collect()

@udaf(session=session, name='TEST_UDAF', is_permanent=False, replace=True,
      input_types=[FloatType()], return_type=FloatType())
class TestUdaf:
    @property
    def aggregate_state(self):
        return self._state
    
    def __init__(self):
        self._state = 0.0
    
    def accumulate(self, value):
        if value is not None:
            self._state += value
    
    def merge(self, other_state):
        self._state += other_state
    
    def finish(self):
        return self._state

result = session.sql("SELECT TEST_UDAF(VALUE::FLOAT) FROM (VALUES (1), (2), (3)) AS T(VALUE)").collect()
print(f'Result: {result}')
session.close()
