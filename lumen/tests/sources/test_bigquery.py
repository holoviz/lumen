from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest


@pytest.fixture
def bigquery_source(bigquery_source_type):
    source = bigquery_source_type(project_id='p', tables={'penguins': 'SELECT * FROM `p.zoo.penguins`'})
    yield source
    source.close()


def test_bigquery_filter_quotes_columns_with_backticks(bigquery_source):
    # BigQuery reads "species" as a string, so the filter would compare two constants and keep no rows
    with patch.object(type(bigquery_source), 'fetch', return_value=pd.DataFrame()) as fetch:
        bigquery_source.get('penguins', species='Adelie')
    assert "`species` = 'Adelie'" in fetch.call_args[0][0]


@pytest.mark.asyncio
async def test_bigquery_async_filter_quotes_columns_with_backticks(bigquery_source):
    with patch.object(type(bigquery_source), 'execute_async', AsyncMock(return_value=pd.DataFrame())) as execute:
        await bigquery_source.get_async('penguins', species='Adelie')
    assert "`species` = 'Adelie'" in execute.call_args[0][0]
