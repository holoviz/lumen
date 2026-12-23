import importlib
import sys
import tempfile
import types

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from lumen.tests.utils import makeMixedDataFrame


@pytest.fixture
def source_tables():
    string = pd.get_option('mode.string_storage')
    pd.set_option('mode.string_storage', 'pyarrow')
    df_test = makeMixedDataFrame()
    df_test_sql = makeMixedDataFrame()
    df_test_sql_none = makeMixedDataFrame()
    df_test_sql_none['C'] = ['foo1', None, 'foo3', None, 'foo5']
    tables = {
        'test': df_test,
        'test_sql': df_test_sql,
        'test_sql_with_none': df_test_sql_none,
    }
    yield tables
    pd.set_option('mode.string_storage', string)


@pytest.fixture
def bigquery_source_type(monkeypatch):
    """BigQuerySource with the Google client libraries stubbed out, which the test environments lack."""
    modules = {
        'google': {},
        'google.auth': {'default': MagicMock()},
        'google.auth.credentials': {'Credentials': object},
        'google.auth.exceptions': {'DefaultCredentialsError': Exception},
        'google.cloud': {},
        'google.cloud.bigquery': {'Client': MagicMock()},
        'google.cloud.bigquery.client': {'Client': object},
        'google.cloud.exceptions': {'ClientError': Exception},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules['google'].auth = sys.modules['google.auth']
    sys.modules['google'].cloud = sys.modules['google.cloud']
    sys.modules['google.cloud'].bigquery = sys.modules['google.cloud.bigquery']
    sys.modules['google.cloud'].exceptions = sys.modules['google.cloud.exceptions']
    monkeypatch.delitem(sys.modules, 'lumen.sources.bigquery', raising=False)
    module = importlib.import_module('lumen.sources.bigquery')
    yield module.BigQuerySource
    sys.modules.pop('lumen.sources.bigquery', None)
