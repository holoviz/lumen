import pandas as pd
import pytest

from lumen.serializers import CSVSerializer


@pytest.mark.parametrize('dtype', ['object', 'string', 'str'])
def test_csv_serializer_preserves_leading_zeros(dtype):
    frame = pd.DataFrame({
        'code': pd.Series(['00123', '00004'], dtype=dtype),
        'value': [123, 4],
        'objects': pd.Series([123, 4], dtype='object'),
    })
    serializer = CSVSerializer()
    restored = serializer.deserialize(serializer.serialize(frame))
    pd.testing.assert_frame_equal(restored, frame)


def test_csv_serializer_reads_older_payload_without_text_cols():
    frame = pd.DataFrame({'value': [1, 2]})
    serializer = CSVSerializer()
    payload = serializer.serialize(frame)
    payload.pop('text_cols', None)
    pd.testing.assert_frame_equal(serializer.deserialize(payload), frame)
