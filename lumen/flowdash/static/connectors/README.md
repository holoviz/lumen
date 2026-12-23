# Connector logos

The logos the Add data dialog shows on connector tiles, named by a connector's `icon`. Each is a single-colour SVG
from [Simple Icons](https://github.com/simple-icons/simple-icons) (CC0 1.0), unchanged. The dialog shows it on a chip
of the brand's Simple Icons colour (`BRAND_COLOURS` in `add_data.py`), the mark white or black, whichever contrasts
more, and greys it out while the connector's driver is missing. The brands' own guidelines still apply to how they are used.

| File | Brand | Colour | Source |
| --- | --- | --- | --- |
| `clickhouse.svg` | ClickHouse | `#FFCC01` | Simple Icons 16.41.0, `icons/clickhouse.svg` |
| `databricks.svg` | Databricks | `#FF3621` | Simple Icons 16.41.0, `icons/databricks.svg` |
| `dbt.svg` | dbt | `#FF694B` | Simple Icons 16.41.0, `icons/dbt.svg`; colour from Simple Icons 15.0.0 |
| `googlebigquery.svg` | Google BigQuery | `#669DF6` | Simple Icons 16.41.0, `icons/googlebigquery.svg` |
| `googlecloudstorage.svg` | Google Cloud Storage | `#AECBFA` | Simple Icons 16.41.0, `icons/googlecloudstorage.svg` |
| `mysql.svg` | MySQL | `#4479A1` | Simple Icons 16.41.0, `icons/mysql.svg` |
| `postgresql.svg` | PostgreSQL | `#4169E1` | Simple Icons 16.41.0, `icons/postgresql.svg` |
| `snowflake.svg` | Snowflake | `#29B5E8` | Simple Icons 16.41.0, `icons/snowflake.svg` |
| `trino.svg` | Trino | `#DD00A1` | Simple Icons 16.41.0, `icons/trino.svg` |

A connector whose brand Simple Icons does not have (Amazon S3, Amazon Redshift, SQL Server and other AWS and Microsoft
brands were removed at their owners' request; MotherDuck was never added) leaves `icon` empty and gets a generic file,
cloud storage or database glyph from Material Icons (Apache 2.0) for its group. Don't add logos from anywhere else.
