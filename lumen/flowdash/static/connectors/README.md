# Connector logos

The logos the Add data dialog shows on connector tiles, named by a connector's `icon`. Each is a single-colour SVG
from [Simple Icons](https://github.com/simple-icons/simple-icons) (CC0 1.0), unchanged; the dialog fills it with the
text colour so it follows the light or dark theme. The brands' own guidelines still apply to how they are used.

| File | Brand | Source |
| --- | --- | --- |
| `snowflake.svg` | Snowflake | Simple Icons 16.41.0, `icons/snowflake.svg` |
| `googlebigquery.svg` | Google BigQuery | Simple Icons 16.41.0, `icons/googlebigquery.svg` |
| `postgresql.svg` | PostgreSQL | Simple Icons 16.41.0, `icons/postgresql.svg` |
| `dbt.svg` | dbt | Simple Icons 16.41.0, `icons/dbt.svg` |

A connector whose brand Simple Icons does not have (Amazon S3 and other AWS and Microsoft brands were removed at their
owners' request) leaves `icon` empty and gets a generic file, cloud storage or database glyph from Material Icons
(Apache 2.0) for its group. Don't add logos from anywhere else.
