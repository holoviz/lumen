# Connector logos

The logos the Add data dialog shows on connector tiles, named by a connector's `icon`. Each is a single-colour SVG
from [Simple Icons](https://github.com/simple-icons/simple-icons) (CC0 1.0), unchanged; the dialog fills it with the
text colour so it follows the light or dark theme. The brands' own guidelines still apply to how they are used.

| File | Brand | Source |
| --- | --- | --- |
| `clickhouse.svg` | ClickHouse | Simple Icons 16.41.0, `icons/clickhouse.svg` |
| `mysql.svg` | MySQL | Simple Icons 16.41.0, `icons/mysql.svg` |
| `trino.svg` | Trino | Simple Icons 16.41.0, `icons/trino.svg` |

A connector whose brand Simple Icons does not have (Amazon Redshift, SQL Server and other AWS and Microsoft brands were
removed at their owners' request; MotherDuck was never added) leaves `icon` empty and gets a generic glyph for its
group. Don't add logos from anywhere else.
