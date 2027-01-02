"""
Checks every query and chart spec of a node must pass, whoever wrote them:
the agent, a person editing the node, an imported file or a replayed trace.
"""
from __future__ import annotations

import asyncio
import copy
import re
import threading
import time
import weakref

from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import Future
from typing import Any

import sqlglot

from panel_flowdash.config_check import (
    CheckDiagnostic, CheckWarning, stored_config,
)
from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot.tokens import TokenType

from .._vegalite import (
    extract_transform_as_keys, miscased_columns, prepare_vegalite_spec,
    validate_vegalite_spec, vegalite_field_references,
)
from ..data.sql import _parse_read_only_sql, validate_read_only_sql
from ..data.sql_names import nearest
from ..data.utils import ANSI_ESCAPE, format_tool_error
from ..sources.base import BaseSQLSource, QueryTimeoutError
from ..transforms.sql import SQLLimit
from ..util import normalize_table_name
from .defaults import field_column
from .results import expand, merge

# The metric node in nodes.py still imports this name.
_unverified = CheckWarning

# Seconds the engine may take to plan a query in ``check_sql_config``, waiting
# for the source's previous probe included.
PROBE_TIMEOUT = 3

# Queries the engine accepted, remembered per source, so a change of a SQL
# node's limit or table does not ask the engine again about the same query.
PROBE_CACHE_SIZE = 32
CHECK_CACHE_SIZE = 512

_GUARD = threading.Lock()
# The last probe of each source to run, done once it has: the next one waits for it.
_PROBE_TURNS: weakref.WeakKeyDictionary[BaseSQLSource, Future] = weakref.WeakKeyDictionary()
# The relations a query on each source may use, with the table definitions they were read from.
_RELATIONS: weakref.WeakKeyDictionary[BaseSQLSource, tuple[Any, tuple[frozenset, frozenset]]] = weakref.WeakKeyDictionary()
_PROBED: weakref.WeakKeyDictionary[BaseSQLSource, OrderedDict[tuple[str, str], None]] = weakref.WeakKeyDictionary()
_CHECKED_QUERIES: weakref.WeakKeyDictionary[BaseSQLSource, OrderedDict[tuple[str, str | None, Any], None]] = (
    weakref.WeakKeyDictionary()
)

# Keys whose value makes a Vega-Lite chart fetch or link to something.
URL_KEYS = ("url", "href", "baseURL")

# Scalar functions that read the engine's settings, session or environment, or load code.
DENIED_FUNCTIONS = frozenset({
    "current_setting", "getenv", "load_extension", "current_user", "user", "session_user",
    "current_database", "current_catalog", "current_schema", "current_schemas", "version",
    "pragma_version", "pragma_platform", "duckdb_settings", "set_config", "getvariable",
    "fts3_tokenizer", "current_query", "txid_current", "current_role",
    # PostgreSQL: files on the database server, other databases, and the
    # contents or definitions of tables the query does not name
    "pg_read_file", "pg_read_binary_file", "pg_stat_file", "pg_logdir_ls", "loread", "lowrite",
    "pg_get_viewdef", "pg_get_functiondef", "pg_get_ruledef", "pg_get_triggerdef",
    "pg_get_indexdef", "pg_get_constraintdef",
    "pg_reload_conf", "pg_terminate_backend", "pg_cancel_backend",
    # DuckDB: the secrets the engine holds and the databases it has attached
    "which_secret", "duckdb_secrets", "pragma_database_list",
    # Databricks: secrets, static Java methods, the storage paths of a table's files, outbound
    # requests and model endpoints, Avro/Protobuf codecs that can read descriptor files or call a
    # schema registry, and the metastore, sharing recipient and session. Its table functions
    # (read_files, read_kafka, list_secrets, event_log, ...) are refused as tables the source does not list.
    "secret", "try_secret", "reflect", "try_reflect", "java_method",
    "input_file_name", "input_file_block_start", "input_file_block_length", "http_request",
    "from_avro", "to_avro", "from_protobuf", "to_protobuf", "current_metastore", "current_version",
    "current_recipient", "current_timezone", "is_member", "is_account_group_member",
    # SQL Server: definitions, metadata and files of objects the query does not name, keys and
    # certificates, and the server's settings, logins and identity
    "object_definition", "object_id", "object_name", "object_schema_name", "schema_id", "col_name",
    "col_length", "index_col", "ident_current", "stats_date", "file_name", "file_id", "file_idex",
    "filegroup_name", "filegroup_id", "db_name", "db_id", "original_db_name", "host_name", "host_id",
    "original_login", "has_perms_by_name", "has_dbaccess", "permissions", "user_name", "user_id",
    "database_principal_id", "app_name", "session_context", "context_info", "is_srvrolemember",
    "is_rolemember", "current_request_id", "current_transaction_id", "certencoded", "certprivatekey",
    "cert_id", "key_id", "key_guid", "key_name", "asymkey_id", "signbycert", "signbyasymkey",
    "pwdcompare", "pwdencrypt",
    # MySQL and MariaDB: files on the database server and the session
    "load_file", "connection_id", "system_user",
    # SQL Server: the login, the server and object definitions
    "suser_name", "suser_sname", "suser_id", "suser_sid",
    "serverproperty", "databasepropertyex", "connectionproperty",
    "objectproperty", "objectpropertyex",
    "columnproperty", "schema_name", "type_id", "type_name",
    "typeproperty", "indexproperty", "indexkey_property",
    # ClickHouse: the session, the server's settings and files
    "currentuser", "currentdatabase", "currentschemas", "currentprofiles", "currentroles",
    "enabledprofiles", "enabledroles", "defaultprofiles", "defaultroles", "getsetting",
    "getsettingordefault", "getmacro", "getserverport", "hostname", "fqdn", "serveruuid", "displayname",
    "getclienthttpheader", "file",
})

# Families of the denied functions above, by name prefix or suffix, e.g.
# query_to_xml and table_to_xmlschema, pg_ls_dir and pg_ls_logdir, pg_file_write
# and pg_file_unlink, lo_import and lo_export, dblink_exec, Databricks' ai_* model functions,
# SQL Server's suser_sid and suser_sname logins, decryptbykey and decryptbycert, its serverproperty,
# loginproperty, sessionproperty, objectpropertyex and other *property readers, or ClickHouse's dictGet and
# dictGetString, which read dictionaries the query does not name.
DENIED_PREFIXES = (
    "pg_ls_", "pg_file_", "dblink", "lo_", "system$", "ai_", "suser_", "decryptby",
    "dictget", "dicthas", "dictisin", "joinget", "filesystem",
    # ClickHouse's structure probes
    "hascolumnin",
)
DENIED_SUFFIXES = ("_to_xml", "_to_xmlschema", "_to_xml_and_xmlschema", "property", "propertyex")


def denied_function(name: str) -> bool:
    """Whether a query may not call the scalar function ``name`` (lowercase)."""
    return (
        name in DENIED_FUNCTIONS
        or name.startswith(DENIED_PREFIXES)
        or name.endswith(DENIED_SUFFIXES)
        or "setting" in name
    )


_MYSQL_EXECUTABLE_COMMENT_RE = re.compile(r"/\*\s*(?:M?!|\+)", re.IGNORECASE)
_CANDIDATE_BINDINGS_RE = re.compile(r'Candidate bindings:\s*(?::\s*)?"([^"]+)"')
_LINE_BLOCK_RE = re.compile(
    r"(?m)^(?P<prefix>LINE\s+(?P<line>\d+):\s?)(?P<snippet>[^\n]*)\n(?P<carets>[ \t]*\^+)"
)
_LINE_COL_RE = re.compile(r"Line\s+(\d+),\s*Col:\s*(\d+)")


class _DiagnosticError(ValueError):
    """``ValueError`` carrying a :class:`CheckDiagnostic` for config checks."""

    def __init__(self, diagnostic: CheckDiagnostic) -> None:
        super().__init__(str(diagnostic))
        self.diagnostic = diagnostic


def _offset_to_line_col(text: str, start: int, end: int | None = None) -> tuple[int, int, int | None]:
    before = text[:start]
    line = before.count("\n") + 1
    line_start = before.rfind("\n") + 1
    column = start - line_start + 1
    if end is None:
        return line, column, None
    span = text[start:end]
    first_line_len = span.index("\n") if "\n" in span else len(span)
    return line, column, column + first_line_len


def _token_char_spans(
    text: str,
    target: str,
    *,
    dialect: str | None = None,
    is_call: bool = False,
    is_table: bool = False,
    allow_string: bool = False,
) -> list[tuple[int, int]]:
    if not target:
        return []
    try:
        tokens = sqlglot.tokenize(text, read=dialect)
    except sqlglot.errors.SqlglotError:
        return []
    if allow_string:
        string_spans = [
            (tok.start, tok.end + 1)
            for tok in tokens
            if tok.token_type == TokenType.STRING and tok.text == target
        ]
        if string_spans:
            return string_spans
    try:
        pattern = sqlglot.tokenize(target, read=dialect)
    except sqlglot.errors.SqlglotError:
        pattern = []
    if not pattern:
        return []

    def match(pat: list[Any], *, require_call: bool = False) -> list[tuple[int, int]]:
        n = len(pat)
        preferred: list[tuple[int, int]] = []
        fallback: list[tuple[int, int]] = []
        for i in range(len(tokens) - n + 1):
            window = tokens[i : i + n]
            if not all(
                a.text.lower() == b.text.lower()
                and ((a.token_type == TokenType.STRING) == (b.token_type == TokenType.STRING))
                for a, b in zip(window, pat, strict=True)
            ):
                continue
            if require_call and not (i + n < len(tokens) and tokens[i + n].token_type == TokenType.L_PAREN):
                continue
            span = (window[0].start, window[-1].end + 1)
            if is_call and i + n < len(tokens) and tokens[i + n].token_type == TokenType.L_PAREN:
                preferred.append(span)
            elif is_table and i > 0 and tokens[i - 1].token_type in (TokenType.FROM, TokenType.JOIN):
                preferred.append(span)
            else:
                fallback.append(span)
        return preferred or fallback

    spans = match(pattern)
    if not spans and len(pattern) > 1 and pattern[1].token_type == TokenType.L_PAREN:
        spans = match([pattern[0]], require_call=True)
    return spans


def _locate_token(
    sql: str,
    target: str,
    *,
    dialect: str | None = None,
    occurrence: int = 0,
    is_call: bool = False,
    is_table: bool = False,
    allow_string: bool = False,
) -> tuple[int | None, int | None, int | None]:
    spans = _token_char_spans(
        sql,
        target,
        dialect=dialect,
        is_call=is_call,
        is_table=is_table,
        allow_string=allow_string,
    )
    if not spans:
        return None, None, None
    start, end = spans[occurrence] if occurrence < len(spans) else spans[0]
    return _offset_to_line_col(sql, start, end)


def _sqlglot_diagnostic(
    exc: sqlglot.errors.SqlglotError,
    sql: str,
    *,
    prefix: str = "",
) -> CheckDiagnostic:
    clean = f"{prefix}{ANSI_ESCAPE.sub('', str(exc))}"
    errors = getattr(exc, "errors", None)
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        err = errors[0]
        line = err.get("line")
        col = err.get("col")
        highlight = err.get("highlight") or ""
        if isinstance(line, int) and isinstance(col, int):
            column = max(1, col - len(highlight) + 1) if highlight else col
            end_column = col + 1 if highlight else None
            return CheckDiagnostic(clean, line=line, column=column, end_column=end_column, field="sql")
    match = _LINE_COL_RE.search(clean)
    if match:
        return CheckDiagnostic(
            clean,
            line=int(match.group(1)),
            column=int(match.group(2)),
            field="sql",
        )
    return CheckDiagnostic(clean, field="sql")


def _line_char_offset(text: str, line_no: int) -> int | None:
    if line_no <= 1:
        return 0
    lines = text.splitlines(keepends=True)
    if line_no > len(lines):
        return None
    return sum(len(line) for line in lines[: line_no - 1])


def extract_sql_error_location(
    message: str,
    sql: str | None = None,
    *,
    probe: str | None = None,
    dialect: str | None = None,
) -> CheckDiagnostic:
    """Parse 1-based position and suggestion from a SQL engine error message.

    Strips any ``LINE n:`` caret block from the returned message while keeping
    the recovered ``line``, ``column``, ``end_column`` and ``suggestion`` on
    the returned :class:`CheckDiagnostic`. When ``probe`` differs from ``sql``
    (e.g. after ``SQLLimit`` rewrites the query), the offending token is
    mapped back to its occurrence in ``sql``.
    """
    text = ANSI_ESCAPE.sub("", message)
    suggestion_match = _CANDIDATE_BINDINGS_RE.search(text)
    suggestion = suggestion_match.group(1) if suggestion_match else None
    clean = re.split(r"\n+LINE\s+\d+:", text, maxsplit=1)[0].strip()

    line: int | None = None
    column: int | None = None
    end_column: int | None = None

    block = _LINE_BLOCK_RE.search(text)
    if block:
        line_no = int(block.group("line"))
        prefix_len = len(block.group("prefix"))
        snippet = block.group("snippet")
        carets = block.group("carets")
        caret_start = len(carets) - len(carets.lstrip(" \t"))
        caret_end = len(carets)
        rel_start = caret_start - prefix_len
        rel_end = caret_end - prefix_len
        if rel_end - rel_start == 1 and 0 <= rel_start < len(snippet):
            # DuckDB before 2.0 puts a single caret under the first character of the token.
            word = re.match(r'"[^"]*"|\w+', snippet[rel_start:])
            if word:
                rel_end = rel_start + len(word.group())
        token = snippet[rel_start:rel_end] if 0 <= rel_start <= len(snippet) else ""

        if sql is None or probe is None or probe == sql:
            if not snippet.startswith("...") and rel_start >= 0:
                line = line_no
                column = rel_start + 1
                end_column = rel_end + 1 if rel_end > rel_start else None
            elif sql is not None and token:
                line_text = sql.splitlines()[line_no - 1] if 0 < line_no <= len(sql.splitlines()) else ""
                spans = _token_char_spans(line_text, token, dialect=dialect) if line_text else []
                if spans:
                    line = line_no
                    column = spans[0][0] + 1
                    end_column = spans[0][1] + 1
                else:
                    line, column, end_column = _locate_token(sql, token, dialect=dialect)
        elif token:
            probe_offset: int | None = None
            if not snippet.startswith("...") and rel_start >= 0:
                base = _line_char_offset(probe, line_no)
                if base is not None:
                    probe_offset = base + rel_start
            elif snippet.startswith("...") and rel_start >= 3:
                needle = snippet[3:rel_end]
                idx = probe.find(needle)
                if idx != -1:
                    probe_offset = idx + (rel_start - 3)
            occurrence = 0
            if probe_offset is not None:
                probe_spans = _token_char_spans(probe, token, dialect=dialect)
                occurrence = sum(1 for start, _end in probe_spans if start < probe_offset)
            line, column, end_column = _locate_token(
                sql, token, dialect=dialect, occurrence=occurrence
            )
    else:
        match = _LINE_COL_RE.search(clean)
        if match:
            line = int(match.group(1))
            column = int(match.group(2))

    return CheckDiagnostic(
        clean,
        line=line,
        column=column,
        end_column=end_column,
        field="sql",
        suggestion=suggestion,
    )


def _adjust_leading_whitespace(
    diag: CheckDiagnostic,
    raw_sql: str,
    *,
    field: str | None = None,
) -> CheckDiagnostic:
    target_field = field if field is not None else diag.field
    leading = raw_sql[: len(raw_sql) - len(raw_sql.lstrip())]
    if not leading or diag.line is None:
        if target_field == diag.field:
            return diag
        return CheckDiagnostic(
            str(diag),
            line=diag.line,
            column=diag.column,
            end_column=diag.end_column,
            field=target_field,
            suggestion=diag.suggestion,
        )
    line_offset = leading.count("\n")
    col_offset = len(leading.rsplit("\n", 1)[-1]) if diag.line == 1 else 0
    return CheckDiagnostic(
        str(diag),
        line=diag.line + line_offset,
        column=None if diag.column is None else diag.column + col_offset,
        end_column=None if diag.end_column is None else diag.end_column + col_offset,
        field=target_field,
        suggestion=diag.suggestion,
    )


def _read(dialect: str) -> str | None:
    return None if dialect == "any" else dialect


def _tables_token(source: Any) -> Any:
    """What tells one set of ``source``'s table definitions from another, without reading the tables."""
    tables = getattr(source, "tables", None)
    if isinstance(tables, dict):
        return tuple((k, v if isinstance(v, str) else id(v)) for k, v in tables.items())
    if isinstance(tables, list):
        return tuple(tables)
    return tables


def _relations_key(source: BaseSQLSource) -> tuple[Any, int]:
    return (_tables_token(source), getattr(source, "_cache_generation", 0))


def _relations_cached(source: BaseSQLSource) -> tuple[Any, frozenset[str], frozenset[str]]:
    key = _relations_key(source)
    with _GUARD:
        cached = _RELATIONS.get(source)
    if cached is not None and cached[0] == key:
        return key, cached[1][0], cached[1][1]
    names = {table.lower() for table in source.get_tables()}
    functions = set()
    tables = source.tables if isinstance(source.tables, dict) else {}
    for expr in tables.values():
        if not isinstance(expr, str):
            continue
        try:
            parsed = sqlglot.parse_one(expr, read=_read(source.dialect))
        except sqlglot.errors.SqlglotError:
            continue
        candidates = [parsed] if isinstance(parsed, exp.Func) else []
        candidates += [table.this for table in parsed.find_all(exp.Table) if not isinstance(table.this, exp.Identifier)]
        candidates += [table for table in parsed.find_all(exp.Table) if isinstance(table.this, exp.Identifier)]
        for item in candidates:
            if isinstance(item, exp.Table):
                names.add(item.name.lower())
            else:
                functions.add(item.sql(dialect=_read(source.dialect)))
    frozen_names, frozen_functions = frozenset(names), frozenset(functions)
    with _GUARD:
        _RELATIONS[source] = (key, (frozen_names, frozen_functions))
    return key, frozen_names, frozen_functions


def _relations(source: BaseSQLSource) -> tuple[set[str], set[str]]:
    """
    The table names a query on ``source`` may use, and the table functions
    and file references it may use because a declared table is defined by
    one, e.g. ``read_csv('orders.csv')``. They are read again once the
    source's table definitions change, its cache is cleared, e.g. by a
    refresh or ``add_table``, or ``forget_probes`` is called; a table made
    in the engine's catalog in between is refused until then.
    """
    _, names, functions = _relations_cached(source)
    return set(names), set(functions)


def _function_name(func: exp.Func) -> str:
    return (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()


def _tables_outside_ctes(node: exp.Expression):
    for child in node.walk(prune=lambda n: isinstance(n, exp.With)):
        if isinstance(child, exp.Table):
            yield child


def _reads_a_table(parsed: exp.Expression, ctes: dict[str, exp.Expression]) -> bool:
    """Whether the result of ``parsed`` depends on a table, following CTE references into their bodies."""
    def reads(node, visiting):
        for table in _tables_outside_ctes(node):
            name = table.name.lower()
            if isinstance(table.this, exp.Identifier) and not table.db and name in ctes:
                if name not in visiting and reads(ctes[name], visiting | {name}):
                    return True
            else:
                return True
        return False

    return reads(parsed, frozenset())


def _declared(table: exp.Table, names: set[str] | frozenset[str]) -> bool:
    """Whether ``table`` names a declared table, bare or qualified with the default schema and catalog."""
    if table.name.lower() not in names:
        return ".".join(part.name for part in table.parts).lower() in names
    return table.db.lower() in ("", "main") and table.catalog.lower() in ("", "memory")


def check_query(
    sql: str,
    source: BaseSQLSource,
    context: Mapping[str, Any] | None = None,
    *,
    assistant: bool = False,
) -> None:
    """
    Raise ``ValueError`` unless ``sql`` is one read-only query whose result
    depends on at least one table, that reads only the source's declared
    tables (bare, or qualified with DuckDB's default ``main`` schema and
    ``memory`` catalog), CTEs of its own, or the table functions and files the
    declared tables are defined by, and that calls none of the scalar
    functions ``denied_function`` names. Other scalar functions are not
    restricted.

    The tables an error lists or suggests are only those the session in
    ``context`` (or ``dashboard_context()``) may read and, with
    ``assistant``, that the catalog does not turn off for the assistant.
    Whether the query may read the tables it names is left to
    ``sql_access_denial`` and ``hidden_reads``.
    """
    dialect = _read(source.dialect)
    cache_key: tuple[str, str | None, Any] | None = None
    try:
        rel_key = _relations_key(source)
        cache_key = (sql, dialect, rel_key)
        hash(cache_key)
    except TypeError:
        cache_key = None
    if cache_key is not None:
        with _GUARD:
            checked = _CHECKED_QUERIES.get(source)
            if checked is not None and cache_key in checked:
                checked.move_to_end(cache_key)
                return
    parsed = _parse_read_only_sql(sql, source.dialect)
    if dialect == "mysql" and _MYSQL_EXECUTABLE_COMMENT_RE.search(sql):
        # MySQL and MariaDB run the body of /*! ... */, /*M! ... */ and optimizer-hint comments, which sqlglot
        # parses as plain comments, so nothing inside them has been checked.
        raise _DiagnosticError(CheckDiagnostic(
            "The query has a comment MySQL executes (/*! ... */, /*M! ... */ or /*+ ... */).", field="sql",
        ))
    ctes = {cte.alias_or_name.lower(): cte.this for cte in parsed.find_all(exp.CTE)}
    if not _reads_a_table(parsed, ctes):
        raise ValueError("The query reads no table. Select from the source's tables instead of returning literal values.")
    for func in parsed.find_all(exp.Func):
        func_name = _function_name(func)
        if denied_function(func_name):
            line, column, end_column = _locate_token(sql, func_name, dialect=dialect, is_call=True)
            raise _DiagnosticError(CheckDiagnostic(
                f"The query calls {func_name}(), which reads the engine's settings, environment, "
                "files or tables the query does not name.",
                line=line,
                column=column,
                end_column=end_column,
                field="sql",
            ))
    # T-SQL's @@VERSION, @@SERVERNAME and the like read the engine's settings, as ``version`` does.
    # MySQL's @@version parses as a bare SessionParameter, T-SQL's as a Parameter around one.
    for param in (*parsed.find_all(exp.Parameter), *parsed.find_all(exp.SessionParameter)):
        if isinstance(param, exp.SessionParameter) or isinstance(param.this, (exp.Parameter, exp.SessionParameter)):
            var = param.find(exp.Var)
            name = var.name if var else ""
            line, column, end_column = _locate_token(sql, f"@@{name}", dialect=dialect)
            raise _DiagnosticError(CheckDiagnostic(
                f"The query reads @@{name}, a setting or variable of the engine.",
                line=line,
                column=column,
                end_column=end_column,
                field="sql",
            ))
    if any(select.args.get("settings") for select in parsed.find_all(exp.Select)):
        # ClickHouse's SELECT ... SETTINGS changes the engine's settings for the query.
        raise _DiagnosticError(CheckDiagnostic("The query changes the engine's settings.", field="sql"))
    if any(select.args.get("format") for select in parsed.find_all(exp.Select)):
        raise _DiagnosticError(CheckDiagnostic("The query sets the output format.", field="sql"))
    if any(select.args.get("locks") for select in parsed.find_all(exp.Select)):
        raise _DiagnosticError(CheckDiagnostic("The query locks rows (FOR UPDATE or FOR SHARE).", field="sql"))
    rel_key, names, functions = _relations_cached(source)
    for table in parsed.find_all(exp.Table):
        if isinstance(table.this, exp.Identifier):
            if (not table.db and table.name.lower() in ctes) or _declared(table, names):
                continue
            qualified = ".".join(part.name for part in table.parts)
            line, column, end_column = _locate_token(
                sql,
                qualified,
                dialect=dialect,
                is_table=True,
                allow_string=table.this.quoted,
            )
            listed = _listed(source, context, assistant)
            suggestion = nearest(table.name, listed)
            hint = f"Did you mean {suggestion!r}? " if suggestion else ""
            raise _DiagnosticError(CheckDiagnostic(
                f"The query reads {qualified.lower()!r}, which is not a table of this source. "
                f"{hint}Its tables are: {_names(listed)}.",
                line=line,
                column=column,
                end_column=end_column,
                field="sql",
                # The editor replaces the marked name with it, so only a bare name gets one.
                suggestion=suggestion if not table.db and not table.catalog else None,
            ))
        if table.this.sql(dialect=dialect) not in functions:
            target = _function_name(table.this) if isinstance(table.this, exp.Func) else table.this.sql(dialect=dialect)
            line, column, end_column = _locate_token(sql, target, dialect=dialect, is_call=isinstance(table.this, exp.Func))
            raise _DiagnosticError(CheckDiagnostic(
                f"The query calls {table.this.sql(dialect=dialect)}; queries may only read the "
                f"source's tables: {_names(_listed(source, context, assistant))}.",
                line=line,
                column=column,
                end_column=end_column,
                field="sql",
            ))
    from .access import VALUE_TABLE_FUNCTIONS, lateral_function, rows_function

    # ``, LATERAL f(...)`` and T-SQL ``CROSS APPLY f(...)`` call table functions as FROM does.
    for lateral in parsed.find_all(exp.Lateral):
        name = lateral_function(lateral)
        if name is None or name in VALUE_TABLE_FUNCTIONS:
            continue
        call = lateral.this.sql(dialect=dialect)
        if call in functions:
            continue
        line, column, end_column = _locate_token(sql, name, dialect=dialect, is_call=True)
        raise _DiagnosticError(CheckDiagnostic(
            f"The query calls {call}; queries may only read the "
            f"source's tables: {_names(_listed(source, context, assistant))}.",
            line=line,
            column=column,
            end_column=end_column,
            field="sql",
        ))

    # Snowflake's TABLE(...), e.g. TABLE(RESULT_SCAN(LAST_QUERY_ID())), holds no Table to check above.
    for rows in parsed.find_all(exp.TableFromRows):
        if isinstance(rows.this, exp.Func) and rows_function(rows) in VALUE_TABLE_FUNCTIONS:
            continue
        if rows.this.sql(dialect=dialect) not in functions:
            target = rows_function(rows)
            line, column, end_column = _locate_token(sql, target, dialect=dialect, is_call=isinstance(rows.this, exp.Func))
            raise _DiagnosticError(CheckDiagnostic(
                f"The query calls {rows.this.sql(dialect=dialect)}; queries may only read the "
                f"source's tables: {_names(_listed(source, context, assistant))}.",
                line=line,
                column=column,
                end_column=end_column,
                field="sql",
            ))
    if cache_key is not None and rel_key == cache_key[2]:
        try:
            with _GUARD:
                checked = _CHECKED_QUERIES.setdefault(source, OrderedDict())
                checked[cache_key] = None
                checked.move_to_end(cache_key)
                while len(checked) > CHECK_CACHE_SIZE:
                    checked.popitem(last=False)
        except TypeError:
            pass


def _transform_fields(spec: Any) -> set[str]:
    fields: set[str] = set()
    if isinstance(spec, dict):
        if isinstance(spec.get("transform"), list):
            fields.update(extract_transform_as_keys(spec["transform"]))
        for value in spec.values():
            fields |= _transform_fields(value)
    elif isinstance(spec, list):
        for item in spec:
            fields |= _transform_fields(item)
    return fields


def _has_key(spec: Any, keys: tuple[str, ...]) -> bool:
    if isinstance(spec, dict):
        return any(key in keys or _has_key(value, keys) for key, value in spec.items())
    if isinstance(spec, list):
        return any(_has_key(item, keys) for item in spec)
    return False


def check_chart(spec: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    """
    The spec to render for a chart of a table with ``columns``, or
    ``ValueError`` saying what to fix. The data comes from the node's input,
    which the chart view injects as the top-level ``data`` when it
    renders, so a top-level ``data`` that only names a dataset is dropped and
    any other ``data`` or ``datasets``, at any depth, is refused, as is any
    ``url``, ``href`` or ``baseURL``; ``usermeta`` (embed options) is dropped.
    """
    if not isinstance(spec, dict):
        raise ValueError("The spec must be a Vega-Lite JSON object.")
    spec = copy.deepcopy(spec)
    if isinstance(spec.get("data"), dict) and set(spec["data"]) <= {"name"}:
        spec.pop("data")
    spec.pop("usermeta", None)
    if _has_key(spec, ("data", "datasets")):
        raise ValueError("The chart's data comes from the data node; remove `data` and `datasets` from the spec.")
    if _has_key(spec, URL_KEYS):
        raise ValueError("Charts may not load or link to URLs; remove `url` and `href` from the spec.")
    references = {field_column(name) for name in vegalite_field_references(spec)}
    unknown = references - set(columns) - _transform_fields(spec)
    if unknown:
        raise ValueError(
            f"The spec references fields the data does not have: {', '.join(sorted(unknown))}. "
            f"Its columns are: {', '.join(columns)}."
        )
    if miscased := miscased_columns(spec, columns):
        names = ", ".join(f"{name!r} should be {column!r}" for name, column in sorted(miscased.items()))
        raise ValueError(f"The spec's expressions read columns by the wrong case: {names}.")
    try:
        validate_vegalite_spec(prepare_vegalite_spec(copy.deepcopy(spec)))
    except Exception as exc:
        raise ValueError(f"Invalid Vega-Lite spec: {exc}") from exc
    return spec


def pipeline_columns(pipeline: Any) -> list[str]:
    """The columns of a Lumen pipeline, from its schema, so nothing is fetched."""
    return [str(column) for column in pipeline.schema if column != "__len__"]


# The ``check_config=`` hooks of the nodes, see ``panel_flowdash.register``:
# check(config, inputs), where ``config`` is the node's whole config with the
# change applied and ``inputs`` its live input values that are set and not
# failed. A config that fails is refused in the inspector or the code panel
# and by the agent tools before it is applied. None of them fetches rows.

def _listed(source: Any, context: Mapping[str, Any] | None = None, assistant: bool = False) -> list[str]:
    """Readable listed tables of ``source``; with ``assistant``, also without those turned off."""
    from .access import authorized_tables
    from .catalog import assistant_tables

    return sorted((assistant_tables if assistant else authorized_tables)(source, context))


def _names(listed: list[str]) -> str:
    return ", ".join(listed) or "none you may read"


def check_table_config(config: dict[str, Any], inputs: dict[str, Any]) -> str | None:
    """
    Check a ``Lumen/table`` config: without a connected source the ref must
    name a source the host provides, and the table must be one of the
    source's.
    """
    from .access import (
        access_denied_source, authorized_sources, can_access_source,
        can_access_table,
    )
    from .nodes import lookup_source, missing_source, missing_table

    source, table, ref = inputs.get("source"), config.get("table"), config.get("ref")
    ignored = None
    if source is None and ref:
        source = lookup_source(ref)
        # A source or table the session may not use is reported like one that does not exist
        if source is None or not can_access_source(source):
            return missing_source(ref, authorized_sources())
    elif ref:
        ignored = CheckWarning(
            f"The ref {ref!r} is ignored while a source is connected; clear it or disconnect the source."
        )
    if source is not None and not can_access_source(source):
        return access_denied_source(ref or source.name)
    if source is not None and table:
        if not can_access_table(source, table) or table not in source.get_tables():
            return missing_table(source, table)
    return ignored


def check_filter_config(config: dict[str, Any], inputs: dict[str, Any]) -> str | None:
    """Check a ``Lumen/filter`` config: the field must be a column of the input pipeline."""
    from .nodes import filterable_columns

    pipeline, field = inputs.get("pipeline"), config.get("field")
    if pipeline is None or not field:
        return None
    columns = filterable_columns(pipeline) if hasattr(pipeline, "sql_transforms") else pipeline_columns(pipeline)
    if field not in columns:
        return f"The data has no column {field!r}. Its columns are: {', '.join(columns)}."
    return None


def _folded(node: exp.Expression) -> exp.Expression:
    if isinstance(node, exp.Identifier):
        return exp.Identifier(this=node.this.lower(), quoted=node.quoted)
    return node


def check_columns(sql: str, source: BaseSQLSource) -> None:
    """
    Raise ``ValueError`` if ``sql`` names a column that none of the tables it
    reads has, using the schemas ``source`` already stored. Nothing is asked
    of the engine, so it checks only queries whose tables all have a stored
    schema. Names are compared case-insensitively whatever the dialect's
    rules, so a column is only refused when no column of that name exists
    in any case; the engine reports a column of the wrong case when the
    query runs.
    """
    stored = source._get_schema_cache() or {}
    parsed = sqlglot.parse_one(sql, read=_read(source.dialect))
    ctes = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE)}
    schema = {}
    for table in parsed.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.db:
            return
        name = table.name.lower()
        if name in ctes:
            continue
        columns = next((value for key, value in stored.items() if key.lower() == name), None)
        if not isinstance(columns, dict):
            return
        schema[name] = {str(column).lower(): "UNKNOWN" for column in columns if column != "__len__"}
    from sqlglot.optimizer.qualify import qualify

    try:
        qualify(parsed.transform(_folded), schema=schema, validate_qualify_columns=True)
    except OptimizeError as exc:
        if "could not be resolved" in str(exc):
            message = f"{str(exc).split('. Line:')[0]}."
            match = re.search(r"Column '([^']+)' could not be resolved", message)
            line, column, end_column = (None, None, None)
            if match:
                line, column, end_column = _locate_token(
                    sql, match.group(1), dialect=_read(source.dialect)
                )
            raise _DiagnosticError(CheckDiagnostic(
                message,
                line=line,
                column=column,
                end_column=end_column,
                field="sql",
            )) from exc


def _engine_error(
    exc: Exception, probe: str, sql: str, dialect: str | None = None
) -> CheckDiagnostic:
    """The engine's error for ``probe``, as if ``sql`` itself had been run."""
    raw_full = ANSI_ESCAPE.sub("", str(exc))
    diag = extract_sql_error_location(raw_full, sql=sql, probe=probe, dialect=dialect)
    text = format_tool_error(exc).replace(probe, sql)
    clean = re.split(r"\n+LINE\s+\d+:", text, maxsplit=1)[0].strip()
    return CheckDiagnostic(
        f"The engine refused the query: {clean}",
        line=diag.line,
        column=diag.column,
        end_column=diag.end_column,
        field="sql",
        suggestion=diag.suggestion,
    )


async def probe_query(sql: str, source: BaseSQLSource, timeout: float | None = None) -> str | None:
    """
    Ask ``source``'s engine to bind and plan ``sql`` without returning rows,
    by running it with ``LIMIT 0``, and return the engine's error or None.

    Probes of one source run one at a time. ``check_sql_config`` only
    probes sources that stop a statement when it times out
    (``cancels_queries``), so a probe never keeps running in a worker
    thread. A probe that does not
    finish within ``timeout`` seconds (``PROBE_TIMEOUT`` by default), waiting
    for the source's previous probe included, raises ``QueryTimeoutError``.
    Queries the engine accepted are remembered until the source's table
    definitions change or ``forget_probes`` is called. On a SQL node's
    result source the probe is the expanded statement, run on the root.
    """
    timeout = PROBE_TIMEOUT if timeout is None else timeout
    source, statement = expand(sql, source)
    probe = SQLLimit(limit=0, write=source.dialect, identify=False).apply(statement)
    # A table the host redefines makes the queries accepted before unknown again.
    key = (statement, repr(source.tables))
    turn: Future = Future()
    with _GUARD:
        probed = _PROBED.setdefault(source, OrderedDict())
        if key in probed:
            probed.move_to_end(key)
            return None
        previous = _PROBE_TURNS.get(source)
        _PROBE_TURNS[source] = turn
    deadline = time.monotonic() + timeout
    try:
        if previous is not None and not previous.done():
            # Waited for on any event loop or thread, and never cancelled: the probe after this one waits for it too.
            waited, _ = await asyncio.wait({asyncio.wrap_future(previous)}, timeout=max(deadline - time.monotonic(), 0))
            if not waited:
                raise QueryTimeoutError(f"The engine did not get to the query within {timeout} seconds.")
        await source.execute_with_timeout(probe, max(deadline - time.monotonic(), 0.01))
    except QueryTimeoutError:
        raise
    except Exception as exc:
        problem = _engine_error(exc, probe, sql, dialect=_read(source.dialect))
    else:
        problem = None
    finally:
        if previous is None or previous.done():
            turn.set_result(None)
        else:
            previous.add_done_callback(lambda _: turn.set_result(None))
    if problem is None:
        with _GUARD:
            probed[key] = None
            while len(probed) > PROBE_CACHE_SIZE:
                probed.popitem(last=False)
    return problem


def forget_probes(source: BaseSQLSource) -> None:
    """Forget the queries ``source``'s engine accepted and the tables it has, e.g. when the dashboard refreshes."""
    with _GUARD:
        _PROBED.pop(source, None)
        _RELATIONS.pop(source, None)
        _CHECKED_QUERIES.pop(source, None)


def check_unbound_sql(sql: str) -> None:
    """
    Raise ``ValueError`` unless ``sql`` is one read-only query in the
    dialect of at least one source the host provides, for a SQL node no
    source is connected to yet. Without host sources the dialect is unknown,
    so SQL that does not parse generically is left to the check that runs
    once a source is connected.
    """
    from .nodes import host_sources

    dialects = sorted({
        source.dialect or "any" for source in host_sources().values() if isinstance(source, BaseSQLSource)
    })
    errors: list[Exception] = []
    for dialect in dialects or ["any"]:
        try:
            validate_read_only_sql(sql, dialect)
        except ValueError:
            raise
        except sqlglot.errors.SqlglotError as exc:
            errors.append(exc)
        else:
            return
    if dialects:
        raise _DiagnosticError(
            _sqlglot_diagnostic(errors[0], sql, prefix="The query does not parse: ")
        ) from errors[0]


async def check_sql_config(config: dict[str, Any], inputs: dict[str, Any]) -> Any:
    """
    Check a ``Lumen/sql`` config without running the full query.

    Without a source only the SQL itself is checked: it must parse and be one
    read-only query. With one, ``check_query`` checks it against the
    source's tables. A source that can stop a statement (``cancels_queries``)
    then binds it with ``probe_query``; if the engine does not answer in
    time, the query could not be verified, which is a warning rather than
    a problem. Other sources are never probed, since a slow probe would keep
    running; there ``check_columns`` compares the columns with the stored
    schemas instead. A new ``table`` must be a name DuckDB keeps as it is,
    ignoring case, so the name a later query reads the result by is the one
    the engine has; one a saved node already has only gets a warning, so the
    node stays editable.
    """
    if (table := config.get("table")) and table.lower() != normalize_table_name(table):
        message = (
            f"The table name {table!r} should be letters, digits and underscores, "
            f"e.g. {normalize_table_name(table) or 'result'!r}."
        )
        if (stored := stored_config()) is None or stored.get("table") != table:
            return CheckDiagnostic(message, field="table")
        warning = CheckWarning(message)
        if not (config.get("sql") or "").strip():
            return warning
    else:
        warning = None
    raw_sql = config.get("sql") or ""
    sql = raw_sql.strip()
    if not sql:
        return None
    try:
        source = merge(inputs.get("source"))
    except ValueError as exc:
        return CheckDiagnostic(str(exc), field="source")
    try:
        if source is None:
            check_unbound_sql(sql)
            return warning
        if not isinstance(source, BaseSQLSource):
            return CheckDiagnostic(f"{type(source).__name__} does not run SQL.", field="sql")
        from .access import (
            access_denied_source, can_access_source, sql_access_denied,
        )

        if not can_access_source(source):
            return CheckDiagnostic(access_denied_source(source.name), field="sql")
        await asyncio.to_thread(check_query, sql, source)
        if denied := sql_access_denied(sql, source):
            return CheckDiagnostic(denied, field="sql")
        if not source.cancels_queries:
            await asyncio.to_thread(check_columns, sql, source)
            return warning
    except _DiagnosticError as exc:
        return _adjust_leading_whitespace(exc.diagnostic, raw_sql, field="sql")
    except sqlglot.errors.SqlglotError as exc:
        return _adjust_leading_whitespace(_sqlglot_diagnostic(exc, sql), raw_sql, field="sql")
    except ValueError as exc:
        return CheckDiagnostic(ANSI_ESCAPE.sub("", str(exc)), field="sql")
    try:
        problem = await probe_query(sql, source)
    except _DiagnosticError as exc:
        return _adjust_leading_whitespace(exc.diagnostic, raw_sql, field="sql")
    except sqlglot.errors.SqlglotError as exc:
        return _adjust_leading_whitespace(_sqlglot_diagnostic(exc, sql), raw_sql, field="sql")
    except ValueError as exc:
        return CheckDiagnostic(ANSI_ESCAPE.sub("", str(exc)), field="sql")
    except QueryTimeoutError:
        return CheckWarning(
            f"Could not verify the query: the engine did not answer within {PROBE_TIMEOUT} seconds. "
            "The node reports any error when it runs the query."
        )
    if problem is None:
        return warning
    if isinstance(problem, CheckDiagnostic):
        return _adjust_leading_whitespace(problem, raw_sql, field="sql")
    return CheckDiagnostic(str(problem), field="sql")


def check_source_config(config: dict[str, Any], inputs: dict[str, Any]) -> str | None:
    """Check a ``Lumen/source`` config: the ref must name a source the host provides."""
    from .access import authorized_sources, can_access_source
    from .nodes import lookup_source, missing_source

    ref = config.get("ref")
    if not ref:
        return None
    source = lookup_source(ref)
    # A source the session may not use is reported like one that does not exist
    if source is None or not can_access_source(source):
        return missing_source(ref, authorized_sources())
    return None


def _views(spec: Any) -> list[dict[str, Any]]:
    """The views of a spec: the spec itself and its layers and concatenated or faceted views."""
    if not isinstance(spec, dict):
        return []
    views = [spec]
    for key in ("layer", "concat", "hconcat", "vconcat"):
        for view in spec.get(key) or []:
            views.extend(_views(view))
    views.extend(_views(spec.get("spec")))
    return views


def _select_params(spec: Any) -> list[dict[str, Any]]:
    return [
        p for view in _views(spec) for p in view.get("params") or ()
        if isinstance(p, dict) and p.get("select")
    ]


def _aggregates(view: dict[str, Any]) -> bool:
    encoding = view.get("encoding") or {}
    if any(isinstance(c, dict) and c.get("aggregate") for c in encoding.values()):
        return True
    return any(isinstance(t, dict) and "aggregate" in t for t in view.get("transform") or ())


def _repeating_time_unit(unit: Any) -> bool:
    unit = unit.get("unit") if isinstance(unit, dict) else unit
    if not isinstance(unit, str):
        return False
    return not unit.removeprefix("binned").removeprefix("utc").startswith("year")


def selection_warnings(spec: dict[str, Any]) -> list[str]:
    """
    What a chart's selection params cannot pass on to a filter exactly: a
    brush on bins Vega derives from the data, on a repeating time unit, or
    a point selection that names rows by position.
    """
    params = _select_params(spec)
    if not params:
        return []
    warnings = []
    kinds = {p["select"] if isinstance(p["select"], str) else p["select"].get("type") for p in params}
    if "interval" in kinds:
        for view in _views(spec):
            for channel in (view.get("encoding") or {}).values():
                if not isinstance(channel, dict) or not isinstance(channel.get("field"), str):
                    continue
                field, bins = channel["field"], channel.get("bin")
                if bins and _aggregates(view) and not (isinstance(bins, dict) and bins.get("step")):
                    warnings.append(
                        f"The brush on the binned field {field!r} cannot select whole bins, since Vega "
                        "derives them from the data; give the bin a fixed step, e.g. "
                        "`\"bin\": {\"step\": 10}`, so a filter keeps the bins the chart highlights."
                    )
                if _repeating_time_unit(channel.get("timeUnit")):
                    warnings.append(
                        f"A brush on {field!r} by a repeating time unit selects the same period of every "
                        "year, which a filter cannot apply; use a unit that starts with the year, "
                        "e.g. 'yearmonth'."
                    )
    for p in params:
        select = p["select"]
        if isinstance(select, dict) and select.get("type") == "point" and not (
                select.get("fields") or select.get("encodings")):
            warnings.append(
                f"The point selection {p.get('name')!r} names no fields, so it selects rows by "
                "position and no filter can use it; give it `fields`."
            )
    return list(dict.fromkeys(warnings))
