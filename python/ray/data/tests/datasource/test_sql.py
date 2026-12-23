import datetime
import decimal
import math
import sqlite3
import tempfile
from typing import Any, Generator

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import ray
from ray.data._internal.datasource.sql_datasink import SQLDatasink
from ray.data._internal.execution.interfaces import TaskContext
from ray.data.block import Block, BlockAccessor
from ray.data.extensions import ArrowTensorArray, TensorArray
from ray.tests.conftest import *  # noqa  # noqa


@pytest.fixture(name="temp_database")
def temp_database_fixture() -> Generator[str, None, None]:
    with tempfile.NamedTemporaryFile(suffix=".db") as file:
        yield file.name


def test_read_sql(temp_database: str):
    connection = sqlite3.connect(temp_database)
    connection.execute("CREATE TABLE movie(title, year, score)")
    expected_values = [
        ("Monty Python and the Holy Grail", 1975, 8.2),
        ("And Now for Something Completely Different", 1971, 7.5),
    ]
    connection.executemany("INSERT INTO movie VALUES (?, ?, ?)", expected_values)
    connection.commit()
    connection.close()

    dataset = ray.data.read_sql(
        "SELECT * FROM movie",
        lambda: sqlite3.connect(temp_database),
    )
    actual_values = [tuple(record.values()) for record in dataset.take_all()]

    assert sorted(actual_values) == sorted(expected_values)


@pytest.mark.parametrize(
    "sql, sql_params",
    [
        ("SELECT * FROM movie WHERE year >= ?", (1975,)),
        ("SELECT * FROM movie WHERE year >= ?", [1975]),
        ("SELECT * FROM movie WHERE year >= :year", {"year": 1975}),
    ],
)
def test_read_sql_with_params(temp_database: str, sql: str, sql_params):
    connection = sqlite3.connect(temp_database)
    connection.execute("CREATE TABLE movie(title, year, score)")
    expected_values = [
        ("Monty Python and the Holy Grail", 1975, 8.2),
        ("And Now for Something Completely Different", 1971, 7.5),
        ("Monty Python's Life of Brian", 1979, 8.0),
    ]
    connection.executemany("INSERT INTO movie VALUES (?, ?, ?)", expected_values)
    connection.commit()
    connection.close()

    dataset = ray.data.read_sql(
        sql,
        lambda: sqlite3.connect(temp_database),
        sql_params=sql_params,
    )
    actual_values = [tuple(record.values()) for record in dataset.take_all()]

    assert sorted(actual_values) == sorted(
        [row for row in expected_values if row[1] >= 1975]
    )


def test_read_sql_with_parallelism_fallback(temp_database: str):
    connection = sqlite3.connect(temp_database)
    connection.execute("CREATE TABLE grade(name, id, score)")
    base_tuple = ("xiaoming", 1, 8.2)
    # Generate 200 elements
    expected_values = [
        (f"{base_tuple[0]}{i}", i, base_tuple[2] + i + 1) for i in range(500)
    ]
    connection.executemany("INSERT INTO grade VALUES (?, ?, ?)", expected_values)
    connection.commit()
    connection.close()

    num_blocks = 2
    dataset = ray.data.read_sql(
        "SELECT * FROM grade",
        lambda: sqlite3.connect(temp_database),
        override_num_blocks=num_blocks,
        shard_hash_fn="unicode",
        shard_keys=["id"],
    )
    dataset = dataset.materialize()
    assert dataset.num_blocks() == num_blocks

    actual_values = [tuple(record.values()) for record in dataset.take_all()]
    assert sorted(actual_values) == sorted(expected_values)


@pytest.mark.parametrize(
    "read_kwargs",
    [
        pytest.param(
            {"override_num_blocks": 1, "shard_keys": ["title"]}, id="single_task"
        ),
        pytest.param({"parallelism": 4}, id="no_shard_keys"),
    ],
)
def test_read_sql_skips_unnecessary_sharding_probe(
    temp_database: str, read_kwargs, caplog, propagate_logs
):
    connection = sqlite3.connect(temp_database)
    connection.execute("CREATE TABLE movie(title, year, score)")
    expected_values = [
        ("Monty Python and the Holy Grail", 1975, 8.2),
        ("And Now for Something Completely Different", 1971, 7.5),
    ]
    connection.executemany("INSERT INTO movie VALUES (?, ?, ?)", expected_values)
    connection.commit()
    connection.close()

    def connection_factory():
        connection = sqlite3.connect(temp_database)

        def fail_if_probed(value):
            raise sqlite3.OperationalError("unexpected sharding probe")

        connection.create_function("fail_if_probed", 1, fail_if_probed)
        return connection

    with caplog.at_level("INFO", logger="ray.data._internal.datasource.sql_datasource"):
        dataset = ray.data.read_sql(
            "SELECT * FROM movie",
            connection_factory,
            shard_hash_fn="fail_if_probed",
            **read_kwargs,
        )
        actual_values = [tuple(record.values()) for record in dataset.take_all()]

    assert sorted(actual_values) == sorted(expected_values)
    assert not any(
        "Database does not support sharding" in r.message
        or "Sharding probe failed" in r.message
        or "Sharding is not supported" in r.message
        for r in caplog.records
    )


def test_read_sql_with_parallelism_supported(temp_database: str):
    connection = sqlite3.connect(temp_database)
    connection.execute("CREATE TABLE events (id INTEGER)")
    expected_values = [(i,) for i in range(200)]
    connection.executemany("INSERT INTO events VALUES (?)", expected_values)
    connection.commit()
    connection.close()

    def connection_factory():
        connection = sqlite3.connect(temp_database)
        connection.create_function("MOD", 2, lambda value, divisor: value % divisor)
        connection.create_function("stable_hash", 1, lambda value: value)
        return connection

    dataset = ray.data.read_sql(
        "SELECT * FROM events",
        connection_factory,
        override_num_blocks=4,
        shard_hash_fn="stable_hash",
        shard_keys=["id"],
    )
    dataset = dataset.materialize()

    assert dataset.num_blocks() == 4
    actual_values = [(record["id"],) for record in dataset.take_all()]
    assert sorted(actual_values) == expected_values


# for mysql test
@pytest.mark.skip(reason="skip this test because mysql env is not ready")
def test_read_sql_with_parallelism_mysql(temp_database: str):
    # connect mysql
    import pymysql

    connection = pymysql.connect(
        host="10.10.xx.xx", user="root", password="22222", database="test"
    )
    cursor = connection.cursor()

    cursor.execute(
        "CREATE TABLE IF NOT EXISTS grade (name VARCHAR(255), id INT, score FLOAT)"
    )

    base_tuple = ("xiaoming", 1, 8.2)
    expected_values = [
        (f"{base_tuple[0]}{i}", i, base_tuple[2] + i + 1) for i in range(200)
    ]

    cursor.executemany(
        "INSERT INTO grade (name, id, score) VALUES (%s, %s, %s)", expected_values
    )
    connection.commit()

    cursor.close()
    connection.close()

    dataset = ray.data.read_sql(
        "SELECT * FROM grade",
        lambda: pymysql.connect(host="xxxxx", user="xx", password="xx", database="xx"),
        parallelism=4,
        shard_keys=["id"],
    )
    actual_values = [tuple(record.values()) for record in dataset.take_all()]

    assert sorted(actual_values) == sorted(expected_values)
    assert dataset.materialize().num_blocks() == 4


def test_write_sql(temp_database: str):
    connection = sqlite3.connect(temp_database)
    connection.cursor().execute("CREATE TABLE test(string, number)")
    dataset = ray.data.from_items(
        [{"string": "spam", "number": 0}, {"number": 1, "string": "ham"}],
        override_num_blocks=2,
    )

    dataset.write_sql(
        "INSERT INTO test VALUES(?, ?)", lambda: sqlite3.connect(temp_database)
    )

    result = connection.cursor().execute("SELECT * FROM test ORDER BY number")
    assert result.fetchall() == [("spam", 0), ("ham", 1)]


def test_write_sql_unknown_order_runs_udf_once(temp_database):
    with sqlite3.connect(temp_database) as db:
        db.execute("CREATE TABLE output(a, b)")
        db.execute("CREATE TABLE calls(marker)")

    # Record each UDF call. The column order is unknown before execution, so a
    # write_sql that fetched the schema to get it would run the UDF an extra time.
    def counted(batch):
        with sqlite3.connect(temp_database) as db:
            db.execute("INSERT INTO calls VALUES (?)", (int(batch["a"][0]),))
        return batch

    ds = ray.data.from_items(
        [{"a": 11, "b": 12}, {"a": 21, "b": 22}], override_num_blocks=2
    ).map_batches(counted)
    assert ds.columns(fetch_if_missing=False) is None
    ds.write_sql(
        "INSERT INTO output VALUES (?, ?)", lambda: sqlite3.connect(temp_database)
    )
    with sqlite3.connect(temp_database) as db:
        assert db.execute("SELECT * FROM calls ORDER BY marker").fetchall() == [
            (11,),
            (21,),
        ]
        assert db.execute("SELECT * FROM output ORDER BY a").fetchall() == [
            (11, 12),
            (21, 22),
        ]


def test_write_sql_inconsistent_order_across_tasks(temp_database):
    with sqlite3.connect(temp_database) as db:
        db.execute("CREATE TABLE output(a, b)")
    ds = ray.data.from_items(
        [{"a": 11, "b": 12}, {"b": 22, "a": 21}], override_num_blocks=2
    ).map_batches(lambda batch: batch)
    with pytest.raises(ValueError, match=r"select_columns.*committed"):
        ds.write_sql(
            "INSERT INTO output VALUES (?, ?)", lambda: sqlite3.connect(temp_database)
        )
    with sqlite3.connect(temp_database) as db:
        assert db.execute("SELECT * FROM output ORDER BY a").fetchall() == [
            (11, 12),
            (22, 21),
        ]


def test_write_sql_inconsistent_order_in_one_task(temp_database):
    with sqlite3.connect(temp_database) as db:
        db.execute("CREATE TABLE output(a, b)")
    sink = SQLDatasink(
        "INSERT INTO output VALUES (?, ?)",
        lambda: sqlite3.connect(temp_database),
        column_names=None,
    )
    blocks = [
        pa.table({}),
        pa.table({"a": [11], "b": [12]}),
        pa.table({"b": [22], "a": [21]}),
    ]
    with pytest.raises(ValueError, match="select_columns"):
        sink.write(blocks, TaskContext(task_idx=0, op_name="Write"))
    with sqlite3.connect(temp_database) as db:
        assert db.execute("SELECT * FROM output").fetchall() == []


def test_write_sql_known_columns_mismatch(temp_database):
    with sqlite3.connect(temp_database) as db:
        db.execute("CREATE TABLE output(a, b)")
    sink = SQLDatasink(
        "INSERT INTO output VALUES (?, ?)",
        lambda: sqlite3.connect(temp_database),
        column_names=["a", "b"],
    )
    with pytest.raises(ValueError) as error:
        sink.write(
            [pa.table({"a": [1], "c": [2]})], TaskContext(task_idx=0, op_name="Write")
        )
    message = str(error.value)
    assert "expected columns ['a', 'b'], got ['a', 'c']" in message
    assert "Missing columns: ['b']" in message
    assert "Unexpected columns: ['c']" in message


@pytest.mark.parametrize("num_blocks", (1, 20))
def test_write_sql_many_rows(num_blocks: int, temp_database: str):
    connection = sqlite3.connect(temp_database)
    connection.cursor().execute("CREATE TABLE test(id)")
    dataset = ray.data.range(1000).repartition(num_blocks)

    dataset.write_sql(
        "INSERT INTO test VALUES(?)", lambda: sqlite3.connect(temp_database)
    )

    result = connection.cursor().execute("SELECT * FROM test ORDER BY id")
    assert result.fetchall() == [(i,) for i in range(1000)]


@pytest.mark.parametrize(
    "kwargs, expected_rows_per_call",
    [
        # The default is 128 rows per call.
        ({}, [128, 128, 44]),
        ({"batch_size": 100}, [100, 100, 100]),
        ({"batch_size": np.int64(100)}, [100, 100, 100]),
        # A remainder smaller than the batch is still written.
        ({"batch_size": 250}, [250, 50]),
        ({"batch_size": 1000}, [300]),
        ({"batch_size": 1}, [1] * 300),
    ],
)
def test_write_sql_batch_size(temp_database: str, kwargs, expected_rows_per_call):
    with sqlite3.connect(temp_database) as db:
        db.execute("CREATE TABLE test(id)")
    rows_per_call = []

    class RecordingCursor(sqlite3.Cursor):
        def executemany(self, sql, values):
            rows_per_call.append(len(values))
            return super().executemany(sql, values)

    class RecordingConnection:
        def __init__(self):
            self._connection = sqlite3.connect(temp_database)

        def cursor(self):
            return self._connection.cursor(RecordingCursor)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    sink = SQLDatasink(
        "INSERT INTO test VALUES(?)",
        RecordingConnection,
        column_names=["id"],
        **kwargs,
    )
    sink.write(
        [pa.table({"id": list(range(300))})],
        TaskContext(task_idx=0, op_name="Write"),
    )

    assert rows_per_call == expected_rows_per_call
    with sqlite3.connect(temp_database) as db:
        assert db.execute("SELECT * FROM test ORDER BY id").fetchall() == [
            (i,) for i in range(300)
        ]


_TIMESTAMP = datetime.datetime(2026, 1, 2, 3, 4, 5, 678901)


def _arrow_block() -> pa.Table:
    return pa.table(
        {
            "int": pa.array([1, None, 2**62]),
            "uint64": pa.array([1, None, 2**64 - 1], pa.uint64()),
            "float": pa.array([1.5, None, float("nan")]),
            "bool": pa.array([True, None, False]),
            "string": pa.array(["a", None, ""]),
            "binary": pa.array([b"a", None, b""]),
            "decimal": pa.array([decimal.Decimal("1.10"), None, decimal.Decimal(-2)]),
            "date": pa.array([_TIMESTAMP.date(), None, _TIMESTAMP.date()]),
            "time": pa.array([_TIMESTAMP.time(), None, _TIMESTAMP.time()]),
            "timestamp_us": pa.array([_TIMESTAMP, None, _TIMESTAMP]),
            "timestamp_ns": pa.array(
                [_TIMESTAMP, None, _TIMESTAMP], pa.timestamp("ns")
            ),
            "timestamp_tz": pa.array(
                [_TIMESTAMP, None, _TIMESTAMP], pa.timestamp("us", tz="Europe/Berlin")
            ),
            "duration": pa.array([datetime.timedelta(seconds=1), None, None]),
            "list": pa.array([[1, 2], None, []]),
            "struct": pa.array([{"a": 1}, None, {"a": None}]),
            "dictionary": pa.array(["a", None, "b"]).dictionary_encode(),
            "null": pa.nulls(3),
            "tensor": ArrowTensorArray.from_numpy(np.arange(12.0).reshape(3, 2, 2)),
        }
    )


def _pandas_block() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "int": np.array([1, 2, 2**62]),
            "uint64": np.array([1, 2, 2**64 - 1], np.uint64),
            "float32": np.array([1.5, np.nan, 3], np.float32),
            "float64": np.array([1.5, np.nan, 3]),
            "bool": [True, False, True],
            "string": ["a", None, ""],
            "bytes": [b"a", None, b""],
            "nullable_int": pd.array([1, None, 3], dtype="Int64"),
            "nullable_float": pd.array([1.5, None, np.nan], dtype="Float64"),
            "arrow_int": pd.array([1, None, 3], dtype="int64[pyarrow]"),
            "datetime": pd.to_datetime([_TIMESTAMP, None, _TIMESTAMP]),
            "datetime_tz": pd.to_datetime([_TIMESTAMP, None, _TIMESTAMP]).tz_localize(
                "Europe/Berlin"
            ),
            "timedelta": pd.to_timedelta([1, None, 3], unit="s"),
            "categorical": pd.Categorical(["a", None, "b"]),
            "decimal": [decimal.Decimal("1.10"), None, decimal.Decimal(-2)],
            "date": [_TIMESTAMP.date(), None, _TIMESTAMP.date()],
            # NumPy scalars in an object column are unwrapped one by one.
            "numpy_scalars": pd.Series(
                [np.int64(1), np.float32(2.5), np.datetime64(_TIMESTAMP, "ns")],
                dtype=object,
            ),
            "mixed": pd.Series([1, "a", None], dtype=object),
            "list": [[1, 2], None, []],
            "tensor": TensorArray(np.arange(12.0).reshape(3, 2, 2)),
        }
    )


def _same_value(actual: Any, expected: Any) -> bool:
    """Return whether two values have the same type and the same contents."""
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, np.ndarray):
        return actual.dtype == expected.dtype and np.array_equal(actual, expected)
    if isinstance(actual, (list, tuple)):
        return len(actual) == len(expected) and all(
            _same_value(a, e) for a, e in zip(actual, expected)
        )
    if isinstance(actual, dict):
        return list(actual) == list(expected) and all(
            _same_value(actual[key], expected[key]) for key in actual
        )
    # Singletons such as ``None``, ``NaT`` and ``NA``, or two NaNs.
    if actual is expected or (
        isinstance(actual, float) and math.isnan(actual) and math.isnan(expected)
    ):
        return True
    return actual == expected


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(_arrow_block(), id="arrow"),
        pytest.param(
            pa.concat_tables([_arrow_block().slice(0, 1), _arrow_block().slice(1)]),
            id="arrow_chunked",
        ),
        pytest.param(_pandas_block(), id="pandas"),
        # A block whose index doesn't start at zero.
        pytest.param(_pandas_block().iloc[1:], id="pandas_sliced"),
    ],
)
def test_write_sql_passes_row_values(block: Block):
    # Every value passed to the driver has the type and contents of the value
    # at that cell of the block's rows.
    rows = list(BlockAccessor.for_block(block).iter_rows(public_row_format=False))
    expected = [tuple(row[name] for name in row) for row in rows]
    written = []

    class RecordingCursor(sqlite3.Cursor):
        def executemany(self, sql, values):
            written.extend(values)
            return self

    class RecordingConnection:
        def __init__(self):
            self._connection = sqlite3.connect(":memory:")

        def cursor(self):
            return self._connection.cursor(RecordingCursor)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    # A batch size of 2 splits the block, so the last call has a remainder.
    sink = SQLDatasink("", RecordingConnection, column_names=None, batch_size=2)
    sink.write([block], TaskContext(task_idx=0, op_name="Write"))

    assert _same_value(written, expected)


def test_write_sql_pandas_block(temp_database: str):
    with sqlite3.connect(temp_database) as db:
        db.execute("CREATE TABLE test(string, number, missing)")
    block = pd.DataFrame(
        {
            "string": [str(i) for i in range(300)],
            "number": np.arange(300) / 2,
            "missing": [None] * 300,
        }
    )

    sink = SQLDatasink(
        "INSERT INTO test VALUES(?, ?, ?)",
        lambda: sqlite3.connect(temp_database),
        column_names=None,
    )
    sink.write([block], TaskContext(task_idx=0, op_name="Write"))

    with sqlite3.connect(temp_database) as db:
        assert db.execute("SELECT * FROM test ORDER BY number").fetchall() == [
            (str(i), i / 2, None) for i in range(300)
        ]


@pytest.mark.parametrize("num_blocks", (1, 20))
def test_write_sql_many_rows_with_batch_size(num_blocks: int, temp_database: str):
    connection = sqlite3.connect(temp_database)
    connection.cursor().execute("CREATE TABLE test(id)")
    dataset = ray.data.range(1000).repartition(num_blocks)

    dataset.write_sql(
        "INSERT INTO test VALUES(?)",
        lambda: sqlite3.connect(temp_database),
        batch_size=300,
    )

    result = connection.cursor().execute("SELECT * FROM test ORDER BY id")
    assert result.fetchall() == [(i,) for i in range(1000)]


@pytest.mark.parametrize("batch_size", (0, -1, None, 1.5, True, False))
def test_write_sql_invalid_batch_size(batch_size, temp_database: str):
    with sqlite3.connect(temp_database) as db:
        db.execute("CREATE TABLE test(id)")
    dataset = ray.data.range(1)

    with pytest.raises(ValueError, match="`batch_size` must be a positive integer"):
        dataset.write_sql(
            "INSERT INTO test VALUES(?)",
            lambda: sqlite3.connect(temp_database),
            batch_size=batch_size,
        )

    with sqlite3.connect(temp_database) as db:
        assert db.execute("SELECT * FROM test").fetchall() == []


def test_write_sql_nonexistant_table(temp_database: str):
    dataset = ray.data.range(1)
    with pytest.raises(sqlite3.OperationalError):
        dataset.write_sql(
            "INSERT INTO test VALUES(?)", lambda: sqlite3.connect(temp_database)
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
