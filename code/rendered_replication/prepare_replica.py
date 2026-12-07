import ast
import os
import sqlite3
import sys

if len(sys.argv) != 4:
    sys.exit("Usage: python3 prepare_replica.py <source.db> <destination.db> <table>")
source_path, destination_path, table = sys.argv[1], sys.argv[2], sys.argv[3]
if os.path.exists(destination_path):
    sys.exit(destination_path + " already exists")

source = sqlite3.connect(f"file:{os.path.abspath(source_path)}?mode=ro&immutable=1", uri=True)
schema = source.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
destination = sqlite3.connect(destination_path)
destination.execute(schema)

batch, nb_read, nb_kept = [], 0, 0
for url, status, headers, body, content_length in source.execute(
        f'SELECT url, http_response, headers, body, content_length FROM "{table}" ORDER BY rowid'):
    nb_read += 1
    # The local crawlers handle successful responses and redirections; a missing URL is treated as an error.
    if not (status == "200" or status[:2] == "30"):
        continue
    if headers.startswith("{'"):
        headers = repr({(k.encode("utf-8") if isinstance(k, str) else k): v for k, v in ast.literal_eval(headers).items()})
    batch.append((url, status, headers, body, content_length))
    nb_kept += 1
    if len(batch) >= 2000:
        destination.executemany(f'INSERT INTO "{table}" (url, http_response, headers, body, content_length) VALUES (?,?,?,?,?)', batch)
        destination.commit()
        batch.clear()
if batch:
    destination.executemany(f'INSERT INTO "{table}" (url, http_response, headers, body, content_length) VALUES (?,?,?,?,?)', batch)
destination.commit()
destination.close()
source.close()
print(f"{table}: {nb_read} rows read, {nb_kept} kept")
