"""Connect to local MySQL and run a quick smoke test."""
import os

import pymysql

conn = pymysql.connect(
    host="127.0.0.1",
    port=3306,
    user="root",
    password=os.environ.get("MYSQL_PASSWORD", ""),
    charset="utf8mb4",
    autocommit=True,
)

try:
    with conn.cursor() as cur:
        cur.execute("SELECT VERSION()")
        print("MySQL version:", cur.fetchone()[0])

        cur.execute("CREATE DATABASE IF NOT EXISTS py_agent DEFAULT CHARSET utf8mb4")
        cur.execute("USE py_agent")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS hello (
                id INT PRIMARY KEY AUTO_INCREMENT,
                msg VARCHAR(100) NOT NULL
            )
            """
        )
        cur.execute("DELETE FROM hello")
        cur.execute("INSERT INTO hello (msg) VALUES (%s)", ("你好，MySQL",))
        cur.execute("SELECT id, msg FROM hello")
        for row in cur.fetchall():
            print(row)
    print("连接成功")
finally:
    conn.close()
