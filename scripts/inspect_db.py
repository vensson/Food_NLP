import sqlite3

conn = sqlite3.connect("smartfood.db")
cursor = conn.cursor()
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = [r[0] for r in cursor.fetchall() if not r[0].startswith('sqlite_')]

print(f"TỔNG SỐ BẢNG ĐANG HOẠT ĐỘNG: {len(tables)}")
print("CHI TIẾT DỮ LIỆU ĐANG CÓ TRONG DATABASE:")
for t in tables:
    cursor.execute(f"SELECT count(*) FROM {t}")
    cnt = cursor.fetchone()[0]
    print(f"  • Bảng {t:28} : {cnt} bản ghi")
conn.close()

