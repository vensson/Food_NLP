import sys
from pathlib import Path

# Thêm đường dẫn gốc dự án vào sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn
from backend.app.main import app

if __name__ == "__main__":
    print("==================================================")
    print("  ĐANG KHỞI CHẠY BACKEND SMARTFOOD AI TẠI CỔNG 8000...")
    print("  Website: http://127.0.0.1:8000/docs")
    print("==================================================")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)

