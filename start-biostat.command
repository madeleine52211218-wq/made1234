#!/bin/zsh
cd "$(dirname "$0")" || exit 1

echo "正在啟動生統統計與繪圖網站伺服器..."

for port in {8765..8774}; do
  if curl -fsS "http://127.0.0.1:${port}/api/health" >/dev/null 2>&1; then
    echo "已偵測到網站伺服器：http://127.0.0.1:${port}/"
    open "http://127.0.0.1:${port}/"
    exit 0
  fi
done

if ! command -v python3 >/dev/null 2>&1; then
  echo "找不到 python3，請先安裝 Python 3。"
  read "?按 Enter 鍵結束..."
  exit 1
fi

python3 - <<'PY'
import importlib.util
required = ['scipy', 'statsmodels', 'seaborn', 'matplotlib', 'lifelines', 'pandas', 'numpy']
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('缺少套件：' + ', '.join(missing) + '\n請執行：python3 -m pip install scipy statsmodels seaborn matplotlib lifelines pandas numpy')
PY

if [ $? -ne 0 ]; then
  read "?按 Enter 鍵結束..."
  exit 1
fi

python3 app.py
