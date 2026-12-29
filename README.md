# OCR Document Pipeline (`PaddleOCR-VL-1.8` + vLLM)

Hệ thống OCR tài liệu (PDF & ảnh scan/chụp điện thoại) sang **Markdown** và **Word (`.docx`)**, hỗ trợ cả **Batch CLI** (`src/main.py`) và **HTTP API** (`src/api.py`).

Dự án tích hợp đầy đủ **full pipeline `PaddleOCR-VL-1.8`** (`PP-DocLayoutV4` + nắn phẳng biến dạng vùng + thứ tự đọc `D²RO` + `restructure_pages()`) gọi song song tới **vLLM server**, kèm tùy chọn bật/tắt lớp hậu kiểm chính tả tiếng Việt bằng **vLLM `google/gemma-4-E4B-it`** qua `.env`.

---

## 1. Luồng xử lý (Processing Flow)

```mermaid
flowchart TD
  inFile["PDF / Ảnh đầu vào<br/>(Batch input/ hoặc API POST /ocr)"] --> embedded{"ENABLE_EMBEDDED_TEXT=true<br/>& PDF điện tử sạch?<br/>(mặc định false)"}
  embedded -->|Có| directText["Trích xuất text trực tiếp<br/>bằng pdftotext (0ms OCR)"]
  embedded -->|Không - mặc định| mode{"OCR_MODE<br/>trong .env"}

  mode -->|"doc_parser_v18 (mặc định)"| layout["PP-DocLayoutV4 (GPU local)<br/>• Phát hiện vùng: chữ, bảng, con dấu, công thức<br/>• Nắn phẳng biến dạng tứ giác (use_layout_deform)<br/>• Xếp thứ tự đọc nhiều cột (D²RO)"]
  layout --> vllmOcr["vLLM Server (:8118) — PaddleOCR-VL-1.8<br/>Nhận diện song song các block (PADDLE_VL_MAX_CONCURRENCY)<br/>theo đúng Task Prompt: OCR / Table / Seal / Formula"]
  vllmOcr --> restruct["restructure_pages()<br/>• Gộp bảng xuyên trang (merge_tables)<br/>• Chỉnh cấp tiêu đề (relevel_titles)<br/>• Làm sạch NFC & bỏ thẻ img rỗng"]

  mode -->|"fast_cascade (nhẹ, không cần Paddle)"| fast["Poppler PPM đa luồng + Tiền xử lý OpenCV<br/>1 call/trang ('OCR:') -> Quality Gate -> Smart Fallback"]

  directText --> rawMd["Raw OCR Markdown<br/>(output/output.md)"]
  restruct --> rawMd
  fast --> rawMd

  rawMd --> toggle{"ENABLE_LLM_CORRECTION=true?<br/>(hoặc API ?correct=true)"}
  toggle -->|Có| gemma["vLLM Server (:9099) — google/gemma-4-E4B-it<br/>Hiệu đính dấu tiếng Việt song song (LLM_WORKERS)<br/>+ Guardrail bảo toàn số liệu, độ dài & bảng"]
  toggle -->|Không| finalOut["Đóng gói kết quả đầu ra"]
  gemma --> finalOut

  finalOut --> mdOut["Markdown (.md)<br/>output/output_clear.md hoặc POST /ocr?output_format=md"]
  finalOut --> docxOut["Word giữ nguyên cấu trúc PDF (.docx)<br/>XY-cut 2 cột không viền, lề/ngắt trang A4,<br/>bảng gộp ô colspan/rowspan, nhúng ảnh/con dấu/QR, OMML"]
  mdOut --> bundleOut["API trả về linh hoạt:<br/>.md | .docx | .zip (cả 2) | JSON (md + base64 docx)"]
  docxOut --> bundleOut
```

---

## 2. Cấu trúc dự án

```text
OCR_D/
├── .env                        # Cấu hình server vLLM, OCR_MODE, bật/tắt LLM correction
├── requirements.txt            # Python packages (Python 3.12)
├── input/                      # Đặt file PDF hoặc ảnh (PNG/JPG/TIFF/WEBP) để chạy batch
├── output/                     # output.md, output_clear.md, output_clear.docx
└── src/
    ├── api.py                  # FastAPI HTTP server: GET /health, POST /ocr
    ├── main.py                 # Batch CLI + bộ điều phối doc_parser_v18 / fast_cascade / legacy
    ├── paddle_v18_pipeline.py  # Full pipeline PaddleOCRVL(v1.8) + PP-DocLayoutV4 + vLLM backend
    ├── docx_layout.py          # Tạo file Word (.docx) giữ nguyên bố cục PDF (2 cột, bảng gộp ô, ảnh/con dấu, OMML)
    ├── llm_correct.py          # OpenAI-compatible vLLM client (Gemma-4) + guardrail số liệu/bảng
    ├── ollama_correct.py       # Wrapper tương thích ngược -> llm_correct.py
    ├── utils.py                # Đọc .env, pdftotext fast-path, tiền xử lý OpenCV, fallback client
    └── postprocess.py          # Fallback xuất Word từ Markdown (khi dùng fast_cascade / PDF text)
```

---

## 3. Yêu cầu hệ thống & Cài đặt Môi trường (Chuẩn Production cho RTX 5090)

> [!IMPORTANT]
> **Lưu ý phần cứng RTX 5090 (Blackwell `sm_120`, 32 GB VRAM) & Python**:
> 1. Bắt buộc dùng **Python 3.12** (hoặc 3.11/3.13). `paddlepaddle-gpu` **chưa hỗ trợ Python 3.14**.
> 2. Với **RTX 5090 (Blackwell `sm_120`)**, bắt buộc cài `paddlepaddle-gpu` bản **`cu129`** (CUDA 12.9+) và driver NVIDIA mới hỗ trợ CUDA 12.9+ (`nvidia-smi` driver `>= 570`). Bản `cu129` cũng tương thích ngược hoàn toàn với RTX 30/40 series (Ampere/Ada).

### 3.1. Cài gói hệ thống

**Ubuntu / Debian:**
```bash
sudo apt-get update
sudo apt-get install -y poppler-utils libgl1 libglib2.0-0 curl
```

**CentOS Stream 9 / Rocky Linux 9 / AlmaLinux 9:**
```bash
sudo dnf install -y poppler-utils mesa-libGL glib2 curl
```

Kiểm tra Poppler và GPU:
```bash
which pdftoppm pdftotext   # thường là /usr/bin
nvidia-smi                 # kiểm tra RTX 5090 & phiên bản CUDA/Driver
```

### 3.2. Tạo môi trường Python 3.12 bằng `uv` (Khuyên dùng — sạch, không phụ thuộc Python OS)

```bash
# 1. Cài uv (không cần sudo)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Tạo virtualenv Python 3.12 tại thư mục gốc dự án
cd /opt/ocr   # hoặc thư mục clone repo OCR_D
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
python --version   # xác nhận Python 3.12.x
```

### 3.3. Cài đặt tất cả thư viện bằng 1 lệnh duy nhất

`requirements.txt` đã cấu hình sẵn `--extra-index-url` trỏ tới bản **`paddlepaddle-gpu==3.3.1` (CUDA 12.9)** cho RTX 5090 (Blackwell) & RTX 30/40 series cùng `paddleocr[doc-parser]>=3.8.0` và toàn bộ thư viện API/CLI:

**Máy có GPU NVIDIA (RTX 5090 / RTX 4090 / RTX 3050...):**
```bash
# Dùng uv (khuyên dùng — rất nhanh; uv.toml trong repo đã bật sẵn unsafe-best-match):
uv pip install --python .venv/bin/python -r requirements.txt

# (Hoặc truyền cờ trực tiếp nếu chạy từ thư mục khác):
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt

# Hoặc dùng pip chuẩn:
.venv/bin/pip install -r requirements.txt
```

**Máy chỉ dùng CPU (chạy layout trên CPU, vẫn gọi vLLM từ xa):**
```bash
grep -v -E '^(--extra-index-url|paddlepaddle-gpu)' requirements.txt | .venv/bin/pip install paddlepaddle -r /dev/stdin
```

**Kiểm tra cài đặt thành công:**
```bash
.venv/bin/python -c "import paddle, paddleocr, cv2; print('paddle:', paddle.__version__, 'cuda:', paddle.is_compiled_with_cuda(), 'gpus:', paddle.device.cuda.device_count(), 'paddleocr:', paddleocr.__version__)"
```
Kết quả chuẩn sẽ hiển thị `cuda: True`, `gpus: 1` (hoặc số GPU của bạn) và `paddleocr: 3.8.x`.

---

## 4. Triển khai vLLM Server tối ưu cho RTX 5090 (32 GB VRAM)

> [!TIP]
> Nên chạy vLLM trong **virtualenv riêng** (hoặc container Docker `vllm/vllm-openai`) để không xung đột dependency với `paddlepaddle-gpu`.

### Kịch bản A: 1 GPU RTX 5090 chuyên chạy OCR (tắt LLM hậu kiểm — Tốc độ tối đa)
```bash
vllm serve PaddlePaddle/PaddleOCR-VL-1.8 \
  --served-model-name PaddleOCR-VL-1.8-0.9B \
  --host 0.0.0.0 \
  --port 8118 \
  --gpu-memory-utilization 0.80 \
  --max-model-len 8192 \
  --max-num-batched-tokens 32768 \
  --max-num-seqs 128 \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0
```

### Kịch bản B: 1 GPU RTX 5090 chạy đồng thời cả 3 thành phần (`PP-DocLayoutV4` + `PaddleOCR-VL-1.8` + `Gemma-4-E4B-it`)
Phân bổ 32 GB VRAM hợp lý (`~11 GB` OCR + `~14 GB` Gemma-4 + `~6 GB` dư cho `PP-DocLayoutV4` & CUDA overhead):

```bash
# Server 1: PaddleOCR-VL-1.8 (cổng 8118)
vllm serve PaddlePaddle/PaddleOCR-VL-1.8 \
  --served-model-name PaddleOCR-VL-1.8-0.9B \
  --host 0.0.0.0 \
  --port 8118 \
  --gpu-memory-utilization 0.35 \
  --max-model-len 8192 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 64 \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0

# Server 2: Gemma-4-E4B-it hậu kiểm tiếng Việt (cổng 9099, tùy chọn)
vllm serve google/gemma-4-E4B-it \
  --host 0.0.0.0 \
  --port 9099 \
  --gpu-memory-utilization 0.45 \
  --max-model-len 8192 \
  --max-num-seqs 16
```

*(Hoặc nếu khởi động PaddleOCR-VL bằng `paddleocr genai_server`: thêm `enable-prefix-caching: false`, `mm-processor-cache-gb: 0`, `max-num-batched-tokens: 16384`, `max-num-seqs: 128` vào `--backend_config`).*

> [!IMPORTANT]
> Giá trị `MODEL_NAME` trong `.env` **phải khớp chính xác** với `--served-model-name` (hoặc trường `"id"` trả về từ `curl http://<server>:8118/v1/models`).

---

## 5. Cấu hình `.env`

Tạo hoặc chỉnh sửa `.env` tại thư mục gốc dự án:

```ini
# --- OCR vLLM Server ---
POPPLER_PATH=/usr/bin
PADDLE_API_URL=http://192.168.10.248:8118/v1
MODEL_NAME=PaddleOCR-VL-1.8-0.9B

# --- Chế độ OCR ---
# doc_parser_v18 : Full pipeline PaddleOCR-VL-1.8 (PP-DocLayoutV4 + D2RO + vLLM + restructure_pages)
# fast_cascade   : Gọi thẳng vLLM 1 call/trang + quality gate (nhẹ, không cần paddlepaddle)
# legacy         : Chế độ cũ nhiều biến thể + cắt 5 lát (chỉ dùng để so sánh A/B)
OCR_MODE=doc_parser_v18
PADDLE_PIPELINE_VERSION=v1.8
PADDLE_DEVICE=auto
PADDLE_VL_MAX_CONCURRENCY=16        # RTX 5090 khuyên dùng 16-32; GPU nhỏ dùng 8
PADDLE_USE_DOC_ORIENTATION=false    # true nếu hay có trang scan bị xoay ngược 90/180/270 độ
PADDLE_USE_DOC_UNWARPING=false      # true nếu ảnh chụp bị cong gáy sách/nhăn nặng
PADDLE_USE_LAYOUT_DEFORM=true       # nắn phẳng biến dạng tứ giác từng block (PP-DocLayoutV4)
PADDLE_USE_SEAL_RECOGNITION=true    # nhận diện chữ trong con dấu đỏ
PADDLE_USE_CHART_RECOGNITION=false  # bật true nếu tài liệu có nhiều biểu đồ cần trích số liệu
PADDLE_USE_QUEUES=true              # xử lý đa tầng bất đồng bộ giữa layout và vLLM
PADDLE_RESTRUCTURE_PAGES=true       # gộp bảng xuyên trang & chuẩn hóa cấp heading
PADDLE_MERGE_TABLES=true
PADDLE_RELEVEL_TITLES=true
PADDLE_STRIP_IMAGE_TAGS=true        # bỏ thẻ <img .../> rỗng để file .md/.docx sạch

# --- Hậu kiểm bằng vLLM Gemma-4 (bật/tắt để so sánh OCR thuần vs OCR + LLM) ---
ENABLE_LLM_CORRECTION=false
LLM_API_URL=http://192.168.10.248:9099/v1
LLM_MODEL=google/gemma-4-E4B-it
LLM_ENABLE_THINKING=false
LLM_WORKERS=4                       # RTX 5090 có thể tăng lên 4-8 để batch nhiều trang song song

# --- Tinh chỉnh chung ---
PDF_DPI=220
MAX_IMAGE_SIDE=2048
MAX_PAGE_WORKERS=4
OCR_MAX_TOKENS=3072
OCR_REPETITION_PENALTY=1.05
ENABLE_EMBEDDED_TEXT=false          # mặc định false: luôn chạy OCR thật (tránh đọc nhầm lớp OCR ẩn chất lượng thấp của máy scan/NAPS2)

# --- HTTP API ---
API_HOST=0.0.0.0
API_PORT=9000
MAX_CONCURRENT_JOBS=2               # RTX 5090 có thể tăng lên 3-4
# API_KEY=your-secret-key
# MAX_UPLOAD_MB=50
```

### Bảng tham số tối ưu gợi ý cho RTX 5090 vs máy dev

| Tham số | Máy dev (RTX 3050 6GB) | Production (RTX 5090 32GB) |
|---|---|---|
| `PADDLE_DEVICE` | `auto` (`gpu:0`) | `gpu:0` |
| `PADDLE_VL_MAX_CONCURRENCY` | `8` | `16` – `32` |
| `LLM_WORKERS` (khi bật Gemma-4) | `2` | `4` – `8` |
| `MAX_CONCURRENT_JOBS` (API) | `2` | `3` – `4` |
| vLLM `--max-num-batched-tokens` | `16384` | `16384` – `32768` |

---

## 6. Cách sử dụng

### 6.1. Chạy Batch CLI (xử lý hàng loạt thư mục `input/`)

1. Đặt file `.pdf` hoặc ảnh (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.webp`) vào `input/`.
2. Chọn `ENABLE_LLM_CORRECTION=false` (chỉ OCR thuần) hoặc `true` (OCR + Gemma-4) trong `.env`.
3. Chạy:

```bash
source .venv/bin/activate
python src/main.py
```

Kết quả được ghi vào `output/`:

| File | Nội dung |
|---|---|
| `output/output.md` | Kết quả OCR thô từ `PaddleOCR-VL-1.8` (đã qua `restructure_pages` và làm sạch NFC) |
| `output/output_clear.md` | Kết quả cuối cùng (đã qua Gemma-4 nếu `ENABLE_LLM_CORRECTION=true`, hoặc giống `output.md` nếu `false`) |
| `output/output_clear.docx` | Tài liệu Word định dạng Times New Roman, tự động chuyển Heading H1–H3 và bảng HTML/Markdown thành bảng Word thật |

> [!NOTE]
> Lần chạy đầu tiên, `PaddleOCRVL` sẽ tự tải trọng số layout `PP-DocLayoutV4` (~137 MB) vào `~/.paddlex/official_models/PP-DocLayoutV4`. Từ lần chạy thứ 2 trở đi model được đọc từ cache (~2–3 giây khởi tạo; trong HTTP API chỉ load 1 lần duy nhất cho toàn vòng đời server).

### 6.2. Chạy HTTP API (`src/api.py`)

Khởi động server từ thư mục gốc dự án:
```bash
.venv/bin/python src/api.py
```

Tài liệu Swagger tương tác: `http://<server>:9000/docs`.

#### `GET /health`
Kiểm tra trạng thái server, chế độ OCR và trạng thái bật/tắt LLM correction:
```bash
curl http://<server>:9000/health
```

#### `POST /ocr` (và các shortcut `/ocr/docx`, `/ocr/both`)
Upload 1 file (PDF hoặc ảnh PNG/JPG/TIFF/BMP/WEBP) qua multipart field `file`.

| Query parameter | Mặc định | Ý nghĩa |
|---|---|---|
| `output_format` | `md` | `md` (trả file `.md`), `docx` (trả file Word `.docx` giữ nguyên cấu trúc PDF), `zip` hoặc `both` (trả file `.zip` chứa **cả `.md` và `.docx`**), `json` (trả JSON chứa `markdown` và `docx_base64`) |
| `correct` | `ENABLE_LLM_CORRECTION` trong `.env` | Override bật/tắt hiệu đính Gemma-4 cho từng request (`true` hoặc `false`) |

**Cấu trúc file Word (`.docx`) giữ nguyên theo PDF (`src/docx_layout.py`):**
- Tái tạo đúng khổ giấy A4 dọc/ngang, căn lề tỷ lệ theo trang gốc và ngắt trang đúng theo từng trang PDF.
- Tự động nhận diện và dựng lại các vùng **nhiều cột song song** (quốc hiệu – tiêu ngữ, cột `Nơi nhận:` + cột chữ ký/con dấu) bằng bảng không viền đúng tỷ lệ chiều rộng.
- Giữ nguyên bảng dữ liệu có gộp ô (`colspan`/`rowspan`), nhúng lại hình ảnh/con dấu/QR code theo đúng tỷ lệ `bbox`, chuyển công thức sang Word Math (OMML), dùng chuẩn font `Times New Roman`.

**Ví dụ `curl`:**
```bash
# 1. Trả file Markdown (.md)
curl -F "file=@scan.pdf" "http://<server>:9000/ocr?output_format=md" -o scan.md

# 2. Trả file Word (.docx) giữ nguyên cấu trúc PDF
curl -F "file=@scan.pdf" "http://<server>:9000/ocr?output_format=docx" -o scan.docx
# (Hoặc dùng shortcut):
curl -F "file=@scan.pdf" "http://<server>:9000/ocr/docx" -o scan.docx

# 3. Trả file ZIP chứa CẢ .md VÀ .docx trong 1 lần gọi
curl -F "file=@scan.pdf" "http://<server>:9000/ocr?output_format=both" -o scan_ocr.zip
# (Hoặc dùng shortcut):
curl -F "file=@scan.pdf" "http://<server>:9000/ocr/both" -o scan_ocr.zip

# 4. Trả JSON chứa cả nội dung Markdown và file Word dạng Base64 (kèm bật Gemma-4)
curl -H "X-API-Key: <key>" -F "file=@scan.pdf" \
  "http://<server>:9000/ocr?output_format=json&correct=true"
```

**Ví dụ Python client (lấy cả `.md` và `.docx` trong 1 request):**
```python
import base64
import requests

with open("scan.pdf", "rb") as f:
    r = requests.post(
        "http://<server>:9000/ocr",
        params={"output_format": "json", "correct": "false"},
        files={"file": ("scan.pdf", f, "application/pdf")},
        headers={"X-API-Key": "<key>"},
        timeout=600,
    )
r.raise_for_status()
data = r.json()
open(data["markdown_filename"], "w", encoding="utf-8").write(data["markdown"])
open(data["docx_filename"], "wb").write(base64.b64decode(data["docx_base64"]))
```

**Response Headers:**
- `X-Page-Count`: Số trang đã xử lý.
- `X-OCR-Mode`: `doc_parser_v18`, `fast_cascade`, hoặc `legacy`.
- `X-OCR-Correction`: `applied`, `skipped`, hoặc `failed` (nếu vLLM Gemma-4 lỗi, API tự fallback trả về kết quả OCR gốc để không mất dữ liệu).
- `X-Elapsed-Seconds`: Tổng thời gian xử lý trên server (giây).

---

## 7. Triển khai Production bằng `systemd`

Tạo `/etc/systemd/system/ocr-api.service`:

```ini
[Unit]
Description=OCR Document API (PaddleOCR-VL-1.8)
After=network-online.target

[Service]
User=ocr
WorkingDirectory=/opt/ocr
EnvironmentFile=/opt/ocr/.env
Environment=PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
ExecStart=/opt/ocr/.venv/bin/python src/api.py
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Kích hoạt service:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now ocr-api.service
sudo journalctl -u ocr-api.service -f
```

Nếu đứng sau `nginx`, cấu hình kích thước upload và timeout phù hợp cho PDF nhiều trang:
```nginx
client_max_body_size 50m;
proxy_read_timeout 1800s;
```
