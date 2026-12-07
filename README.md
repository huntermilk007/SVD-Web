# SVD Image Lab — Web nén ảnh bằng Truncated SVD

Web FastAPI + vanilla JS áp dụng cùng thuật toán nền tảng từ [NguyenDuong-data/SVD](https://github.com/NguyenDuong-data/SVD), cụ thể phép `np.linalg.svd(channel, full_matrices=False)` và tái tạo `(U[:, :k] * S[:k]) @ Vt[:k, :]`.

## Khởi chạy

```powershell
git clone https://github.com/NguyenDuong-data/SVD.git  # tham khảo source gốc (không bắt buộc)
cd svd-image-web
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Mở http://127.0.0.1:8000

macOS/Linux: `source .venv/bin/activate` thay cho dòng activate ở Windows.

## Tính năng

- Kéo thả/upload JPEG, PNG, WebP (≤10 MB); xử lý ảnh trên server, ảnh lớn nhất được resize xuống tối đa 700×700 pixel trước khi SVD.
- RGB hoặc grayscale; SVD tính một lần cho mỗi kênh và được cache trong RAM 30 phút.
- Điều chỉnh rank `k`, so sánh trước/sau, tải file PNG.
- Chỉ số: compression ratio và savings theo **số phần tử ma trận**, MSE, PSNR, energy retained, relative Frobenius error.
- Đồ thị singular values và cumulative retained energy.

**Lưu ý quan trọng:** Truncated SVD ở đây là mô phỏng phép xấp xỉ và giảm số phần tử; file PNG tải về lưu bằng định dạng PNG thông thường, không lưu factor U/Σ/V. Vì vậy tỷ lệ nén tham số SVD **không phải** tỷ lệ nén byte của file PNG so với file gốc. Thậm chí ở k lớn, số phần tử lưu dạng factor có thể lớn hơn ảnh gốc.

**Nguồn / ghi công:** Thuật toán và metric definitions dựa trên `svd_compress.py`, https://github.com/NguyenDuong-data/SVD (đã truy cập 2026-12-07). Đây là một dự án web độc lập có triển khai lại code core; không tự nhận là chính repo của tác giả.
