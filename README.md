# 📈 Tối Ưu Hóa Danh Mục Đầu Tư: RSI + MACD → Top 5 → Minimum Variance

Ứng dụng web **Streamlit** được chuyển đổi nguyên bản từ notebook nghiên cứu `RSI_MACD_Top5_MinimumVariance_HOSE_2020_2023.ipynb`, phục vụ lọc cổ phiếu theo động lượng kỹ thuật (**RSI + MACD**), xếp hạng **Top 5**, tối ưu tỷ trọng **Minimum Variance** (ước lượng hiệp phương sai **Ledoit–Wolf shrinkage** với ràng buộc trần tỷ trọng), tái cân bằng hàng tháng và kiểm định ngoài mẫu (**Out-of-Sample**) đối chứng **Equal Weight**.

---

## ✨ Tính năng chính

- **Đa dạng nguồn dữ liệu**:
  - Tự động nạp bộ dữ liệu mặc định `HOSE_2020_2023.csv` nếu đặt cùng thư mục với `app.py`.
  - Cho phép tải lên bất kỳ file CSV giá cổ phiếu nào (`date`, `ticker`, `open`, `close` hoặc `adj_open`, `adj_close`, tùy chọn `volume`).
  - Hỗ trợ tùy chọn tải file **lịch sử thành viên Universe** (`date,ticker`) để giảm thiểu *survivorship bias*.
  - Có sẵn **Dữ liệu giả định (Demo Mode)** để kiểm thử nhanh.
- **Lõi thuật toán khớp 100% với notebook**:
  - RSI làm mượt Wilder (EWM `alpha = 1/n`) & MACD chuẩn hóa (`Histogram / Close`).
  - Xếp hạng percentile tương đối và chọn tối đa **Top 5** mã đủ điều kiện.
  - Tối ưu **Minimum Variance** bằng `SLSQP` trên ma trận hiệp phương sai `LedoitWolf`, cấm bán khống, có trần tỷ trọng mỗi mã.
  - Tín hiệu tại giá đóng cửa ngày cuối tháng (**T**), khớp lệnh tại giá mở cửa phiên tiếp theo (**T+1**).
  - Giải phương trình chi phí giao dịch chính xác bằng `scipy.optimize.brentq`.
  - Quy tắc bảo thủ với `volume = 0`: hoãn kỳ tái cân bằng nếu mã đang giữ không giao dịch; giữ tiền mặt nếu mã mới mua không giao dịch / thiếu giá Open.
- **Trực quan hóa tương tác (Plotly)**:
  - Đường cong vốn ngoài mẫu (Base 100) và biểu đồ Drawdown (Min Variance vs Equal Weight).
  - Cơ cấu danh mục tại kỳ tái cân bằng gần nhất (Bar + Donut) và diễn biến tỷ trọng theo tháng (Stacked Bar).
  - Phân tích **Grid Search** trên Training: Top cấu hình theo Sharpe & biểu đồ đánh đổi Rủi ro – Lợi suất.
  - Nhật ký giao dịch chi tiết có bộ lọc theo mã, chiều MUA/BÁN và biểu đồ chi phí.
  - Biểu đồ giá + RSI + MACD tương tác cho từng mã cổ phiếu.
- **Kiểm thử tự động & Xuất báo cáo Excel**:
  - Tự động chạy toàn bộ bài kiểm tra tính toàn vẹn (không look-ahead bias, tiền mặt không âm, số mã ≤ 5, trần tỷ trọng, tổng tỷ trọng + tiền mặt = 100%, không khớp lệnh khi `volume = 0`).
  - Xuất file Excel **`.xlsx` gồm 12 sheet** giống hệt notebook (`Summary`, `Config`, `Training_Grid`, `Train_Equity`, `Test_Equity`, `Equal_Equity`, `Test_Weights`, `Test_Trades`, `Train_Weights`, `Train_Trades`, `Equal_Weights`, `Equal_Trades`) cùng các nút tải CSV.

---

## 📁 Cấu trúc thư mục khi tải lên GitHub

```text
your-repo/
├── app.py                  # Ứng dụng web Streamlit chính
├── requirements.txt        # Danh sách thư viện Python cần cài đặt
├── README.md               # Tài liệu hướng dẫn sử dụng & deploy
└── HOSE_2020_2023.csv      # (Khuyến nghị) Bộ dữ liệu HOSE 2020–2023 (~7.9 MB)
```

> **Lưu ý:** File `HOSE_2020_2023.csv` có dung lượng ~7.95 MB, nhỏ hơn giới hạn tải trực tiếp lên GitHub (25 MB qua web, 100 MB qua Git). Nếu bạn không muốn đưa dữ liệu lên GitHub công khai, chỉ cần tải 3 file `app.py`, `requirements.txt`, `README.md` — người dùng vẫn có thể tải CSV lên trực tiếp trong giao diện hoặc dùng **Dữ liệu giả định (Demo)**.

---

## 🚀 Hướng dẫn tải lên GitHub và Deploy lên Streamlit Cloud

### Bước 1: Tạo repository trên GitHub
1. Đăng nhập vào [GitHub](https://github.com/) và nhấn **New repository**.
2. Đặt tên repository (ví dụ: `hose-portfolio-optimizer`), chọn **Public** (hoặc Private nếu muốn), sau đó nhấn **Create repository**.
3. Nhấn **uploading an existing file** và kéo thả các file sau vào repo:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `HOSE_2020_2023.csv` *(tùy chọn nhưng khuyến nghị để app chạy ngay dữ liệu thực)*
4. Nhấn **Commit changes**.

### Bước 2: Deploy trên Streamlit Community Cloud
1. Truy cập [share.streamlit.io](https://share.streamlit.io/) và đăng nhập bằng tài khoản GitHub.
2. Nhấn **Create app** (hoặc **New app**).
3. Chọn:
   - **Repository**: repo GitHub bạn vừa tạo
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. Nhấn **Deploy!** và chờ 1–2 phút để Streamlit cài đặt thư viện từ `requirements.txt` và khởi chạy ứng dụng.

---

## 💻 Chạy trên máy tính cá nhân (Local)

Yêu cầu Python 3.10+ (khuyến nghị Python 3.11):

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Khởi chạy ứng dụng Streamlit
streamlit run app.py
```

Trình duyệt sẽ tự động mở tại `http://localhost:8501`.

---

## 📊 Định dạng dữ liệu CSV đầu vào

| Cột | Bắt buộc | Mô tả |
| :--- | :---: | :--- |
| `date` | Có | Ngày giao dịch (mặc định `%m/%d/%Y` như `HOSE_2020_2023.csv`; có thể đổi ở thanh bên) |
| `ticker` | Có | Mã cổ phiếu (tự động chuẩn hóa viết hoa) |
| `adj_open`, `adj_close` | Có (nếu bật Giá điều chỉnh) | Giá mở cửa / đóng cửa điều chỉnh |
| `open`, `close` | Có (nếu tắt Giá điều chỉnh) | Giá mở cửa / đóng cửa chưa điều chỉnh |
| `volume` | Tùy chọn (khuyến nghị) | Khối lượng giao dịch; dùng để loại trừ phiên `volume = 0` khi tái cân bằng |

### Kết quả tham chiếu trên `HOSE_2020_2023.csv` (cấu hình mặc định)
- Dữ liệu: 100 mã × 1.000 phiên (100.000 bản ghi; 383 dòng `volume = 0`).
- Giai đoạn: Warm-up 2020 · Training `04/01/2021–31/01/2023` · Test `01/02–29/12/2023`.
- Bộ tham số tốt nhất (49 cấu hình): RSI `14`, MACD `8/21/5`, RSI weight `70%`, Max weight `30%`, Lookback `63`, Top `5`.
- Training Min Variance: Return `265,72%`, Sharpe `2,0291`, Max Drawdown `-32,73%`.
- Test Min Variance: Return `10,21%`, Sharpe `0,5096`, Max Drawdown `-22,55%`.
- Test Equal Weight: Return `1,80%`, Sharpe `0,2174`, Max Drawdown `-24,88%`.

---

## ⚠️ Lưu ý & Miễn trừ trách nhiệm

- Ứng dụng mô phỏng **số lượng cổ phiếu phân số** và **giá điều chỉnh**; chưa mô phỏng đầy đủ lô chẵn 100 cổ phiếu, biên độ trần/sàn, thuế bán riêng hay chu kỳ thanh toán.
- Kết quả giả lập trong quá khứ không đảm bảo hiệu suất trong tương lai.
- **Sản phẩm chỉ phục vụ mục đích học tập và nghiên cứu định lượng, không phải khuyến nghị đầu tư.**
